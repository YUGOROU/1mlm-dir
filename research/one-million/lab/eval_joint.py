"""Test the Japanese system as a sequence of *actual* model generations.

Separate diagnostics explicitly label where an intermediate reference is
provided. In the two closed-loop tests only user text reaches the system.
"""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch

from . import language as L
from . import scenes as S
from . import pairs
from . import sessions as D
from .decode_spoken import generate
from .evaluate import seed_for
from .joint import (Joint,Session,reply_batch,voice_prompt,parser_prompt,parse_generated,
                    END,FREE)
from .net import counts


def any_voice(text,reply,book):
    # Dynamic programming, no exponential list of candidate utterances.
    consumed={0}
    for row in reply:
        consumed={i+len(s) for s in pairs.voice_forms(row,book)
                  for i in consumed if text.startswith(s,i)}
    return len(text) in consumed


def ordered(text,terms):
    j=0
    for t in terms:
        if not t:
            continue
        prev=text.find(t,j)
        if prev<0:
            return False
        j=prev+len(t)
    return True


def atoms(reply,book):
    return [book.get(i,L.LEX[i]) for _,s,r,v in reply for i in (s,r,v) if i!=L.NONE]


def free_surface(model,rows,books):
    prompts=[voice_prompt(L.Grammar().encode(z,True)) for z in rows]
    outs=generate(model.speech,prompts,limit=96)
    data=[]
    for pred,book in zip(outs,books):
        try:
            if not pred or pred[-1]!=END:
                raise ValueError("limit")
            t=model.lexicon.decode(pred[:-1],book)
        except (UnicodeError,ValueError):
            t=""
        data.append(t)
    return data


@torch.inference_mode()
def translated(model,ds,check_voice=True,traces=2):
    n=len(ds)
    sess=[Session() for _ in ds]
    stats={k:[] for k in ("branch","decoded","input","decision","atoms","surface","strict")}
    if check_voice:
        stats["voice_given_gold"]=[]
    names=[]
    reports=[[] for _ in ds[:traces]]
    failures=[]
    for j in range(len(ds[0][0])):
        turns=[d[j] for d,_ in ds]
        names.append(turns[0].name)
        replies=reply_batch(model,sess,[z.text for z in turns])
        if check_voice:
            isolated=free_surface(model,[z.y for z in turns],[w for _,w in ds])
        for k in stats:
            stats[k].append([])
        for i,(z,o,(_,book)) in enumerate(zip(turns,replies,ds)):
            a=stats
            a["branch"][-1].append(o.mode=="record")
            a["decoded"][-1].append(bool(o.text))
            a["input"][-1].append(o.interpretation==z.u)
            a["decision"][-1].append(o.decision==z.y)
            a["atoms"][-1].append(ordered(o.text,atoms(z.y,book)))
            surf=any_voice(o.text,z.y,book)
            a["surface"][-1].append(surf)
            a["strict"][-1].append(surf and o.interpretation==z.u and o.decision==z.y)
            if check_voice:
                a["voice_given_gold"][-1].append(any_voice(isolated[i],z.y,book))
            if i<traces or (not surf and len(failures)<5):
                row={**D.trace_row(i,z,o.decision,book),"parse":D.labels_for_episode(o.interpretation,book),
                     "text":o.text,"error":o.error,"surface_ok":surf}
                if i<traces:
                    reports[i].append(row)
                if not surf and len(failures)<5:
                    failures.append(row)
    metrics={k:D.summarize(a,names) for k,a in stats.items()}
    data={k:np.asarray(a,dtype=np.uint8) for k,a in stats.items()}
    return dict(metrics=metrics,examples=reports,failures=failures),data


def idea(text):
    hits=[u.idx for u in S.IDEAS if u.name in text]
    return hits[0] if len(hits)==1 else None


def explain_ok(text,item):
    if item is None:
        return dict(marks=False,steps=False,four=False)
    q=S.IDEAS[item]
    return dict(marks=ordered(text,q.checks),steps=ordered(text,q.steps),four=text.count("。")==4)


def judge(text,meta,kind):
    if kind=="detail":
        return explain_ok(text,meta["item"])
    idx=idea(text)
    ok=idx in meta["ok"]
    return dict(unique=idx is not None,appropriate=ok,
                reason=ok and S.IDEAS[idx].reason in text,
                same_as_prior=idx is not None and idx==meta.get("previous"))


def seed_history(model,hist):
    s=Session()
    s.transcript=[model.lexicon.encode(t,s.words) for t in hist]
    return s


def aggregate(rows):
    keys=list(rows[0])
    return {k:mean(int(x[k]) if isinstance(x[k],bool) else x[k] for x in rows) for k in keys}


@torch.inference_mode()
def isolated_scenes(model,n,seed,kind,split,traces=3):
    """A final turn given reference context, including the previous proposals."""
    rng=random.Random(seed_for(seed,kind+split))
    settings=[(i//4,(i//2)%2,i%2) for i in range(12)]
    cases=[S.scenario(rng,kind,split,settings[i%12]) for i in range(n)]
    sessions=[seed_history(model,h[:-1]) for h,_,_ in cases]
    outputs=reply_batch(model,sessions,[h[-1] for h,_,_ in cases])
    scores=[]
    examples=[]
    nfail=0
    choices=Counter()
    inputs=set()
    for i,((h,_,meta),o) in enumerate(zip(cases,outputs)):
        txt=o.text
        val=judge(txt,meta,kind)
        val.update(valid=bool(txt),chat=o.mode=="chat",chars=len(txt))
        scores.append(val)
        if kind!="detail" and (j:=idea(txt)) is not None:
            choices[S.NAMES[j]]+=1
        fail=not val.get("steps",val.get("reason"))
        inputs.add(tuple(h))
        if i<traces or (fail and nfail<3):
            examples.append(dict(idx=i,h=h,text=txt,meta=meta,error=o.error,score=val))
            nfail+=int(fail)
    m=dict(n=n,distinct_inputs=len(inputs),metrics=aggregate(scores),examples=examples,choices=dict(choices))
    return m,{k:np.asarray([d[k] for d in scores]) for k in scores[0]}


def asked(text,d):
    # The user simulator recognizes the two ways of asking per condition.
    # If this fails, the user's fallback is deterministic; the run is scored
    # as a failure. No annotation is inserted in the model's context.
    for j in (0,1):
        if text in S.FOLLOW[d][j]:
            return j


def make_context(n,seed,split):
    rng=random.Random(seed_for(seed,"interactive-"+split))
    data=[]
    for i in range(n):
        d,a,b=(i//4)%3,(i//2)%2,i%2
        z=[rng.randrange(5),rng.randrange(5)]
        if z==[4,4]:
            z[rng.randrange(2)]=rng.randrange(4)
        if split=="pair":
            z=[4,4]
        if split=="unseen":
            z=[5,5]
        facts=[S.CONDITION[d][j][v].split("|")[z[j]] for j,v in enumerate((a,b))]
        init=rng.choice(S.OPENINGS[d])
        order=rng.randrange(2)
        both=init+facts[order]+"。"+facts[1-order]+"。"+rng.choice(S.QUESTIONS)
        item=rng.randrange(2)
        new_state=(1-a,b) if item==0 else (a,1-b)
        news=S.CONDITION[d][item][new_state[item]].split("|")[rng.randrange(5) if split!="unseen" else 5]
        data.append(dict(d=d,init=init,both=both,order=order,facts=facts,
                         reject=rng.choice(S.REJECT[1:]),change="やっぱり"+news+"。",
                         detail=rng.choice(S.MORE),ok=[o.idx for o in S.compatible(d,a,b)],
                         changed=[o.idx for o in S.compatible(d,*new_state)]))
    return data


@torch.inference_mode()
def chain(model,n,seed,split,interactive,traces=3):
    """Clarify (optional), suggest, reject, change a condition and explain."""
    data=make_context(n,seed,split)
    sessions=[Session() for _ in data]
    logs=[[] for _ in data]
    def say(lines):
        ans=reply_batch(model,sessions,lines)
        for rec,x,y in zip(logs,lines,ans):
            rec.append([x,y.text,y.error])
        return [y.text for y in ans]
    stats=[{} for _ in data]
    if interactive:
        reply=say([d["init"] for d in data])
        which=[asked(t,d["d"]) for t,d in zip(reply,data)]
        sent=[j if j is not None else d["order"] for j,d in zip(which,data)]
        follow=say([d["facts"][j]+"。" for j,d in zip(sent,data)])
        for z,flag,j,t,d in zip(stats,which,sent,follow,data):
            z["ask_first"]=flag is not None
            z["ask_both"]=flag is not None and asked(t,d["d"])==1-j
        initial=[d["facts"][1-j]+"。" for j,d in zip(sent,data)]
    else:
        initial=[d["both"] for d in data]
    first=say(initial)
    second=say([d["reject"] for d in data])
    third=say([d["change"] for d in data])
    steps=say([d["detail"] for d in data])
    flows=Counter()
    for z,d,f,s,t,y in zip(stats,data,first,second,third,steps):
        i,j,k=map(idea,(f,s,t))
        flows[str((i,j,k))]+=1
        z["first"]=i in d["ok"]
        z["new"]=j in d["ok"] and j!=i
        z["third"]=k in d["changed"]
        z["same_after_reject"]=j is not None and i==j
        z["all_reasons"]=all(u is not None and S.IDEAS[u].reason in v for u,v in zip((i,j,k),(f,s,t)))
        z["steps_given_proposal"]=explain_ok(y,k)["steps"]
        z["ordered_marks"]=explain_ok(y,k)["marks"]
        z["all_ideas"]=z["first"] and z["new"] and z["third"]
        z["complete"]=z.get("ask_both",True) and z["all_ideas"] and z["all_reasons"] and z["steps_given_proposal"]
    indices=list(range(min(traces,n)))+[i for i in range(traces,n) if not stats[i]["complete"]][:2]
    reps=[dict(idx=i,trace=logs[i],facts=data[i],score=stats[i]) for i in indices]
    return (dict(n=n,metrics=aggregate(stats),distinct_paths=len(flows),examples=reps),
            {k:np.asarray([d[k] for d in stats]) for k in stats[0]})


def demos(model,path=Path("notes/joint_fixed.json")):
    scripts=json.loads(path.read_text())
    sessions=[Session() for _ in scripts]
    records=[[] for _ in scripts]
    for j in range(max(map(len,scripts))):
        ids=[i for i,seq in enumerate(scripts) if j<len(seq)]
        out=reply_batch(model,[sessions[i] for i in ids],[scripts[i][j] for i in ids])
        for i,r in zip(ids,out):
            fields=dict(user=scripts[i][j],answer=r.text,route=r.mode,error=r.error)
            if r.mode=="record":
                fields["interpretation"]=D.labels_for_episode(r.interpretation,sessions[i].words)
                fields["decision"]=D.labels_for_episode(r.decision,sessions[i].words)
            records[i].append(fields)
    return records


def evaluate(model,args,dest):
    results=dict(seed=args.seed,params=counts(model),data={},records=str(args.ckpt),
                 fingerprint=hashlib.sha256(args.ckpt.read_bytes()).hexdigest())
    indicators={}
    def write():
        dest.with_suffix(".json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")
    def record(name,pair):
        item,rows=pair
        results["data"][name]=item
        indicators.update({name+"-"+k:v for k,v in rows.items()})
        write()
        print(name,{k:round(float(v["rate"] if isinstance(v,dict) else v),4)
                    for k,v in item["metrics"].items()},flush=True)
    if args.examples:
        results["demos"]=demos(model)
        write()
    for label in args.tests:
        ds=D.scripts(args.seed,args.n,label)
        record("plan-"+label,translated(model,ds,check_voice=not args.skip_voice))
    for s in args.splits:
        for kind in args.scenes:
            if kind in ("flow","clarify"):
                z=chain(model,args.scene_n,args.seed,s,kind=="clarify")
            else:
                z=isolated_scenes(model,args.scene_n,args.seed,kind,s)
            record(kind+"-"+s,z)
    write()
    np.savez_compressed(dest.with_suffix(".npz"),**indicators)
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("ckpt",type=Path)
    p.add_argument("--seed",type=int,default=861044)
    p.add_argument("--tests",nargs="*",default=["canonical","train","quote","cross","novel","unseen"])
    p.add_argument("--splits",nargs="*",default=["train","pair","unseen"])
    p.add_argument("--scenes",nargs="*",default=["single","multi","reject","change","detail","flow","clarify"])
    p.add_argument("--n",type=int,default=96)
    p.add_argument("--scene-n",type=int,default=120)
    p.add_argument("--out",type=Path,default=Path("results/joint-dev"))
    p.add_argument("--skip-voice",action="store_true")
    p.add_argument("--examples",action="store_true")
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    m=Joint.load(a.ckpt,a.device)
    print("coefficients",counts(m),flush=True)
    evaluate(m,a,a.out/a.ckpt.stem)


if __name__=="__main__":
    main()
