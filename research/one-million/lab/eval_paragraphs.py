"""Assess new combinations of detailed explanations from raw Japanese.

The names in the LIVE task are the proposals observed in the model's own
Japanese replies. Pair tests and supplied-plan controls are separate tasks.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import days as D, scenes as S, protocol as P, paragraphs as C
from .train_paragraphs import REQUESTS,ALT
from .eval_joint import idea,aggregate
from .eval_days import make_pair,targets,row
from .evaluate import seed_for
from .joint import Joint,Session,Output,talk_prompt,reply_batch,END
from .net import counts
from .decode_spoken import generate

LIMIT=768


def check(text,k):
    if k is None:
        return False,False,False,False
    q=S.IDEAS[k]
    parts=text.split("。")
    six=len(parts)==7 and not parts[-1] and all(parts[:6])
    right=six and q.name in parts[0] and all(t==q.name or t not in text for t in S.NAMES)
    reason=six and q.reason in parts[1]
    steps=six and all(s in v for s,v in zip(q.steps,parts[2:6]))
    # Additional strict form: every character must be covered by training
    # expressions. This is not an open-domain measure of naturalness.
    pattern=(right and reason and steps
             and parts[0] in (q.name+"がいいと思うよ","おすすめは"+q.name+"だよ",q.name+"にしよう")
             and parts[1] in (q.reason+"からね",q.reason+"よ")
             and all(parts[j+2] in [p+t for p in choices] for j,(t,choices) in enumerate(zip(
                 q.steps,[("まず、","最初に、","まずは",""),("次に、","それから、",""),
                          ("そのあと、",""),("最後に、","あとは、","")]))))
    return right,reason,steps,pattern


def grade(y,expected):
    n=len(expected)
    pages=y.text.splitlines() if y.text else []
    obs=[check(pages[j] if j<len(pages) else "",v) for j,v in enumerate(expected)]
    stopped=bool(y.ids) and y.ids[-1]==END
    shape=(len(pages)==n and stopped and y.text.count("。")==6*n)
    plan=P.describe(y.agenda).get("items")==expected
    exact=shape and all(all(z[:3]) for z in obs)
    return dict(chars=len(y.text.replace("\n","")),symbols=len(y.ids),pages=len(pages),
                stopped=stopped,valid=bool(y.text),structure=shape,plan=plan,
                first=all(obs[0][:3]),last=all(obs[-1][:3]),names=shape and all(t[0] for t in obs),
                reasons=shape and all(t[1] for t in obs),steps=shape and all(t[2] for t in obs),
                exact=exact,forms=shape and all(t[3] for t in obs),joint=plan and exact)


def summary(samples,traces,paired):
    metrics=aggregate(samples)
    values={k:np.asarray([v[k] for v in samples]) for k in samples[0]}
    both={}
    if paired:
        for key in ("plan","structure","names","steps","exact","forms","joint"):
            v=values[key]
            values[key+"_pair"]=v[::2]&v[1::2]
            both[key]=float(values[key+"_pair"].mean())
    examples=[]
    good=bad=0
    stride=2 if paired else 1
    for i in range(0,len(samples),stride):
        passed=all(v["exact"] for v in samples[i:i+stride])
        if (passed and good>=2) or (not passed and bad>=3):
            continue
        if passed:
            good+=1
        else:
            bad+=1
        examples.extend(dict(i=i+j,score=samples[i+j],**traces[i+j]) for j in range(stride))
    return dict(n=len(samples),metrics=metrics,paired=both,examples=examples),values


@torch.inference_mode()
def given(m,ss,users,items):
    """Diagnostic only. Consume a prescribed outline; never call for LIVE."""
    starts=[P.outline(ids)+[P.EXPAND] for ids in items]
    if m.layout in ("local","split"):
        sequences=C.continuation(m.speech,starts,LIMIT)
    elif m.layout=="stream":
        prompts=[talk_prompt(P.history_view(s.transcript,m.view)+[m.lexicon.encode(u)],m.context)+header
                 for s,u,header in zip(ss,users,starts)]
        sequences=[z+t for z,t in zip(starts,generate(m.speech,prompts,limit=LIMIT-8))]
    else:
        raise ValueError(m.layout)
    all_y=[]
    for seq in sequences:
        y=Output(mode="prescribed",ids=seq,agenda=seq[:7])
        try:
            if seq[-1]!=END:
                raise ValueError("no end")
            _,y.text=C.split(m.lexicon,{},seq[:-1])
        except (UnicodeError,ValueError) as err:
            y.error=str(err)
        all_y.append(y)
    return all_y


@torch.inference_mode()
def reference(m,n,seed,key):
    rng=random.Random(seed_for(seed,"length-reference"))
    paired=key=="pair"
    docs=[]
    for _ in range(n):
        pair=make_pair(rng)
        ask=rng.randrange(len(REQUESTS))
        for hist,_,ids in (pair if paired else pair[:1]):
            if key in ("one","two"):
                hist=hist[:1 if key=="one" else 2]
                ids=sorted(P.parse(z.code)["item"] for z in hist)
            if key=="reversed":
                ids=ids[::-1]
            docs.append((hist,REQUESTS[ask],ids))
    ss=[Session(transcript=D.transcript(m.lexicon,t,True)) for t,_,_ in docs]
    users=[u for _,u,_ in docs]
    expected=[ids for _,_,ids in docs]
    if key in ("given","reversed"):
        outputs=given(m,ss,users,expected)
    else:
        outputs=reply_batch(m,ss,users,limit=LIMIT)
    samples=[]
    traces=[]
    for y,(h,u,ids) in zip(outputs,docs):
        samples.append(grade(y,ids))
        traces.append(dict(expected=ids,prior=[[t.user,t.text,t.code] for t in h],reply=row(u,y)))
    return summary(samples,traces,paired)


@torch.inference_mode()
def live(m,n,seed,key):
    rng=random.Random(seed_for(seed,"long-live"))
    docs=[targets(rng,"regular")[0] for _ in range(n)]
    ss=[Session() for _ in docs]
    chosen=[[None]*3 for _ in docs]
    ok=[True]*n
    trace=[[] for _ in docs]
    for j in range(3):
        users=[d[j][0] for d in docs]
        ans=reply_batch(m,ss,users,limit=144)
        for i,(d,y) in enumerate(zip(docs,ans)):
            u,domain,valid,_=d[j]
            idx=idea(y.text)
            chosen[i][domain]=idx
            ok[i]&=idx in valid and S.IDEAS[idx].reason in y.text
            trace[i].append(dict(valid=valid,**row(u,y)))
    questions=REQUESTS if key=="live" else ALT
    asks=[rng.choice(questions) for _ in docs]
    answers=reply_batch(m,ss,asks,limit=LIMIT)
    samples=[]
    traces=[]
    for i,(z,y,items) in enumerate(zip(ok,answers,chosen)):
        values=grade(y,items)
        held=None not in items and sum(items)%3==2
        values.update(held=held,proposals=z,complete=values["exact"] and z,
                      complete_held=held and z and values["exact"])
        samples.append(values)
        traces.append(dict(prior=trace[i],expected=items,reply=row(asks[i],y)))
    return summary(samples,traces,False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+",type=Path)
    p.add_argument("--out",type=Path,default=Path("results/paragraph-test"))
    p.add_argument("--n",type=int,default=64)
    p.add_argument("--seed",type=int,default=872103)
    p.add_argument("--tasks",nargs="+",default=["one","two","pair","live","given","reversed","alt"])
    p.add_argument("--device",default="cpu")
    p.add_argument("--view",choices=P.VIEWS)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for path in a.paths:
        m=Joint.load(path,a.device)
        if a.view:
            m.view=a.view
        report=dict(model=path.name,params=counts(m),seed=a.seed,layout=m.layout,view=m.view,tasks={})
        arrays={}
        for key in a.tasks:
            stats,bits=(live if key in ("live","alt") else reference)(m,a.n,a.seed,key)
            report["tasks"][key]=stats
            arrays.update({key+"_"+k:v for k,v in bits.items()})
            print(path.stem,key,{k:round(v,4) for k,v in stats["metrics"].items()},stats["paired"],flush=True)
            (a.out/f"{path.stem}.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
            np.savez_compressed(a.out/f"{path.stem}.npz",**arrays)


if __name__=="__main__":
    main()
