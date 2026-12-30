"""Compose a six-sentence explanation of choices in a preceding dialogue.

The counterfactual probe uses *reference* suggestions, with a single
proposal changed. In a rollout, the targets are the names actually present
in earlier generated Japanese. An internal plan is not a substitute.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch

from . import days as D
from . import protocol as P
from . import scenes as S
from .eval_joint import idea,ordered,aggregate
from .evaluate import seed_for
from .joint import Session,Joint,reply_batch,talk_prompt
from .net import counts


def summary_metrics(reply,items,withdrawn=()):
    t=reply.text
    names=[S.IDEAS[i].name for i in items if i is not None]
    alternating=[term for i in items if i is not None for term in (S.IDEAS[i].name,S.IDEAS[i].reason)]
    exact=(len(set(names))==3 and all(t.count(k)==1 for k in names)
           and sum(t.count(k) for k in S.NAMES)==3 and ordered(t,names))
    content=exact and ordered(t,alternating)
    six=t.count("。")==6 and t.endswith("。")
    code=P.describe(reply.agenda)
    return dict(valid=bool(t),chars=len(t),six=six,names=exact,ordered_reasons=content,
                exact=content and six,plan_correct=code.get("items")==items,
                plan_present=bool(code),stale=any(S.IDEAS[i].name in t for i in withdrawn if i is not None))


def row(u,y):
    return dict(user=u,text=y.text,agenda=P.describe(y.agenda),error=y.error)


def summarize(stats,reps,extra=None):
    return dict(n=len(stats),metrics=aggregate(stats),examples=reps,extra=extra or {}),{
        k:np.asarray([z[k] for z in stats]) for k in stats[0]}


def make_pair(rng,split="train"):
    """Preserve the user and change only the first proposal and its reason."""
    items=D.candidates(rng,unseen=True)
    d=D.day(rng,unseen=True,split=split,items=items)
    first=P.parse(d[0].code)["item"]
    o=S.IDEAS[first]
    new=rng.choice([q for q in S.compatible(o.domain,o.a,o.b) if q.idx!=first])
    changed=[D.suggest(rng,d[0].user,new),*d[1:3]]
    items2=items.copy()
    items2[o.domain]=new
    assert not D.held(items2)
    return [(d[:3],d[-1].user,[v.idx for v in items]),
            (changed,d[-1].user,[v.idx for v in items2])]


@torch.inference_mode()
def probe(m,n,seed,split="train"):
    rng=random.Random(seed_for(seed,"paired-summaries-"+split))
    pairs=[z for _ in range(n) for z in make_pair(rng,split)]
    sessions=[Session(transcript=D.transcript(m.lexicon,h,m.agenda)) for h,x,items in pairs]
    lengths=[len(talk_prompt(P.history_view(s.transcript,m.view)+[m.lexicon.encode(x)],9999)) for s,(h,x,items) in zip(sessions,pairs)]
    pred=reply_batch(m,sessions,[x for _,x,_ in pairs],limit=192)
    results=[]
    examples=[]
    for i in range(n):
        stats={}
        example=[]
        for j,label in enumerate(("withheld","seen_group")):
            h,x,items=pairs[2*i+j]
            y=pred[2*i+j]
            r=summary_metrics(y,items)
            stats.update({label+"_"+k:v for k,v in r.items()})
            example.append(dict(prior=[[e.user,e.text,e.code if m.agenda else []] for e in h],
                                target=items,out=row(x,y)))
        stats["both"]=stats["withheld_exact"] and stats["seen_group_exact"]
        stats["both_names"]=stats["withheld_names"] and stats["seen_group_names"]
        results.append(stats)
        if i<2 or not stats["both"] and len(examples)<4:
            examples.append(dict(i=i,pair=example,stats=stats))
    return summarize(results,examples,dict(prefix_mean=mean(lengths),
                                           truncated=sum(x>m.context+3 for x in lengths)))


def targets(rng,mode):
    # IDs only define the condition values. No item is prescribed to the LM.
    spec=[rng.choice(S.IDEAS[i:i+12]) for i in (0,12,24)]
    order=rng.sample(range(3),3)
    out=[]
    for j,d in enumerate(order):
        t=spec[d]
        x=D.opening(rng,t,split="unseen" if mode=="unseen" else "train")
        ok=[u.idx for u in S.compatible(d,t.a,t.b)]
        out.append((x,d,ok,"suggest"))
        if mode in ("revise","twice") and j<2:
            if j==0:
                out.append((rng.choice(S.REJECT[1:]),d,ok,"reject"))
                if mode=="twice":
                    out.append((rng.choice(S.REJECT[1:]),d,ok,"reject"))
            else:
                x,new=D.revision(rng,t,"change")
                assert new.a!=t.a or new.b!=t.b
                new_ok=[u.idx for u in S.compatible(d,new.a,new.b)]
                out.append((x,d,new_ok,"change"))
    return out,rng.choice(D.NEW_SUMMARY if mode=="reword" else D.SUMMARIZE)


@torch.inference_mode()
def rollout(m,n,seed,mode):
    rng=random.Random(seed_for(seed,"compose-"+mode))
    docs=[targets(rng,mode) for _ in range(n)]
    sessions=[Session() for _ in docs]
    choices=[[None]*3 for _ in docs]
    withdrawn=[[] for _ in docs]
    trace=[[] for _ in docs]
    prompts=[[] for _ in docs]
    score=[dict(criteria=True,revisions=True,proposal_reasons=True,agendas=True,
                proposal_only=True) for _ in docs]
    for j in range(len(docs[0][0])):
        x=[spec[j][0] for spec,last in docs]
        for i,s in enumerate(sessions):
            prompts[i].append(len(talk_prompt(P.history_view(s.transcript,m.view)+[m.lexicon.encode(x[i])],9999)))
        answers=reply_batch(m,sessions,x)
        for i,(spec,_) in enumerate(docs):
            u,d,ok,act=spec[j]
            y=answers[i]
            k=idea(y.text)
            prev=choices[i][d]
            if act!="suggest":
                withdrawn[i].append(prev)
                passed=k is not None and k!=prev and k in ok
                score[i][act+"_pass"]=score[i].get(act+"_pass",True) and passed
                score[i]["revisions"]&=passed
                score[i][act+"_repeat"]=score[i].get(act+"_repeat",False) or (prev is not None and k==prev)
                if act=="reject":
                    score[i]["fresh"]=score[i].get("fresh",True) and passed and k not in withdrawn[i]
            else:
                score[i]["proposal_only"]&=k in ok
            choices[i][d]=k
            score[i]["criteria"]&=k in ok
            score[i]["proposal_reasons"]&=k is not None and S.IDEAS[k].reason in y.text
            c=P.describe(y.agenda)
            score[i]["agendas"]&=k is not None and c.get("item")==k and c.get("domain")==d
            trace[i].append({**row(u,y),"act":act,"ok":ok,"choice":k})
    last=[x for _,x in docs]
    for i,s in enumerate(sessions):
        prompts[i].append(len(talk_prompt(P.history_view(s.transcript,m.view)+[m.lexicon.encode(last[i])],9999)))
    outputs=reply_batch(m,sessions,last,limit=192)
    examples=[]
    paths=Counter()
    for i,(items,y) in enumerate(zip(choices,outputs)):
        z=score[i]
        z.update(summary_metrics(y,items,withdrawn[i]))
        z["was_held"]=None not in items and sum(items)%3==2
        z["complete"]=z["exact"] and z["criteria"] and z["revisions"] and not z["stale"]
        z["all_turns"]=z["complete"] and z["proposal_reasons"]
        z["truncated"]=max(prompts[i])>m.context+3
        z["last_prefix"]=prompts[i][-1]
        paths[tuple(items)]+=1
        trace[i].append(row(last[i],y))
        if i<4 or (not z["complete"] and len(examples)<8):
            examples.append(dict(i=i,visible_choices=items,score=z,trace=trace[i]))
    held=[z for z in score if z["was_held"]]
    return summarize(score,examples,dict(distinct_paths=len(paths),held=len(held),
                                         held_complete=sum(z["complete"] for z in held),
                                         distinct_strings=len({o.text for o in outputs})))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+",type=Path)
    p.add_argument("--out",type=Path,default=Path("results/day-dev"))
    p.add_argument("--seed",type=int,default=861040)
    p.add_argument("--tasks",nargs="+",default=["pair","regular","revise","reword","unseen"])
    p.add_argument("--n",type=int,default=60)
    p.add_argument("--device",default="cpu")
    p.add_argument("--view",choices=P.VIEWS)
    p.add_argument("--focus",choices=P.FOCUS)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for path in a.paths:
        m=Joint.load(path,a.device)
        if a.view:
            m.view=a.view
        if a.focus:
            m.focus=a.focus
        report=dict(view=m.view,focus=m.focus,model=path.name,seed=a.seed,agenda=m.agenda,context=m.context,
                    coefficients=counts(m),tasks={})
        all_bits={}
        for key in a.tasks:
            if key=="pair":
                stats,arrays=probe(m,a.n,a.seed)
            else:
                stats,arrays=rollout(m,a.n,a.seed,key)
            all_bits.update({key+"_"+k:v for k,v in arrays.items()})
            report["tasks"][key]=stats
            print(path.name,key,{k:round(v,3) for k,v in stats["metrics"].items()},flush=True)
            (a.out/(path.stem+".json")).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
        np.savez_compressed(a.out/(path.stem+".npz"),**all_bits)


if __name__=="__main__":
    main()
