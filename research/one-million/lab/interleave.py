"""Recall topics in mixed, freely generated Japanese exchanges.

Only ordinary user messages enter reply_batch. Counterfactual siblings
differ in a single REPLACE utterance. No information about the target domain,
position, length of the dialogue, or split is passed to the network.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch

from . import protocol as P, experiences as X, eval_open as E
from .joint import Joint,Session,reply_batch
from .evaluate import seed_for
from .net import counts


def siblings(lx,rng,topics,kind="held"):
    order=rng.sample(range(4),topics)
    prior=[]
    recall=[]
    seen=[]
    for j,d in enumerate(order):
        while True:
            group=X.distinct(rng,d,kind,3 if j==0 else 2)
            if not any(x in y or y in x for x in group for y in seen):
                break
        seen+=group
        acts=[P.MENTION,P.REPLACE,rng.choice([P.NEGATIVE,P.POSITIVE]),
              rng.choice([P.TIPS,P.HEAR]),P.ORIGINAL,P.LATEST]
        seed=rng.getrandbits(64)
        twins=[X.script(lx,random.Random(seed),d,group[0],group[1+int(k and not j)],acts,
                        unseen=kind=="paraphrase") for k in (0,1)]
        prior.extend([(j,h,twins) for h in range(4)])
        recall.extend([(j,h,twins) for h in (4,5)])
    rng.shuffle(recall)
    docs=[[(j,h,ab[k]) for j,h,ab in prior+recall] for k in [0,1]]
    assert [i for i,((_,s,x),(_,t,y)) in enumerate(zip(*docs))
            if x.turns[s].user!=y.turns[t].user]==[1]
    return docs


@torch.inference_mode()
def run(m,docs):
    sess=[Session() for _ in docs]
    metrics=[[] for _ in docs]
    traces=[[] for _ in docs]
    turns=len(docs[0])
    for r in range(turns):
        inputs=[doc[r][2].turns[doc[r][1]].user for doc in docs]
        outputs=reply_batch(m,sess,inputs,limit=100)
        for i,(y,doc) in enumerate(zip(outputs,docs)):
            j,h,d=doc[r]
            score=E.visible_score(d,h,y)
            addr=P.address(y.ids)
            right=addr==(P.NOTE,P.NOTE_DOMAIN+d.domain)
            size=y.prompt_lengths or (0,0)
            score.update(address=right,topic=j,recall=h>=4,
                         intent=d.acts[h],read_one=size[0],read_two=size[1],
                         truncated=y.full_prompt>m.context+3)
            metrics[i].append(score)
            if i<12:
                traces[i].append(dict(user=inputs[i],response=y.text,error=y.error,
                         generated=y.agenda,correct=score["strict"],expected_topic=d.domain,
                         expected_act=E.NAMES[d.acts[h]],prefix_lengths=size))
    results=[]
    for rows in metrics:
        recall=[v for v in rows if v["recall"]]
        first=[v for v in recall if v["topic"]==0]
        enroll=[v for v in rows if v["intent"] in (P.MENTION,P.REPLACE)]
        assert len(first)==2 and len(enroll)==len(recall)
        results.append(dict(
            strict_all=all(v["strict"] for v in rows),
            before=all(v["strict"] for v in rows if not v["recall"]),
            introductions=all(v["strict"] for v in enroll),
            address_all=all(v["address"] for v in recall),
            all_recall=all(v["strict"] for v in recall),
            names=all(v["contains"] for v in recall),
            changed_topic=all(v["strict"] for v in first),
            changed_names=all(v["contains"] for v in first),
            changed_latest=all(v["strict"] for v in first if v["intent"]==P.LATEST),
            truncated=any(v["truncated"] for v in rows),
            valid_all=all(v["valid"] for v in rows)))
    bits={k:np.array([z[k] for z in results],np.uint8).reshape(-1,2) for k in results[0]}
    keys=["address","strict","contains","code","read_one","read_two","truncated"]
    reading=[s for rows in metrics for s in rows if s["recall"]]
    rates={k:mean(v[k] for v in reading) for k in keys}
    record=dict(pairs=len(docs)//2,turns=turns,paired={k:float(z.all(1).mean()) for k,z in bits.items()},
                rates={k:float(z.mean()) for k,z in bits.items()},recall=rates,
                examples=[dict(i=j,trace=traces[j]) for j in range(min(len(docs),2))])
    bad=next((k for k in range(2,min(len(docs),12)) if not results[k]["all_recall"]),None)
    if bad is not None:
        record["examples"].append(dict(i=bad,trace=traces[bad]))
    return record,bits


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+",type=Path)
    p.add_argument("--seed",type=int,default=838190)
    p.add_argument("--n",type=int,default=48)
    p.add_argument("--topics",type=int,nargs="+",default=[2,4],choices=[1,2,3,4])
    p.add_argument("--methods",nargs="+",choices=P.FOCUS,default=["all","address","recent"])
    p.add_argument("--modes",nargs="+",choices=E.MODES,default=["held"])
    p.add_argument("--device",default="cpu")
    p.add_argument("--out",type=Path,default=Path("results/interleave"))
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for path in a.paths:
        m=Joint.load(path,a.device)
        report=dict(path=path.name,n=a.n,seed=a.seed,view=m.view,params=counts(m),tests={})
        arrays={}
        for k in a.topics:
            for mode in a.modes:
                rng=random.Random(seed_for(a.seed,"interleave-"+str(k)+"-"+mode))
                docs=[d for _ in range(a.n) for d in siblings(m.lexicon,rng,k,mode)]
                for method in a.methods:
                    m.focus=method
                    key=f"{mode}-{k}-{method}"
                    s,bits=run(m,docs)
                    report["tests"][key]=s
                    arrays.update({key+"_"+task:v for task,v in bits.items()})
                    print(path.stem,key,{k:round(v,3) for k,v in s["paired"].items()},flush=True)
                    (a.out/(path.stem+".json")).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
                    np.savez_compressed(a.out/(path.stem+".npz"),**arrays)


if __name__=="__main__":
    main()
