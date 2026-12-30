"""Manipulate just the model's self-written addresses with its dictionary held fixed."""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import protocol as P, experiences as X, eval_open as E, language as L
from .evaluate import seed_for
from .joint import Joint,Session,reply_batch
from .net import counts


def swapped(session):
    # Never look up the truth, user words or even the type of question.
    result=deepcopy(session)
    if len(result.transcript)<4:
        return None
    a,b=result.transcript[1],result.transcript[3]
    if not all(len(x)==5 and x[0]==P.NOTE and x[-1]==P.SEP and
               L.OPEN<=x[3]<L.VOCAB and x[3] in result.words for x in (a,b)):
        return None
    if a[3]==b[3]:
        return None
    a[3],b[3]=b[3],a[3]
    assert result.words==session.words and result.order==session.order
    return result


def erased(s):
    return Session(words=s.words.copy(),order=s.order)


@torch.inference_mode()
def run(m,mode,seed,n):
    scripts=E.suite(m.lexicon,seed,mode,n)
    rng=random.Random(seed_for(seed,"permute-"+mode))
    addresses=[tuple(rng.sample(range(L.OPEN,L.VOCAB),64)) for _ in range(n)]
    sess=[Session(order=addresses[i//2]) for i in range(2*n)]
    before=[[] for _ in scripts]
    for j in range(5):
        out=reply_batch(m,sess,[s.turns[j].user for s in scripts],limit=100)
        for i,y in enumerate(out):
            before[i].append(y)
    alt=[swapped(s) for s in sess]
    evidence=[{} for _ in scripts]
    flags=[]
    examples=[]
    for tag,states in (("original",sess),("swapped",alt),("erased",[erased(z) for z in sess])):
        ids=[k for k,s in enumerate(states) if s is not None]
        for act in (P.ORIGINAL,P.LATEST):
            prompt=[scripts[i].turns[scripts[i].acts.index(act)].user for i in ids]
            answers=reply_batch(m,[deepcopy(states[i]) for i in ids],prompt,limit=100)
            for i,y in zip(ids,answers):
                evidence[i].setdefault(tag,[]).append(y.text)
    for i,(s,e) in enumerate(zip(scripts,evidence)):
        pre=[E.visible_score(s,j,y) for j,y in enumerate(before[i])]
        values=[s.first,s.last]
        z=dict(enrolled=all(p["strict"] for p in pre[:2]),all_five=all(p["strict"] for p in pre),
               bindings=all(y.interval is not None and s.turns[j].user[slice(*y.interval)]==values[j]
                            for j,y in enumerate(before[i][:2])),
               available=alt[i] is not None)
        for tag in ("original","swapped","erased"):
            names=values[::-1] if tag=="swapped" else values
            texts=e.get(tag,["",""])
            z[tag]=all(t in X.options(s.domain,a,v) for t,a,v in zip(texts,(P.ORIGINAL,P.LATEST),names))
            z[tag+"_contains"]=all(v in t and names[1-j] not in t for j,(t,v) in enumerate(zip(texts,names)))
        z["follows_both"]=z["original"] and z["swapped"]
        z["follows_names"]=z["original_contains"] and z["swapped_contains"]
        flags.append(z)
        if i<2 or (not z["follows_both"] and len(examples)<4):
            examples.append(dict(i=i,given=[t.user for t in s.turns[:5]],shown=[y.text for y in before[i]],
                        dictionary=sess[i].words,first_two=sess[i].transcript[:4],
                        topic=s.domain,expected=values,answers=e,result=z))
    out={k:np.array([z[k] for z in flags],np.uint8).reshape(n,2) for k in flags[0]}
    report=dict(n=2*n,pairs=n,metrics={k:float(z.mean()) for k,z in out.items()},
                paired={k:float(z.all(1).mean()) for k,z in out.items()},examples=examples)
    return report,out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+",type=Path)
    p.add_argument("--seed",type=int,default=838291)
    p.add_argument("--n",type=int,default=64)
    p.add_argument("--modes",nargs="+",default=["held","nonce","long","foreign"])
    p.add_argument("--out",type=Path,default=Path("results/address"))
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for path in a.paths:
        m=Joint.load(path,a.device)
        assert hasattr(m.speech,"boundary")
        result=dict(model=path.name,seed=a.seed,params=counts(m),tests={})
        scores={}
        for mode in a.modes:
            z,b=run(m,mode,a.seed,a.n)
            result["tests"][mode]=z
            scores.update({mode+"_"+k:v for k,v in b.items()})
            print(path.stem,mode,{k:round(v,4) for k,v in z["metrics"].items()},flush=True)
            (a.out/(path.stem+".json")).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
            np.savez_compressed(a.out/(path.stem+".npz"),**scores)


if __name__=="__main__":
    main()
