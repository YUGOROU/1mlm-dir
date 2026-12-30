"""Matched continued training with varied earlier speech acts and false echoes.

The visible user commitments and the entire supervised answer are bit-identical
between both conditions. No hidden states or postprocessor take part in decoding.
"""
from __future__ import annotations
import argparse
import json
import random
import time
from pathlib import Path

import torch

from . import episodes as E
from . import language as L
from .experiment import dev_suites, load, save, encode, teacher
from .net import counts,schedule,update


def diversify(ep,rng):
    if rng.random()<.2 or not ep.history:
        return ep
    hist=[]
    for u,ans in zip(ep.history[::2],ep.history[1::2]):
        a,s,r,v=u
        if a in (L.MAY,L.OFFER) and rng.random()<.76:
            a=rng.choice([L.ASK,L.CHECK,L.FIRST,L.CHECK])
            v=L.NONE if a in L.NOVALUE else v
            u=a,s,r,v
        draw=rng.random()
        if draw<.45:
            ans=rng.choice(E.answer(hist,[u]))
        elif draw<.85:
            # Both replies that look authoritative and questions can refer
            # to an incorrect candidate. No new true commitments are added.
            act=rng.choice([L.HEARD,L.HEARD,L.VALUE,L.WAS,L.YES,L.FIX,L.BLANKED,L.CHANGE,
                            L.MAYACK,L.DROP,L.REMIND,L.UNKNOWN,L.ACCEPT,L.ALREADY,L.ASKBACK])
            val=L.NONE if act in L.NOVALUE else E.other_val(rng,r,"train",v)
            ans=act,s,r,val
        hist.extend([u,ans])
    assert len(hist)==len(ep.history)
    assert [z for z in ep.history if z[0] in (L.SET,L.CLEAR)]==[z for z in hist if z[0] in (L.SET,L.CLEAR)]
    if ep.user[0][0]!=L.GREET:
        assert E.answer(hist,ep.user)==ep.target
    return E.Episode(hist,ep.user,ep.target)


def run(path,seed,treatment,args):
    model=load(path,args.device)
    assert not hasattr(model.read,"history_delta")
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.98),weight_decay=.03)
    torch.manual_seed(1930+seed)
    rng=random.Random(810000+seed)
    noise=random.Random(810900+seed)
    trace=[]
    ds=dev_suites(seed=2300,n=48)
    t0=time.perf_counter()
    seen,words,total=0,0,0.
    for i in range(args.steps):
        model.train()
        batch=E.train_batch(rng,args.batch)
        if treatment=="mixed":
            batch=[diversify(e,noise) for e in batch]
        h,u,y=encode(batch,model.grammar,args.device)
        nll=model.nll(h,u,y)
        n=y.ne(L.PAD).sum()
        loss=nll.sum()/n
        update(model,opt,loss,schedule(i,args.steps,min(32,args.steps//10),args.lr))
        seen+=int(n)
        total+=float(nll.detach().sum())
        words+=int(n)
        if (i+1)%128==0 or i+1==args.steps:
            stats={k:teacher(model,v) for k,v in ds.items()}
            row=dict(step=i+1,ce=total/words,seen=seen,dev=stats,sec=time.perf_counter()-t0)
            print(seed,treatment,i+1,round(row["ce"],4),round(row["sec"]),
                  {k:round(v["em"],3) for k,v in stats.items()},flush=True)
            trace.append(row)
            total,words=0.,0
    stem=f"{treatment}-s{seed}"
    save(args.work/(stem+".pt"),model)
    info=dict(base=path.name,steps=args.steps,batch=args.batch,lr=args.lr,seed=seed,
              seconds=time.perf_counter()-t0,params=counts(model),method=treatment,
              scored=seen,curve=trace,torch=torch.__version__,device=args.device)
    (args.out/(stem+".json")).write_text(json.dumps(info,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+",type=Path)
    p.add_argument("--methods",nargs="+",choices=["continue","mixed"],default=["continue","mixed"])
    p.add_argument("--steps",type=int,default=512)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--lr",type=float,default=.0007)
    p.add_argument("--device",default="cpu")
    p.add_argument("--out",type=Path,default=Path("results/replay"))
    p.add_argument("--work",type=Path,default=Path("work/replay"))
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for path in a.paths:
        seed=int(path.stem.split("-s")[-1])
        for kind in a.methods:
            run(path,seed,kind,a)


if __name__=="__main__":
    main()
