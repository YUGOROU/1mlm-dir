"""Length extrapolation under intervention. All synthetic, no external tools."""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import episodes as E
from . import language as L
from .edit import install,trace
from .evaluate import data,seed_for,evaluate
from .experiment import load,batches,encode
from .memory import shifted
from .net import counts


class Trim(nn.Module):
    """Optional deployment experiment. A 7-coefficient, scalar ReLU network."""
    def __init__(self, scores,tau=.03):
        super().__init__()
        self.linear=scores
        self.a=nn.Parameter(torch.tensor([1.,1.]),requires_grad=False)
        self.b=nn.Parameter(torch.tensor([-tau,tau-1]),requires_grad=False)
        self.c=nn.Parameter(torch.tensor([1.,-1.])/(1-2*tau),requires_grad=False)
        self.d=nn.Parameter(torch.tensor([0.]),requires_grad=False)

    def forward(self,x):
        # Inference only. Exact p=0,1 map to +/-inf; the scan uses
        # exclusive prefix sums, never a difference of two infinities.
        p=self.linear(x).sigmoid()[...,None]
        q=(F.relu(p*self.a+self.b)*self.c).sum(-1)+self.d
        q=torch.where(p[...,0]>=-self.b[1],1.,q)
        return torch.logit(q.clamp(0,1))


def variant(base,technique):
    model=copy.deepcopy(base)
    if technique.startswith("scale"):
        install(model,float(technique[5:]))
    elif technique=="length":
        model.read.gain_by_length=True
    elif technique.startswith("trim"):
        model.read.scores=Trim(model.read.scores,float(technique[4:])).to(next(model.parameters()).device)
    elif technique.startswith("no_"):
        model.disabled=(technique[3:],)
    elif technique!="base":
        raise ValueError(technique)
    assert counts(model)["total"]<=1_000_000
    return model.eval()


def gaps(seed,n,gap):
    # Same short prefix and the same first k decoys across all gap lengths.
    out=[]
    for i in range(n):
        r=random.Random(seed_for(seed,f"anchor{i}"))
        pair=E.counter_pair(r,4,kind="now")
        s,f=pair[0].user[0][1:3]
        distractors=[p for p in E.keys("train") if p!=(s,f) and (p[0]==s or p[1]==f)]
        extra=[row for _ in range(gap) for row in E.round_pair(r,*r.choice(distractors),"train")]
        for e in pair:
            e.history.extend(extra)
            assert E.answer(e.history,e.user)==e.target
            out.append(e)
    return out


@torch.inference_mode()
def exact_bits(model,ds,b):
    ok=np.zeros(len(ds),dtype=np.uint8)
    for group in batches(ds,b):
        h,u,y=encode([e for i,e in group],model.grammar,next(model.parameters()).device)
        p=model.prob(model.prepare(h,u),shifted(y))
        if not torch.isfinite(p).all():
            raise FloatingPointError(model.cfg)
        hits=((p.argmax(-1)==y)|(y==L.PAD)).all(-1)
        ok[[i for i,e in group]]=hits.cpu().numpy()
    return ok


def run(path,args):
    model=load(path,args.device)
    variants={k:variant(model,k) for k in args.methods}
    report={"model":path.name,"cfg":model.cfg.to_dict(),"seed":args.seed,
            "params":{k:counts(m) for k,m in variants.items()},"n":args.n,"scores":{}}
    full={}
    tasks=[*args.controls]+[f"gap{n}" for n in args.gaps]
    for label in tasks:
        delayed=label.startswith("gap")
        if delayed:
            n=int(label[3:])
            ds=gaps(args.seed,args.n,n)
            b=max(2,min(32,8000//max(1,n)))
        else:
            ds=data(args.seed,label,args.n)
            b=32
        paired=delayed or label in ("now","first","inert","distant")
        report["scores"][label]={}
        for tag,m in variants.items():
            hits=exact_bits(m,ds,b)
            entry=dict(em=float(hits.mean()))
            full[f"{label}_{tag}"]=hits
            if paired:
                entry["pair"]=float((hits[::2]&hits[1::2]).mean())
            if args.trace and delayed and tag in ("base","scale1.5"):
                entry["trace"]=trace(m,ds,b)
            report["scores"][label][tag]=entry
        print(path.stem,label,{k:round(v.get("pair",v["em"]),4)
                              for k,v in report["scores"][label].items()},flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/(path.stem+".json")).write_text(json.dumps(report,indent=2)+"\n")
    np.savez_compressed(args.out/(path.stem+".npz"),**full)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--methods",nargs="+",default=["base","scale1.5","trim0.03"])
    p.add_argument("--controls",nargs="*",default=["common","cross","ellipsis","offer","first","inert","list16","long_context"])
    p.add_argument("--gaps",nargs="*",type=int,default=[0,12,60,252,1020])
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--device",default="cpu")
    p.add_argument("--trace",action="store_true")
    a=p.parse_args()
    for path in a.paths:
        run(path,a)


if __name__=="__main__":
    main()
