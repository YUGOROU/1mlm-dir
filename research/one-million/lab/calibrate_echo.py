"""Fit 1 or 25 Japanese repetition coefficients by exact marginal NLL.

Training inputs: author-supported train splits only. Human strings and the
human-trained checkpoints are not written to the reports.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import time
import numpy as np
import torch

from . import eval_spoken as V, echo as E
from .corpora import rows
from .decode_spoken import decoded,generate
from .net import counts
from .spoken import END,PAD
from .train_spoken import load


def samples(codec,n,seed):
    rng=random.Random(seed)
    stats={}
    cases=[]
    for kind,requested in (("real",2*n),("short",n),("long",n)):
        selected=rng.sample(list(rows(kind,"train")),requested)
        start=len(cases)
        for doc in selected:
            allowed=[i for i in range(1,len(doc)) if doc[i][1] and (kind=="real" or doc[i][0]==1)]
            if not allowed:
                continue
            j=rng.choice(allowed)
            s,y=doc[j]
            cases.append((V.prefix(codec,doc[:j],s),codec.encode(y)+[END]))
        stats[kind]=len(cases)-start
    return cases,stats


@torch.no_grad()
def collect(m,cases,batch=12):
    device=next(m.parameters()).device
    order=sorted(cases,key=lambda z:len(z[0])+len(z[1]))
    blocks=[]
    for i in range(0,len(order),batch):
        g=order[i:i+batch]
        n=max(len(x)+len(y) for x,y in g)
        seq=torch.tensor([x+y+[PAD]*(n-len(x)-len(y)) for x,y in g],device=device)
        x,y=seq[:,:-1],seq[:,1:]
        loc=((torch.arange(1,n,device=device)[None]>=torch.tensor([len(a) for a,b in g],device=device)[:,None])&y.ne(0)).nonzero(as_tuple=True)
        cat=E.classes(x,loc,m.core.emb.weight.size(0))
        p=m(x)[loc]
        masses=E.totals(p.double(),cat)
        goal=cat.gather(1,y[loc][:,None]).flatten()
        initial=-p.gather(1,y[loc][:,None]).clamp_min(1.e-30).log().flatten()
        blocks.append([z.cpu() for z in (masses,goal,initial)])
    return [torch.cat(t) for t in zip(*blocks)]


def fit(data,d,l2=.5):
    masses,goal,initial=data
    masses=masses/masses.sum(-1,keepdim=True)
    logmass=masses.log()
    theta=torch.zeros(d,dtype=torch.float64,requires_grad=True)
    label=torch.bincount(goal,minlength=E.NCLASS)
    opt=torch.optim.LBFGS([theta],max_iter=150,line_search_fn="strong_wolfe",
                            tolerance_grad=1.e-8,tolerance_change=1.e-11)
    calls=[]
    def closure():
        opt.zero_grad(set_to_none=True)
        a=E.expand(theta)
        obj=torch.logsumexp(logmass+a,1).sum()-label.double()@a
        obj=obj+.5*l2*theta.square().sum()
        obj.backward()
        calls.append(float(obj.detach()))
        return obj
    opt.step(closure)
    with torch.no_grad():
        delta=E.change(masses,goal,theta)
        assert abs(float(delta.sum()+.5*l2*theta.square().sum())-calls[-1])<.0001
        assert delta.sum()<=1.e-6
        report=dict(positions=len(goal),l2=l2,labels=label.tolist(),iterations=len(calls),
                    v0=masses.sum(0).tolist(),before=float(initial.double().mean()),
                    after=float((initial+delta).mean()),norm_grad=float(theta.grad.norm()),
                    theta=theta.detach().tolist())
    return theta.detach().float(),report


def grams(s,n):
    return Counter(s[i:i+n] for i in range(len(s)+1-n))


def f1(s,t):
    a,b=grams(s,2),grams(t,2)
    return 2*sum((a&b).values())/max(1,sum(a.values())+sum(b.values()))


def human_generation(m,c,split,limit=80,max_count=0):
    bins=V.context_items(c,"real",split)
    records=[]
    for (_,who),group in sorted(bins.items()):
        for j,(doc,h,y) in enumerate(group):
            if y:
                records.append((doc,V.prefix(c,h,who),y,group[(j+1)%len(group)][2]))
    if max_count:
        records=records[:max_count]
    result=generate(m,[z[1] for z in records],limit=limit)
    texts=[decoded(c,z) or "" for z in result]
    def features(t,ref,fake):
        bigram=f1(t,ref)
        other=f1(t,fake)
        g=grams(t,4)
        return dict(valid=int(bool(t)),long=int(len(t)>=20),length=len(t),
                    repeated4=int(max(g.values(),default=0)>1),
                    loop=int(re.search(r"(.{1,12})\1\1",t) is not None),
                    bigram=bigram,other=other,contrast=bigram-other,identical=int(t==ref))
    items=[features(t,ref,f) for t,(_,p,ref,f) in zip(texts,records)]
    array={k:np.asarray([q[k] for q in items]) for k in items[0]}
    meta=dict(n=len(records),unique=len(set(texts)-{""}),**{k:float(a.mean()) for k,a in array.items()})
    ref_counts=Counter(t for t in texts if t)
    meta["most_common_count"]=max(ref_counts.values(),default=0)
    array["dialog"]=np.array([z[0] for z in records])
    return meta,{"generation_"+key:v for key,v in array.items()}


def apply(args,path):
    m,c=load(path,args.device)
    m.eval()
    start=time.perf_counter()
    fitfile=args.fit_dir/(path.stem+".json")
    if args.load_fit:
        details=json.loads(fitfile.read_text())
        assert details["initial"]==path.name
    else:
        cases,part=samples(c,args.n,args.seed)
        signature=hashlib.sha256(json.dumps(cases,separators=(",",":")).encode()).hexdigest()
        data=collect(m,cases)
        details=dict(initial=path.name,seed=args.seed,train=part,signature=signature,fit={},
                     read_sec=time.perf_counter()-start)
        for key,dim in (("same",1),("speaker",25)):
            t0=time.perf_counter()
            weight,fit_record=fit(data,dim)
            fit_record["sec"]=time.perf_counter()-t0
            details["fit"][key]=fit_record
            print(path.stem,key,"fit",fit_record['before'],fit_record['after'],weight.tolist(),flush=True)
        fitfile.write_text(json.dumps(details,indent=2)+"\n")
        del data,cases
    if args.fit_only:
        return
    for mode in args.modes:
        tag=path.stem+"-"+mode
        model=(m if mode=="base" else E.Calibrated(m,torch.tensor(details["fit"][mode]["theta"]))).eval()
        state=dict(initial=path.name,mode=mode,params=counts(model),split=args.split,
                   fit=fitfile.name,tests={})
        assert state["params"]["total"]<=1_000_000
        bits={}
        for test in args.tests:
            t0=time.perf_counter()
            if test=="generation":
                row,arr=human_generation(model,c,args.split,max_count=args.limit)
            elif test=="delayed":
                row,arr=V.delayed_test(model,c,args.split,args.limit)
            else:
                row,arr=V.context_test(model,c,test,args.split,args.limit)
            state["tests"][test]=row
            bits.update(arr)
            print(tag,test,row,round(time.perf_counter()-t0),flush=True)
            (args.out/(tag+".json")).write_text(json.dumps(state,indent=2)+"\n")
            np.savez_compressed(args.out/(tag+".npz"),**bits)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="*",type=Path,default=[Path("work/retaining/replay-r1-71.pt"),
                                        Path("work/spoken/shift-r1-71-post.pt")])
    p.add_argument("--n",type=int,default=1024)
    p.add_argument("--seed",type=int,default=788123)
    p.add_argument("--modes",nargs="+",choices=["base","same","speaker"],default=["base","same","speaker"])
    p.add_argument("--tests",nargs="+",default=["generation","real","delayed"])
    p.add_argument("--split",choices=["dev","test"],default="test")
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--fit-only",action="store_true")
    p.add_argument("--load-fit",action="store_true")
    p.add_argument("--device",default="cpu")
    p.add_argument("--fit-dir",type=Path,default=Path("results/echo-fit"))
    p.add_argument("--out",type=Path,default=Path("results/echo-test"))
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    a.fit_dir.mkdir(exist_ok=True,parents=True)
    for path in a.paths:
        apply(a,path)

if __name__=="__main__":
    main()

