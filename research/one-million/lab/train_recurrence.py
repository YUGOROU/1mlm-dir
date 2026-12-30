"""Optimize a convex binary problem exactly equivalent to next-token NLL."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from . import recurrence as R, train_revision as T, protocol as P
from .joint import Joint,CHAT
from .train_joint import Corpus,stack
from .train_days import content_hash
from .net import counts


@torch.inference_mode()
def features(net,x,y,score):
    states=[]
    hook=net.core.register_forward_hook(lambda sub,i,o:states.append(o))
    try:
        p=net(x)
    finally:
        hook.remove()
    h,=states
    indices,chat,plan=R.positions(x)
    take=score&chat
    seen=R.seen(x,p.size(-1))[take]
    prob=p[take].double()
    repeat=(seen*prob).sum(-1)
    fresh=((~seen)*prob).sum(-1)
    offset=repeat.clamp_min(1e-30).log()-fresh.clamp_min(1e-30).log()
    target=y[take]
    hit=seen.gather(1,target[:,None]).squeeze(-1)
    original=-prob.gather(1,target[:,None]).squeeze(-1).clamp_min(1.e-30).log()
    assert len(offset)>0 and torch.isfinite(offset).all()
    return dict(x=torch.cat((h[take],R.earlier(h,indices)[take]),1).cpu(),
                plan=plan[take].cpu(),offset=offset.cpu(),hit=hit.double().cpu(),
                original=original.cpu(),slot=((target>=P.ITEM)&(target<P.ITEM+P.N_ITEMS)&plan[take]).cpu())


def collect(m,a):
    tr=Corpus(m.lexicon,"train")
    net=m.speech.eval()
    rng=random.Random(730000+a.seed)
    other=random.Random(740000+a.seed)
    raw=hashlib.sha256()
    src=hashlib.sha256()
    hist=Counter()
    parts=[]
    labels=[]
    for i in range(a.batches):
        key=rng.choices(list(T.FIXED),weights=[z[0] for z in T.FIXED.values()])[0]
        egs,_,_=T.batch(key,T.FIXED[key][1],tr,False,rng,other,"prefix",raw)
        content_hash(src,egs)
        if egs[0][0][1]!=CHAT:
            continue
        assert all(e[0][1]==CHAT for e in egs)
        f=features(net,*stack(egs,a.device))
        hist[key]+=len(f["x"])
        labels.extend([list(T.FIXED).index(key)]*len(f["x"]))
        parts.append(f)
    joint={k:torch.cat([row[k] for row in parts]) for k in parts[0]}
    joint["kind"]=torch.tensor(labels)
    return joint,dict(signature=raw.hexdigest(),stream=src.hexdigest(),by_type=dict(hist))


def delta(offset,hit,g):
    return F.softplus(offset+g)-F.softplus(offset)-hit*g


def fit(data,scope,dim,regularizer):
    active=data["plan"] if scope=="plan" else torch.ones_like(data["plan"])
    x=data["x"][active,:dim].double()
    if dim==1:
        x=torch.ones_like(x)
    base,hit=data["offset"][active],data["hit"][active]
    theta=torch.zeros(dim,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([theta],max_iter=100,history_size=15,line_search_fn="strong_wolfe",
                          tolerance_grad=1.e-8,tolerance_change=1.e-11)
    logs=[]
    def closure():
        opt.zero_grad(set_to_none=True)
        obj=delta(base,hit,x@theta).sum()+regularizer*theta.square().sum()/2
        obj.backward()
        logs.append(float(obj.detach()))
        return obj
    opt.step(closure)
    assert logs[-1]<=1.e-6 and torch.isfinite(theta).all()
    gain=x@theta.detach()
    effect=delta(base,hit,gain)
    report=dict(rows=len(x),dim=dim,scope=scope,reg=regularizer,loss_change_sum=float(effect.sum()),
                mean_gain=float(gain.mean()),max_abs=float(gain.abs().max()),closure_calls=len(logs),
                grad=float(theta.grad.norm()),norm=float(theta.detach().norm()),slots={},
                before_nll=float(data["original"][active].mean()),
                after_nll=float((data["original"][active]+effect).mean()))
    for j,key in enumerate(T.FIXED):
        idx=(data["kind"][active]==j)&data["slot"][active]
        if idx.any():
            report["slots"][key]=dict(n=int(idx.sum()),gain=float(gain[idx].mean()),
                    before_repeat=float(base[idx].sigmoid().mean()),
                    after_repeat=float((base[idx]+gain[idx]).sigmoid().mean()),
                    nll_delta=float(effect[idx].mean()))
    return theta.detach().float(),report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path,default=Path("work/days/agenda-s92.pt"))
    p.add_argument("--work",type=Path,default=Path("work/recurrence"))
    p.add_argument("--out",type=Path,default=Path("results/recurrence"))
    p.add_argument("--batches",type=int,default=384)
    p.add_argument("--seed",type=int,default=97)
    p.add_argument("--reg",type=float,default=.5)
    p.add_argument("--scopes",nargs="+",default=["plan","chat"],choices=["plan","chat"])
    p.add_argument("--dims",nargs="+",type=int,default=[1,112,224],choices=[1,112,224])
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    a.out.mkdir(exist_ok=True,parents=True)
    m=Joint.load(a.initial,a.device)
    assert m.agenda and not hasattr(m.speech,"recurrence")
    t0=time.perf_counter()
    data,meta=collect(m,a)
    ready=time.perf_counter()
    print("read",meta,round(ready-t0,3),flush=True)
    report=dict(initial=a.initial.name,seed=a.seed,batches=a.batches,device=a.device,torch=torch.__version__,
                data=meta,feature_sec=ready-t0,calibrations={})
    for scope in a.scopes:
        for dim in a.dims:
            begin=time.perf_counter()
            weight,row=fit(data,scope,dim,a.reg)
            m.speech.recurrence=R.Recurrence(weight,scope).to(a.device)
            row["seconds"]=time.perf_counter()-begin
            row["params"]=counts(m)
            row["weight"]=weight.tolist()
            name=f"{scope}-{dim}"
            print(name,round(row["loss_change_sum"],2),row["slots"].get("reject"),flush=True)
            report["calibrations"][name]=row
            m.save(a.work/f"{name}.pt")
            (a.out/"fit.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
