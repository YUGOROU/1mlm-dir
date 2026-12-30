"""Fit a direction switch on frozen pointer paths by a convex readout.

The alternative changes the pointer distribution without changing hidden
states. For every supervised position, p(target) is affine in the switches,
even in a cross-attended, multi-clause reply. Check the factors against the
native end-to-end forward pass. All tuning uses original *training* batches.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from . import language as L, episodes as E
from .memory import write_weights,shifted
from .experiment import encode,load,teacher
from .evaluate import data,evaluate,PAIRED
from .stress import exact_bits
from .net import counts


@torch.inference_mode()
def features(m,batch,check=True):
    assert m.cfg.kind=="scan" and not m.training and not m.disabled
    assert not hasattr(m.read,"reverse") and not m.read.gain_by_length
    h,u,y=encode(batch,m.grammar,"cpu")
    z={}
    hooks=[sub.register_forward_hook(lambda m,i,o,k=k:z.update({k:o}))
           for k,sub in (("q",m.q),("k",m.k),("mix",m.mix),("scores",m.read.scores))]
    try:
        mem=m.prepare(h,u)
        p=m.prob(mem,shifted(y)).gather(-1,y[...,None]).squeeze(-1)
    finally:
        for hook in hooks:
            hook.remove()
    _,mass,uu,hh=mem
    opp,_=write_weights(z["scores"].transpose(-1,-2),~m.read.first)
    a=z["q"]@z["k"].transpose(1,2)/z["q"].shape[-1]**.5
    rel=torch.arange(uu.size(1))[None]-torch.arange(y.size(1))[:,None]//4
    align=(a+m.position[rel.sign()+1]).softmax(-1)
    mix=z["mix"].softmax(-1)[:,:,1:].reshape(len(h),y.size(1),-1,4)[:,:,2:]
    correct=(hh[:,None]==y[:,:,None,None]).float()
    weighted=mix@correct.transpose(-2,-1)
    diff=align*torch.einsum("bthn,bchn->btc",weighted,opp-mass)
    keys=uu[:,:,m.grammar.user.index("A")]-len(L.SPECIALS)
    active=(keys>=0)&(keys<len(L.ACTS))
    idx=keys.clamp(0,len(L.ACTS)-1)
    d=torch.zeros(*p.shape,len(L.ACTS))
    d.scatter_add_(2,idx[:,None].expand_as(diff),diff*active[:,None])
    if check:
        # Validate with independent continuous values and the actual model.
        beta=torch.linspace(.01,.99,len(L.ACTS))
        m.read.register_buffer("reverse",beta)
        try:
            actual=m.prob(m.prepare(h,u),shifted(y)).gather(-1,y[...,None]).squeeze(-1)
        finally:
            delattr(m.read,"reverse")
        torch.testing.assert_close(actual,p+d@beta,rtol=2.e-5,atol=3.e-6)
    ok=y.ne(L.PAD)
    return p[ok].double().numpy(),d[ok].double().numpy()


def optimize(p,d,penalty=.5,passes=12):
    """Coordinate-wise minimization on [0,1]^d. Preserve the endpoint on ties."""
    x=np.zeros(d.shape[1])
    y=p.copy()
    for step in range(passes):
        old=x.copy()
        for j,vec in enumerate(d.T):
            ok=vec!=0.
            if not ok.any():
                continue
            v=vec[ok]
            base=y[ok]-x[j]*v
            def grad(a):
                return penalty-np.sum(v/np.maximum(base+a*v,1.e-25))
            if grad(0.)>=0:
                x[j]=0.
            elif grad(1.)<=0:
                x[j]=1.
            else:
                lo,hi=0.,1.
                for _ in range(32):
                    mid=(lo+hi)/2
                    if grad(mid)<0:
                        lo=mid
                    else:
                        hi=mid
                x[j]=(lo+hi)/2
            y[ok]=base+v*x[j]
        if np.abs(old-x).max()<1.e-7:
            break
    nll=lambda terms:float(-np.log(terms.clip(min=1.e-25)).sum())
    assert nll(y)+penalty*x.sum()<=nll(p)+1.e-6
    return x,dict(nll_before=nll(p),nll_after=nll(y),penalty=float(penalty*x.sum()),passes=step+1)


def run(path,examples,a):
    m=load(path)
    if path.stem.startswith("s") and path.stem.split("-",1)[0][1:].isdigit():
        label,code=path.stem.split("-",1)
        assert code==m.cfg.grammar
        seed=int(label[1:])
    else:
        seed=int(path.stem.split("-s")[-1])
    rng=random.Random(215000+seed)
    start=time.perf_counter()
    blocks=[features(m,E.train_batch(rng,a.batch),i<6) for i in range(a.batches)]
    p,d=[np.concatenate(v) for v in zip(*blocks)]
    report=dict(model=path.name,seed=a.seed,n=a.n,batches=a.batches,batch=a.batch,
                fit_positions=len(p),fit_source=215000+seed,penalty=a.penalty,metrics={})
    all_bits={}
    for key in ("base","shared","per_act"):
        meta={}
        if key!="base":
            beta,meta=optimize(p,d if key=="per_act" else d.sum(1,keepdims=True),a.penalty)
            if key=="shared":
                beta=np.repeat(beta,len(L.ACTS))
            meta["reverse"]={k:float(v) for k,v in zip(L.ACTS,beta) if v>0}
            m.read.register_buffer("reverse",torch.tensor(beta,dtype=torch.float))
        row=dict(params=counts(m),calibration=meta,tasks={})
        assert row["params"]["total"]<=1_000_000
        for name,ds in examples.items():
            if name in PAIRED:
                obs,bits,_=evaluate(m,ds,name,verify=True)
            else:
                obs=teacher(m,ds)
                bits=exact_bits(m,ds,32)
            bits=np.array(bits,dtype=np.bool_)
            assert float(bits.mean())==obs["em"]
            if name in PAIRED:
                bits=bits.reshape(-1,2).all(-1)
                assert obs["both"]==float(bits.mean())
            all_bits[key+"-"+name]=bits
            row["tasks"][name]=dict(n=len(bits),score=float(bits.mean()),nll=obs["nats_per_clause"])
        if hasattr(m.read,"reverse"):
            delattr(m.read,"reverse")
        report["metrics"][key]=row
        print(path.stem,key,meta.get("reverse",{}).get("FIRST",0),
              {k:round(v["score"],3) for k,v in row["tasks"].items()},flush=True)
    report["elapsed"]=time.perf_counter()-start
    (a.out/(path.stem+".json")).write_text(json.dumps(report,indent=2)+"\n")
    np.savez_compressed(a.out/(path.stem+".npz"),**all_bits)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+",type=Path)
    p.add_argument("--out",type=Path,default=Path("results/reverse"))
    p.add_argument("--seed",type=int,default=97136)
    p.add_argument("--penalty",type=float,default=.5)
    p.add_argument("--n",type=int,default=256)
    p.add_argument("--batches",type=int,default=64)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--tests",nargs="+",default=["first","now","inert","common","multi","cross",
        "ellipsis","offer","list8","list16","long_context","novel","quote"])
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    examples={k:data(a.seed,k,a.n) for k in a.tests}
    for path in a.paths:
        run(path,examples,a)


if __name__=="__main__":
    main()
