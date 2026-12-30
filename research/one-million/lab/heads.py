"""Where was the first (or newest) value lost?

No data from these diagnostics go into a model. Query pairs differ only in
the question action. Compute actual per-row read weights and decompose the
probability of the value at the *gold prefix*. Include the null probability,
the direct and recent copy channels and the lexical remainder.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import language as L, episodes as E
from .evaluate import data
from .experiment import encode,load
from .memory import both_directions,shifted


def matched(examples,first):
    out=[]
    for e in examples:
        question=[(L.FIRST if first else L.ASK,*e.user[0][1:])]
        out.append(E.Episode(e.history,question,E.answer(e.history,question)))
    return out


def positions(e):
    _,s,r,_=e.user[0]
    a,b=[i for i,(act,t,p,v) in enumerate(e.history) if (act,t,p)==(L.SET,s,r)]
    c,=[i for i,(act,t,p,v) in enumerate(e.history) if (act,t,p)==(L.MAY,s,r)]
    assert a<b<c
    assert e.target[0][-1]==e.history[a if e.user[0][0]==L.FIRST else b][-1]
    return a,b,c


@torch.inference_mode()
def inspect(model,ds):
    assert model.cfg.kind in ("scan","twoway")
    assert not model.disabled and not model.training and not model.read.gain_by_length
    g=model.grammar
    h,u,y=encode(ds,g,next(model.parameters()).device)
    t=g.reply.index("V")
    j=g.user.index("V")
    x=shifted(y)
    z={}
    hooks=[m.register_forward_hook(lambda m,i,o,key=k:z.update({key:o}))
           for k,m in [("gate",model.read.scores),("q",model.q),("k",model.k),
                       ("mix",model.mix),("hidden",model.core)]]
    try:
        mem=model.prepare(h,u)
        prob=model.prob(mem,x)[:,t]
    finally:
        for hook in hooks:
            hook.remove()
    _,mass,uu,hh=mem
    logits=z["gate"][:,0].transpose(-2,-1)
    if model.cfg.kind=="twoway":
        logits=both_directions(logits)
    gates=logits.sigmoid()
    vals=torch.tensor([positions(e) for e in ds],device=h.device)
    ix=torch.arange(len(ds),device=h.device)
    q,k=z["q"][:,t:t+1],z["k"]
    rel=torch.arange(k.size(1),device=h.device)-t//4
    a=(q@k.transpose(1,2)/q.shape[-1]**.5+model.position[rel.sign()+1]).softmax(-1)
    mix=z["mix"][:,t].softmax(-1)
    lm=mix[:,0]
    w=mix[:,1:].reshape(len(ds),-1,4)
    direct=a.transpose(-1,-2)*w[:,0:1]
    recent=w[:,1:2]
    effective=(a@mass.flatten(2)).reshape(len(ds),model.cfg.heads,hh.size(1))
    old=effective.transpose(-2,-1)@w[:,2:]
    ids=torch.cat((uu,hh[:,-1:],hh),dim=1).flatten(1)
    ptr=torch.cat((direct,recent,old),dim=1).flatten(1)
    left=(1.-ptr.sum(-1,keepdim=True)).clamp_min(0.)
    lexical=F.linear(z["hidden"][:,t],model.core.emb.weight).softmax(-1)
    exact=(left*lexical).scatter_add(1,ids,ptr)
    torch.testing.assert_close(prob,exact,atol=2.e-6,rtol=2.e-6)
    out=dict(q_aligned=a[:,0,0],choose_lexical=lm,lexical_with_null=left[:,0],
             history_value_by_head=w[:,2:,j],correct_prob=prob[ix,y[:,t]],
             correct_top=prob.argmax(-1).eq(y[:,t]).float(),
             unused=1-mass[:,0].sum(-1),recent_value=w[:,1,j])
    for k,b in enumerate(("first","now","maybe")):
        col=vals[:,k]
        out["gate_"+b]=gates[ix,:,col]
        out["row_"+b]=mass[ix,0,:,col]
        out["contribution_"+b]=old[ix,col,j]
        out["final_prob_"+b]=prob[ix,hh[ix,col,j]]
    return out


def report(model,ds):
    blocks=[inspect(model,ds[j:j+64]) for j in range(0,len(ds),64)]
    return {k:torch.cat([z[k] for z in blocks]).double().mean(0).tolist() for k in blocks[0]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+",type=Path)
    p.add_argument("--seed",type=int,default=97135)
    p.add_argument("--n",type=int,default=256)
    p.add_argument("--out",type=Path,default=Path("results/heads"))
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    ds=data(a.seed,"now",a.n)
    for path in a.paths:
        m=load(path)
        snap=dict(model=path.name,seed=a.seed,history_source="now",n=len(ds),
                  oldest=report(m,matched(ds,True)),newest=report(m,matched(ds,False)))
        (a.out/(path.stem+".json")).write_text(json.dumps(snap,indent=2)+"\n")
        print(path.name,[round(snap[k]["correct_prob"],4) for k in ("oldest","newest")],flush=True)


if __name__=="__main__":
    main()
