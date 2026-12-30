"""Training-support extrapolation for unseen *history* symbols.

The edit uses the first 64 ordinary training minibatches. It does not look
up the effect of an act. The frozen table is charged in full. The second
part of the file measures the intervention. No dataset is used in runtime.
"""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from . import language as L
from . import episodes as E
from . import sessions as D
from .experiment import load,encode
from .memory import shifted
from .net import counts
from .stress import variant


@torch.inference_mode()
def calibration(model,training_seed,batches=64):
    rng=random.Random(215000+training_seed)
    model.eval()
    observed=Counter()
    energy=Counter()
    captured=[]
    hook=model.read.scores.register_forward_hook(lambda m,i,o:captured.append(o))
    pos=model.grammar.user.index("A")
    for _ in range(batches):
        batch=E.train_batch(rng,24)
        if not batch[0].history:
            continue
        h,u,_=encode(batch,model.grammar,next(model.parameters()).device)
        model.prepare(h,u)
        z=captured.pop()
        # Average over heads and all nonterminal user clauses.
        activation=z[:,:-1].sigmoid().mean((1,3)).flatten().cpu().tolist()
        for a,v in zip(h[:,:,pos].flatten().tolist(),activation):
            observed[a]+=1
            energy[a]+=v
    hook.remove()
    return {k:(n,energy[k]/n) for k,n in sorted(observed.items())}


@torch.no_grad()
def change(model,stats,how):
    if how=="none":
        return model
    if hasattr(model.read,"history_delta"):
        raise ValueError("a history projection is already installed")
    w=model.read.fields.weight.detach()
    delta=torch.zeros_like(w)
    for a in sorted(L.USER_ACTS|L.REPLY_ACTS):
        if a in stats and not (how=='speaker_quiet' and a in L.REPLY_ACTS):
            continue
        if how=="zero":
            w_new=torch.zeros_like(w[a])
        elif how=="mean":
            w_new=w[list(stats)].mean(0)
        elif how=="speaker":
            w_new=w[[k for k in stats if (a in L.USER_ACTS)==(k in L.USER_ACTS)]].mean(0)
        elif how in ("quiet","loud","speaker_quiet"):
            which=max if how=="loud" else min
            w_new=w[which(stats,key=lambda k:stats[k][1])]
        else:
            raise ValueError(how)
        delta[a]=w_new-w[a]
    model.read.register_buffer("history_delta",delta)
    assert counts(model)["total"]<=1_000_000
    return model


@torch.inference_mode()
def source_mass(model,ds):
    """Decompose the predicted distribution into contributions by row.

    This *diagnostic* holds all preceding replies and the output prefix at
    their reference values. No intervention sees these data.
    """
    g=model.grammar
    egs=[E.Episode([z for t in sequence[:-1] for z in t.u+t.y],sequence[-1].u,sequence[-1].y)
         for sequence,book in ds]
    h,u,y=encode(egs,g,next(model.parameters()).device)
    j=4+g.reply.index("V")
    mem=model.prepare(h,u)
    r,mass,uu,hh=mem
    outs={}
    hooks=[m.register_forward_hook(lambda m,i,o,key=k:outs.update({key:o}))
           for k,m in [("mix",model.mix),("q",model.q),("k",model.k)]]
    p=model.prob(mem,shifted(y))
    for hook in hooks:
        hook.remove()
    q,k=outs["q"][:,j:j+1],outs["k"]
    z=q@k.transpose(1,2)/q.size(-1)**.5
    pos=torch.arange(r.size(1),device=z.device)-j//4
    align=(z+model.position[pos.sign()+1]).softmax(-1)
    mix=outs["mix"][:,j].softmax(-1)[:,1:].reshape(len(y),-1,4)
    w=(align@mass.flatten(2)).reshape(len(y),model.cfg.heads,-1)
    imp=w.transpose(1,2)@mix[:,2:,:]
    # Assert equality with the implemented mixture by reconstructing
    # per-token pointer mass and checking its upper bound.
    all_prob=torch.zeros_like(p[:,j])
    all_prob.scatter_add_(1,hh.flatten(1),imp.flatten(1))
    assert torch.all(all_prob<=p[:,j]+1.e-5)
    col=g.user.index("V")
    amounts=imp[:,:,col].cpu()
    act=Counter()
    positions=amounts.mean(0).tolist()
    labels=[]
    for i,wgt in enumerate(positions):
        key=L.LEX[egs[0].history[i][0]]
        act[key]+=wgt
        labels.append(key)
    top=p[:,j].argmax(-1)
    qtrue=p[:,j].gather(1,y[:,j,None])
    latest=[max(i for i,(a,s,r,v) in enumerate(e.history)
                if a==L.SET and (s,r)==e.user[1][1:3]) for e in egs]
    return dict(n=len(egs),mean_correct=float(qtrue.mean()),acc=float(top.eq(y[:,j]).float().mean()),
                ptr_mass=float(imp.sum().item()/len(egs)),by_act=dict(act),
                by_row=[[i,k,positions[i]] for i,k in enumerate(labels)],
                correct_write=float(amounts[torch.arange(len(egs)),latest].mean()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("--seed",type=int,default=861044)
    p.add_argument("--n",type=int,default=48)
    p.add_argument("--corrections",nargs="+",default=["none","zero","mean","speaker","quiet","loud"])
    p.add_argument("--out",type=Path,default=Path("results/repair-dev"))
    p.add_argument("--methods",nargs="+",default=["base"])
    p.add_argument("--tests",nargs="+",default=["train"])
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for path in a.paths:
        seed=int(path.stem.split("-s")[-1])
        model=load(path)
        info=calibration(model,seed)
        report=dict(path=path.name,seed=a.seed,n=a.n,calibration={L.LEX[k]:v for k,v in info.items()},results={})
        matrices={}
        print(path.name,report["calibration"],flush=True)
        data={key:D.scripts(a.seed,a.n,key) for key in set(a.tests)|{"train"}}
        for tag in a.corrections:
            for method in a.methods:
                m=change(variant(model,method),info,tag)
                trace=source_mass(m,data["train"])
                name=tag+"-"+method
                entry=dict(params=counts(m),attribution=trace,tests={})
                for label in a.tests:
                    scores,bits=D.structured(m,data[label])
                    entry["tests"][label]=scores
                    matrices[name+"-"+label]=bits
                    print(name,label,round(scores["rate"],4),round(scores["session"],4),
                          round(trace["correct_write"],4),flush=True)
                report["results"][name]=entry
                (a.out/(path.stem+".json")).write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
        np.savez_compressed(a.out/(path.stem+".npz"),**matrices)


if __name__=="__main__":
    main()
