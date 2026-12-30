"""Search a reversible citation convention for the *history* of a frozen LM.

A marked symbol has two readings: original ID for equality and copying, a
low-activation embedding for features. The binary mapping is baked into a
dense history residual table. This file never runs in interactive decoding.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import episodes as E
from . import language as L
from . import replay,repair
from . import sessions as D
from .experiment import load,encode
from .evaluate import data
from .memory import shifted,token_loss
from .net import counts
from .stress import exact_bits
from .trust import echo_pairs,random_sessions

ACTS=(L.SET,L.MAY,L.CLEAR,L.ASK,L.CHECK,L.FIRST,L.OFFER,
      L.HEARD,L.MAYACK,L.DROP,L.CHANGE,L.ALREADY,L.VALUE,L.YES,L.FIX,L.WAS,
      L.UNKNOWN,L.BLANKED,L.ACCEPT,L.REMIND,L.ASKBACK,L.HOW)
N=len(ACTS)
assert len(set(ACTS))==N==22


def named(mask):
    return [L.LEX[a] for a,b in zip(ACTS,mask,strict=True) if b]


def mark(row,mask):
    a,*_=row
    return (int(a in ACTS and mask[ACTS.index(a)]),*row)


def unmark(row,mask):
    if len(row)!=5 or tuple(row)!=mark(row[1:],mask):
        raise ValueError("noncanonical marker")
    return tuple(row[1:])


@torch.no_grad()
def compile_mask(model,anchor,mask):
    """Fold a convention into the feature projection, no changes to IDs."""
    if len(mask)!=N:
        raise ValueError("wrong map length")
    w=model.read.fields.weight
    selected=[a for a,b in zip(ACTS,mask,strict=True) if b]
    if not hasattr(model.read,"history_delta"):
        model.read.register_buffer("history_delta",torch.zeros_like(w))
    delta=model.read.history_delta
    delta.zero_()
    if selected:
        delta[selected]=w[anchor]-w[selected]
    assert counts(model)["total"]<=1_000_000
    return model


def perturb(r,ep,queries=False):
    hist=[]
    for u,y in zip(ep.history[::2],ep.history[1::2]):
        a,s,f,v=u
        if queries:
            if a in (L.MAY,L.OFFER):
                a=r.choice([L.ASK,L.CHECK,L.FIRST,L.MAY,L.OFFER,L.ASK])
                u=(a,s,f,L.NONE if a in L.NOVALUE else v)
            y=r.choice(E.answer(hist,[u]))
        elif a==L.SET:
            y=(L.HEARD,s,f,E.other_val(r,f,"train",v) if r.random()<.78 else v)
        hist.extend([u,y])
    # Only the label generator sees the true commitments.
    return E.Episode(hist,ep.user,E.answer(hist,ep.user))


def feedback(seed,n):
    """A fixed environment per repetition. No evaluation episodes."""
    r=random.Random(seed)
    suites=[]
    for style in ("ordinary","diverse","echo","questions"):
        batch=[]
        for _ in range(n):
            if style=="echo":
                while True:
                    ep=E.sample(r,12,1,intent=L.ASK,social=False)
                    sub=E.resolve(ep.history,ep.user[0][1])
                    state=E.state(ep.history,sub,ep.user[0][2])
                    if state and state[-1]!=L.BLANK:
                        break
                ep=perturb(r,ep)
            else:
                ep=E.sample(r,12,2 if style=="ordinary" else 1,social=False)
                if style=="diverse":
                    ep=replay.diversify(ep,r)
                elif style=="questions":
                    ep=perturb(r,ep,True)
            assert all(row[0] in ACTS for row in ep.history)
            batch.append(ep)
        suites.append(batch)
    return suites


@torch.inference_mode()
def reward(model,environment,anchor,mask):
    compile_mask(model,anchor,mask)
    out=[]
    for h,u,y in environment:
        p=model.prob(model.prepare(h,u),shifted(y))
        exact=(p.argmax(-1).eq(y)|y.eq(L.PAD)).all(-1).float().mean()
        clauses=(y.ne(L.PAD).sum()-len(y))/4
        ce=token_loss(p,y).sum()/clauses
        out.append(torch.stack((exact,ce)))
    z=torch.stack(out)
    return dict(reward=float((1.5*z[:,0]-z[:,1]).mean()),em=float(z[:,0].mean()),
                by_set=z.tolist(),mask=list(map(int,mask)))


def features(stats):
    return torch.cat((torch.tensor([[a in L.REPLY_ACTS,a in L.USER_ACTS,a in stats,a not in stats]
                                    for a in ACTS],dtype=torch.float64),
                      torch.eye(N,dtype=torch.float64)),1)


def controls(stats):
    return dict(unchanged=[0]*N,unseen=[int(k not in stats) for k in ACTS],
                speaker=[int(k not in stats or k in L.REPLY_ACTS) for k in ACTS])


def path(a,k):
    return a.models/f"scan-small-ASRV-ASRV-r1-s{k}.pt"


def base(a,seed):
    m=load(path(a,seed),a.device)
    stats=repair.calibration(m,seed)
    anchor=min(stats,key=lambda v:stats[v][1])
    m.read.gain_by_length=True
    return m,stats,anchor


def explore(a):
    m,stats,anchor=base(a,15)
    x=features(stats)
    for rep in range(a.reps):
        t0=time.perf_counter()
        env=[encode(g,m.grammar,a.device) for g in feedback(772000+rep,a.n)]
        rng=torch.Generator().manual_seed(773000+rep)
        theta=torch.nn.Parameter(torch.zeros(x.size(1),dtype=torch.float64))
        opt=torch.optim.Adam([theta],lr=.27)
        trace=[]
        for loop in range(a.rounds):
            logits=x@theta
            p=logits.sigmoid()
            h=F.softplus(logits)-p*logits
            row=dict(step=loop+1,entropy=float(h.detach().sum()),probs=p.detach().tolist())
            for tag,chance in [("reinforce",p.detach()),("random",torch.full_like(p,.5))]:
                bits=(torch.rand(a.group,N,dtype=torch.float64,generator=rng)<chance).double()
                trials=[reward(m,env,anchor,z) for z in bits.tolist()]
                row[tag]=trials
                if tag=="reinforce":
                    values=torch.tensor([t["reward"] for t in trials],dtype=theta.dtype)
                    advantage=(values-values.mean())/values.std(unbiased=False).clamp_min(.02)
                    logprob=(bits*logits-F.softplus(logits)).sum(1)
                    loss=-(logprob*advantage).mean()-.03*h.sum()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            trace.append(row)
        result=dict(rep=rep,model=path(a,15).name,batch_per_set=a.n,rounds=a.rounds,group=a.group,
                    controls={k:reward(m,env,anchor,b) for k,b in controls(stats).items()},
                    acts=[L.LEX[k] for k in ACTS],anchor=L.LEX[anchor],params=counts(m),trace=trace)
        result["best"]={k:max([z for row in trace for z in row[k]],key=lambda z:z["reward"])
                        for k in ("reinforce","random")}
        result["elapsed"]=time.perf_counter()-t0
        print("search",rep,{k:round(z["reward"],3) for k,z in result["best"].items()},
              round(result["elapsed"]),flush=True)
        (a.out/f"policy-{rep}.json").write_text(json.dumps(result,indent=1)+"\n")


def selected(a):
    best={}
    for rep in range(a.reps):
        d=json.loads((a.out/f"policy-{rep}.json").read_text())
        assert d["model"]==path(a,15).name
        for k,z in d["best"].items():
            best[k+str(rep)]=z["mask"]
    return best


@torch.inference_mode()
def confirm(a):
    winners=selected(a)
    stories=random_sessions(a.seed,a.test_n)
    train=D.scripts(a.seed,a.test_n,"train")
    echo=echo_pairs(a.seed,2*a.test_n)
    standard={k:data(a.seed,k,a.test_n) for k in ("common","first","now","ellipsis","list16")}
    for seed in a.seeds:
        net,stats,anchor=base(a,seed)
        flags={}
        result=dict(seed=a.seed,n=a.test_n,model=path(a,seed).name,anchor=L.LEX[anchor],tests={})
        for trial,bits in {**controls(stats),**winners}.items():
            compile_mask(net,anchor,bits)
            entry=dict(mask=bits,quoted=named(bits),params=counts(net),rates={})
            for kind,ds in (("random",stories),("fixed",train)):
                stats_,z=D.structured(net,ds)
                flags[trial+"_"+kind]=z
                entry["rates"][kind]=stats_["session"]
                entry["rates"][kind+"_turn"]=stats_["rate"]
            for kind,ds in {"echo":echo,**standard}.items():
                z=exact_bits(net,ds,32)
                flags[trial+"_"+kind]=z
                if kind in ("echo","first","now"):
                    z=z[::2]&z[1::2]
                entry["rates"][kind]=float(z.mean())
            result["tests"][trial]=entry
            print("check",seed,trial,{k:round(v,3) for k,v in entry["rates"].items()},flush=True)
            (a.out/f"check-{seed}.json").write_text(json.dumps(result,indent=2)+"\n")
        np.savez_compressed(a.out/f"check-{seed}.npz",**flags)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path,default=Path("work/replicate"))
    p.add_argument("--out",type=Path,default=Path("results/marking"))
    p.add_argument("--n",type=int,default=40)
    p.add_argument("--reps",type=int,default=6)
    p.add_argument("--rounds",type=int,default=12)
    p.add_argument("--group",type=int,default=8)
    p.add_argument("--confirm",action="store_true")
    p.add_argument("--seed",type=int,default=861330)
    p.add_argument("--seeds",nargs="+",type=int,default=[15,16,17])
    p.add_argument("--test-n",type=int,default=128)
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.confirm:
        confirm(args)
    else:
        explore(args)


if __name__=="__main__":
    main()
