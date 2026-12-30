"""History-language search with episode return and paired bit interventions.

Every action leaves the original ID reversible. Scoring all teacher
prefixes at once is exact for first failure and full-session success
under greedy decoding. It is NOT valid for accuracy after a failure.
"""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import episodes as E, language as L, marking as M, sessions as D
from .experiment import encode,batches
from .evaluate import data
from .memory import shifted,token_loss
from .net import counts
from .stress import exact_bits
from .trust import echo_pairs,random_sessions

METHODS=("uniform","greedy","reinforce","paired")


def sequences(ds):
    episodes=[]
    for turns,book in ds:
        h=[]
        one=[]
        for t in turns:
            one.append(E.Episode(h,t.u,t.y))
            h=h+t.u+t.y
        episodes.append(one)
    return list(map(list,zip(*episodes,strict=True)))


def environment(m,seed,n):
    stories=random_sessions(seed,n)
    seq=sequences(stories)
    # The model may utter two clauses on an offer. Later histories in
    # the same turn can therefore have different lengths.
    flat=sum(seq,[])+echo_pairs(seed,2*n)
    dev=next(m.parameters()).device
    tensors=[]
    for group in batches(flat,96):
        idx,d=zip(*group)
        tensors.append((torch.tensor(idx,device=dev),*encode(d,m.grammar,dev)))
    return stories,(len(seq),n,tensors)


@torch.inference_mode()
def passes(m,env):
    nt,n,groups=env
    flags=torch.zeros((nt+4)*n,dtype=torch.bool,device=next(m.parameters()).device)
    total=0.
    clauses=0
    for ix,h,u,y in groups:
        p=m.prob(m.prepare(h,u),shifted(y))
        flags[ix]=(p.argmax(2).eq(y)|y.eq(L.PAD)).all(1)
        total+=token_loss(p,y).sum()
        clauses+=(y.ne(L.PAD).sum()-len(y))//4
    ok=flags.cpu().numpy()
    return ok[:nt*n].reshape(nt,n),ok[nt*n:],float(total/clauses)


def returns(scores,echo,nll):
    success=float(scores.all(0).mean())
    prefix=float(scores.cumprod(0).mean())
    pair=float((echo[::2]&echo[1::2]).mean())
    reward=.50*success+.30*pair+.20*prefix-.04*nll
    return dict(reward=reward,success=success,prefix=prefix,echo=pair,nll=nll)


def stream(rng,n):
    while True:
        yield from rng.sample(range(n),n)


def policy_gradient(bits,values,p,indices=None):
    """A gradient w.r.t. Bernoulli logits. Paired estimates sum over bits.

    A shuffled pass through all coordinates is a stratified design. Later
    draws within that pass are not iid conditional on previous updates.
    """
    if indices is None:
        return ((values-values.mean())[:,None]*(bits-p)).sum(0)/(len(bits)-1)
    assert len(bits)==2*len(indices)
    differences=values[1::2]-values[::2]
    partial=torch.zeros_like(p)
    partial.index_add_(0,indices,differences)
    return (len(p)/len(indices))*p*(1.-p)*partial


def explore(m,env,anchor,stats,rep,a,method):
    # Common first proposals and per-generation uniform variates. No
    # information crosses between competing optimizers.
    draws=torch.Generator().manual_seed(785000+rep)
    order=stream(random.Random(786000+rep),M.N)
    x=M.features(stats)
    theta=torch.nn.Parameter(torch.zeros(x.shape[1],dtype=x.dtype))
    opt=torch.optim.Adam([theta],lr=a.lr)
    trials=[]
    best=None
    def evaluate(mask):
        nonlocal best
        bitlist=mask.long().tolist()
        M.compile_mask(m,anchor,bitlist)
        result=dict(mask=bitlist,**returns(*passes(m,env)))
        if best is None or result["reward"]>best["reward"]:
            best=result
        return result
    for gen in range(a.rounds):
        logits=x@theta
        p=logits.sigmoid().detach()
        noise=torch.rand(a.group,M.N,generator=draws,dtype=x.dtype)
        idx=None
        if method=="greedy":
            egs=[]
            for j in range(len(noise)):
                if best is None:
                    z=(noise[j]<.5).double()
                else:
                    z=torch.tensor(best["mask"],dtype=x.dtype)
                    i=next(order)
                    z[i]=1.-z[i]
                egs.append(evaluate(z))
            bits=None
        else:
            if method=="paired":
                idx=torch.tensor(list(itertools.islice(order,a.group//2)))
                bits=(noise[:len(idx)]<p).double().repeat_interleave(2,0)
                bits[torch.arange(0,a.group,2),idx]=0.
                bits[torch.arange(1,a.group,2),idx]=1.
            else:
                bits=(noise<p).double()
            egs=[evaluate(z) for z in bits]
        trials.append(dict(generation=gen+1,probs=p.tolist() if method!="greedy" else None,
                           changed=None if idx is None else idx.tolist(),candidates=egs))
        if method in ("reinforce","paired"):
            v=torch.tensor([e["reward"] for e in egs],dtype=x.dtype)
            grad=policy_gradient(bits,v,p,idx)
            # Both algorithms use the exact same entropy regularization.
            entropy=(F.softplus(logits)-logits*logits.sigmoid()).sum()
            loss=-(grad.detach()@logits)-a.entropy*entropy
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return dict(trials=trials,best=best,quoted=M.named(best["mask"]))


def search(a):
    m,stats,anchor=M.base(a,15)
    for j in range(a.reps):
        st=time.perf_counter()
        path=a.out/f"search-{j}.json"
        if a.resume and path.exists():
            old=json.loads(path.read_text())
            assert (old['n'],old['group'],old['rounds'],old['lr'],old['entropy'])==(a.n,a.group,a.rounds,a.lr,a.entropy)
            if all(k in old['results'] for k in METHODS):
                continue
        stories,env=environment(m,784000+j,a.n)
        run=dict(rep=j,seed=784000+j,model=M.path(a,15).name,anchor=L.LEX[anchor],
                 n=a.n,group=a.group,rounds=a.rounds,lr=a.lr,entropy=a.entropy,
                 acts=[L.LEX[k] for k in M.ACTS],controls={},results={})
        for tag,mask in M.controls(stats).items():
            M.compile_mask(m,anchor,mask)
            score,echo,ce=passes(m,env)
            run["controls"][tag]=returns(score,echo,ce)
            if j==0:
                _,live=D.structured(m,stories)
                # Compare the actual first failure separately for each story.
                np.testing.assert_array_equal(score.cumprod(0),live.cumprod(0))
        run["params"]=counts(m)
        for method in METHODS:
            r=explore(m,env,anchor,stats,j,a,method)
            assert len(r["trials"])*a.group==a.rounds*a.group
            print(j,method,round(r["best"]["reward"],4),int(time.perf_counter()-st),flush=True)
            run["results"][method]=r
            run["elapsed"]=time.perf_counter()-st
            path.write_text(json.dumps(run,separators=(",",":"))+"\n")


def selected(a):
    masks={}
    for rep in range(a.reps):
        result=json.loads((a.out/f"search-{rep}.json").read_text())
        for k in METHODS:
            masks[f"{k}-{rep}"]=result["results"][k]["best"]["mask"]
    return masks


@torch.inference_mode()
def confirm(a):
    masks=selected(a)
    stories=random_sessions(a.seed,a.test_n)
    fixed=D.scripts(a.seed,a.test_n,"train")
    echo=echo_pairs(a.seed,a.test_n*2)
    long=data(a.seed,"list16",a.test_n)
    for seed in a.seeds:
        m,stats,anchor=M.base(a,seed)
        report=dict(model=M.path(a,seed).name,seed=a.seed,n=a.test_n,tests={},means={})
        bits={}
        cache={}
        for name,mask in {**M.controls(stats),**masks}.items():
            if tuple(mask) not in cache:
                M.compile_mask(m,anchor,mask)
                scores={}
                for key,items in (("random",stories),("fixed",fixed)):
                    live=D.structured(m,items)[1]
                    scores[key]=live.all(0)
                ok=exact_bits(m,echo,32)
                scores["echo"]=ok[::2]&ok[1::2]
                scores["list16"]=exact_bits(m,long,32)
                cache[tuple(mask)]=scores
            rates={}
            for key,v in cache[tuple(mask)].items():
                bits[name+"_"+key]=v.astype(np.uint8)
                rates[key]=float(v.mean())
            rates["main"]=(rates["random"]+rates["echo"])/2
            report["tests"][name]=dict(mask=mask,quoted=M.named(mask),rates=rates)
            print(seed,name,*[round(rates[k],4) for k in ("main","random","echo","fixed","list16")],flush=True)
        for key in METHODS:
            cols=[report["tests"][f"{key}-{j}"]["rates"] for j in range(a.reps)]
            report["means"][key]={k:sum(r[k] for r in cols)/a.reps for k in cols[0]}
        (a.out/f"test-{seed}.json").write_text(json.dumps(report,indent=2)+"\n")
        np.savez_compressed(a.out/f"test-{seed}.npz",**bits)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path,default=Path("work/replicate"))
    p.add_argument("--out",type=Path,default=Path("results/conditional"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--reps",type=int,default=8)
    p.add_argument("--rounds",type=int,default=12)
    p.add_argument("--group",type=int,default=8)
    p.add_argument("--n",type=int,default=24)
    p.add_argument("--lr",type=float,default=.34)
    p.add_argument("--entropy",type=float,default=.0003)
    p.add_argument("--seed",type=int,default=861479)
    p.add_argument("--seeds",type=int,nargs="+",default=[15,16,17])
    p.add_argument("--test-n",type=int,default=128)
    p.add_argument("--confirm",action="store_true")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    assert a.group%2==0 and a.group>1
    a.out.mkdir(exist_ok=True,parents=True)
    (confirm if a.confirm else search)(a)


if __name__=="__main__":
    main()
