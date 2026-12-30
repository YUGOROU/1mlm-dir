"""Discover one token that can be interpreted as a same-column reference."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from . import episodes as E, language as L, neutral, repair, sessions, trust
from .evaluate import data,seed_for
from .experiment import load,encode,batches
from .memory import resolve_column
from .net import counts
from .stress import exact_bits


@torch.inference_mode()
def estimate(m,seed,steps=256,batch=24):
    assert not hasattr(m,"reference")
    rng=random.Random(215000+seed)
    ds=[]
    for _ in range(steps):
        grp=E.train_batch(rng,batch)
        ds.extend(e for e in grp if e.history and len(e.user)==1)
    gain=torch.zeros(L.VOCAB,dtype=torch.float64)
    occ=torch.zeros(L.VOCAB,dtype=torch.int64)
    for group in batches(ds,48):
        h,u,y=encode([z for i,z in group],m.grammar,"cpu")
        p=m.nll(h,u,y).sum(-1)
        for i in range(4):
            symbol=u[:,0,i]
            # A repeated token is replaced simultaneously at all occurrences.
            # Charge its likelihood delta once for that entire query.
            keep=(u[:,0,:i]!=symbol[:,None]).all(1)
            alt=resolve_column(h,u,symbol[:,None,None])
            q=m.nll(h,alt,y).sum(-1)
            gain.index_add_(0,symbol[keep],(p-q)[keep].double())
            occ.index_add_(0,symbol[keep],torch.ones_like(symbol[keep]))
    j=int(gain.argmax())
    threshold=math.log(L.VOCAB)
    choice=j if float(gain[j])>threshold else None
    return dict(choice=choice,word=None if choice is None else L.LEX[choice],n=len(ds),
                batches=steps,batch=batch,penalty=threshold,
                log_likelihood_gain=gain.tolist(),contexts=occ.tolist())


def install(m,symbol):
    if hasattr(m,"reference"):
        raise ValueError("already present")
    if symbol is not None:
        m.register_buffer("reference",torch.tensor(symbol,dtype=torch.long,device=next(m.parameters()).device))
    return m


def implicit(seed,n):
    # A different attribute in the latest topical row prevents copying its
    # value as the answer. Then add two rows with no topical content.
    rng=random.Random(seed_for(seed,"same-column"))
    out=dict(explicit=[],implicit=[],empty_tail=[])
    for _ in range(n):
        a,b=E.counter_pair(rng,kind="now")
        _,s,r,_=a.user[0]
        p=rng.choice([j for j in L.R_RANGE if j!=r])
        val=E.value(rng,p,"train")
        for ex in (a,b):
            h=ex.history+[(L.MAY,s,p,val),(L.HOW,s,L.NONE,L.NONE)]
            for k in out:
                tail=[(L.GREET,L.NONE,L.NONE,L.NONE),(L.HELLO,L.NONE,L.NONE,L.NONE)] if k=="empty_tail" else []
                u=[(L.ASK,s if k=="explicit" else L.IT,r,L.NONE)]
                y=E.answer(h+tail,u)
                assert ex.target==y
                out[k].append(E.Episode(h+tail,u,y))
    return out


def evaluate(m,stories,controls):
    info=dict(params=counts(m),stories={},controls={})
    arrays={}
    for key,ds in stories.items():
        result,bits=sessions.structured(m,ds)
        info["stories"][key]=result
        arrays[key]=bits
    for key,ds in controls.items():
        z=exact_bits(m,ds,32)
        if key in ("first","echo","explicit","implicit","empty_tail"):
            z=z[::2]&z[1::2]
        arrays[key]=z
        info["controls"][key]=dict(n=len(z),success=int(z.sum()))
    return info,arrays


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",type=Path,default=Path("work/replicate"))
    p.add_argument("--out",type=Path,default=Path("results/deixis"))
    p.add_argument("--seed",type=int,default=861377)
    p.add_argument("--seeds",type=int,nargs="+",default=[15,16,17])
    p.add_argument("--n",type=int,default=256)
    p.add_argument("--steps",type=int,default=256)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    controls={k:data(a.seed,k,a.n) for k in ("common","cross","ellipsis","list8","list16","first")}
    controls["echo"]=trust.echo_pairs(a.seed,a.n)
    controls.update(implicit(a.seed,a.n))
    stories=dict(random=trust.random_sessions(a.seed,a.n),fixed=sessions.scripts(a.seed,a.n,"train"))
    for seed in a.seeds:
        path=a.base/f"scan-small-ASRV-ASRV-r1-s{seed}.pt"
        m=load(path)
        stats=repair.calibration(m,seed)
        repair.change(m,stats,"speaker_quiet")
        neutral.install(m)
        m.read.gain_by_length=True
        meta=estimate(m,seed,a.steps)
        print(path.stem,meta["n"],meta["word"],max(meta["log_likelihood_gain"]),flush=True)
        result=dict(path=path.name,seed=a.seed,n=a.n,selection=meta,checks={})
        bits={}
        cache={}
        for key,token in (("none",None),("learned",meta["choice"]),("specified",L.IT)):
            if token not in cache:
                install(m,token)
                cache[token]=evaluate(m,stories,controls)
                if hasattr(m,"reference"):
                    delattr(m,"reference")
            v,z=cache[token]
            result["checks"][key]=v
            bits.update({key+"_"+label:flags for label,flags in z.items()})
            print(key,[r["all"] for r in v["stories"].values()],
                  {k:q["success"] for k,q in v["controls"].items()},flush=True)
            (a.out/f"s{seed}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
        np.savez_compressed(a.out/f"s{seed}.npz",**bits)


if __name__=="__main__":
    main()
