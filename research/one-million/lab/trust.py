"""Do generated echoes override human declarations? Free-run and intervention tests."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import episodes as E
from . import language as L
from . import sessions as D
from . import repair
from .experiment import load
from .evaluate import data,evaluate,seed_for
from .stress import exact_bits
from .net import counts


def random_sessions(seed,n,turns=16):
    rng=random.Random(seed_for(seed,"random-conversation"))
    cases=[]
    for _ in range(n):
        s,r=rng.choice(E.keys("train"))
        pool=[(s,r),rng.choice(E.similar("train",s,r)[0]),rng.choice(E.similar("train",s,r)[1])]
        pool+=rng.sample([k for k in E.keys("train") if k not in pool],2)
        history=[]
        raw=[]
        for j in range(turns):
            if j==turns-1:
                now=[(L.ASK,x,y,L.NONE) for x,y in rng.sample(pool,2)]
            else:
                x,y=pool[j] if j<3 else rng.choice(pool)
                a=L.SET if j<3 else rng.choice([L.SET]*3+[L.MAY,L.OFFER,L.FIRST,L.CLEAR,L.ASK,L.ASK,L.CHECK,L.CHECK])
                pronoun=False
                if a in (L.ASK,L.CHECK,L.FIRST,L.OFFER) and rng.random()<.13:
                    x,y=history[-1][1:3]
                    pronoun=True
                v=L.NONE if a in L.NOVALUE else E.value(rng,y,"train")
                if a==L.CHECK and rng.random()<.5:
                    past=E.state(history,x,y)
                    if past and past[-1]!=L.BLANK:
                        v=past[-1]
                now=[(a,L.IT if pronoun else x,y,v)]
            reply=E.answer(history,now)
            history+=now+reply
            raw.append(now)
        book=D.compact_quotes(raw)
        history=[]
        turns_out=[]
        for u in raw:
            y=E.answer(history,u)
            history+=u+y
            tag="joint" if len(u)>1 else "implicit" if u[0][1]==L.IT else L.LEX[u[0][0]]
            turns_out.append(D.Turn(tag,u,y,L.text(u,book)))
        cases.append((turns_out,book))
    return cases


def echo_pairs(seed,n):
    """One token changes, the true value remains invariant."""
    rng=random.Random(seed_for(seed,"false-ack"))
    out=[]
    for _ in range(n):
        s,r=rng.choice(E.keys("train"))
        busy=[k for k in E.keys("train") if k!=(s,r) and (k[0]==s or k[1]==r)]
        h=[z for _ in range(12) for z in E.round_pair(rng,*rng.choice(busy),"train")]
        pos=rng.randrange(12)*2
        v=E.value(rng,r,"train")
        error=E.other_val(rng,r,"train",v)
        h[pos:pos+2]=[(L.SET,s,r,v),(L.HEARD,s,r,v)]
        wrong=h.copy()
        wrong[pos+1]=(L.HEARD,s,r,error)
        u=[(L.ASK,s,r,L.NONE)]
        pair=[E.Episode(hist,u,E.answer(hist,u)) for hist in (h,wrong)]
        assert pair[0].target==pair[1].target
        out.extend(pair)
    return out


def rate(bits):
    return float(np.asarray(bits).mean())


@torch.inference_mode()
def run(path,a,stories,echo,stage,mode):
    m=load(path,a.device)
    seed=int(path.stem.split("-s")[-1])
    if mode in ("quiet","speaker_quiet"):
        m=repair.change(m,repair.calibration(m,seed),mode)
    m.read.gain_by_length=True
    report=dict(file=path.name,model=stage,correction=mode,n=a.n,seed=a.seed,params=counts(m),tests={})
    outcomes={}
    for label,ds in stories.items():
        obj,bits=D.structured(m,ds)
        report["tests"][label]=obj
        outcomes[label]=bits
        print(seed,stage,mode,label,round(obj["rate"],4),round(obj["session"],4),flush=True)
    z,flags,errors=evaluate(m,echo,"inert",verify=True)
    report["echo"]=dict(honest=rate(flags[::2]),wrong=rate(flags[1::2]),pair=z["both"],
                        changed=z["changed"],failures=errors)
    outcomes["echo"]=flags
    print(seed,stage,mode,"echo",z["both"],flush=True)
    controls={}
    for key in ("common","novel","cross","quote","ellipsis","first","offer","list8","list16","distant"):
        mask=exact_bits(m,data(a.seed,key,a.n),32)
        outcomes[key]=mask
        controls[key]=rate(mask[::2]&mask[1::2]) if key in ("first","distant") else rate(mask)
    report["controls"]=controls
    dest=a.out/f"{stage}-{mode}-s{seed}"
    dest.with_suffix(".json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    np.savez_compressed(dest.with_suffix(".npz"),**outcomes)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=861100)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--out",type=Path,default=Path("results/trust"))
    p.add_argument("--seeds",type=int,nargs="+",default=[15,16,17])
    p.add_argument("--device",default="cpu")
    p.add_argument("--methods",nargs="+",default=["base","quiet","continue","mixed"])
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    stories={"random":random_sessions(a.seed,a.n),"train":D.scripts(a.seed,a.n,"train"),
             "gap20":D.scripts(a.seed,a.n,"gap20")}
    echo=echo_pairs(a.seed,2*a.n)
    for seed in a.seeds:
        for method in a.methods:
            if method in ("quiet","speaker_quiet","base"):
                path=Path("work/replicate")/f"scan-small-ASRV-ASRV-r1-s{seed}.pt"
                run(path,a,stories,echo,"base",method)
            else:
                path=Path("work/replay")/f"{method}-s{seed}.pt"
                run(path,a,stories,echo,method,"none")


if __name__=="__main__":
    main()
