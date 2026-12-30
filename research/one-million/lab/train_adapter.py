"""Learn a tiny parser update with a frozen backbone, or update the full model."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import torch

from . import experiences as X
from . import scenes, pairs, wording as W
from .corpora import rows
from .joint import Joint,add_adapters,compact_history,parser_prompt,FREE,END,PAD
from .net import counts,schedule,update
from .train_joint import stack


def negatives(part):
    return [u for name in ("short","long") for d in rows(name,part) for sp,u in d if sp==0]


def nonplan(lx,rng,pool,open_chat=True):
    q=rng.random()
    if q<.28:
        return W.negative(rng)
    if q<.48:
        return scenes.scene_training(rng)[0][-1]
    if q<.60:
        return pairs.social(rng)[0][0]
    if open_chat and q<.80:
        return X.training(lx,rng,rng.choice(["start","emotion","recall"]))[-1].user
    return rng.choice(pool)


class Stream:
    def __init__(self,m,seed,neg,variant):
        self.m=m
        self.draws=random.Random(seed)
        self.style=random.Random(seed+99187)
        self.extra=random.Random(seed+222738)
        self.neg=neg
        self.variant=variant
        self.values=hashlib.sha256()
        self.text=hashlib.sha256()
        self.inputs=set()

    def sample(self,n,force=None):
        lx=self.m.lexicon
        k=self.draws.choice([0,0,1,1,1,1,1,1,2,3]) if force is None else force
        result=[]
        for _ in range(n):
            if k==0:
                s=nonplan(lx,self.extra,self.neg,self.m.agenda)
                x,y=lx.encode(s,{}),[FREE,END]
            else:
                s,x,y=W.example(lx,self.draws,self.style,k,self.variant)
            self.inputs.add(hashlib.sha256(s.encode("utf-8")).hexdigest())
            self.values.update(json.dumps(y).encode())
            self.text.update(json.dumps([x,y]).encode())
            result.append((parser_prompt(x),y))
        return k,result


@torch.inference_mode()
def dev(m,pool,device):
    reports={}
    for tag,v,n in [("one",False,1),("multi",False,2),("aug",True,1),("aug2",True,2),("other",True,0)]:
        _,eg=Stream(m,838221,pool,v).sample(48,n)
        cost=m.speech(*stack(eg,device))
        reports[tag]=float(cost.mean())
    return reports


def fit(m,train,valid,method,a):
    torch.manual_seed(a.seed)
    compact_history(m)
    m.eval()
    adapter=method!="full"
    if adapter:
        m.requires_grad_(False)
        add_adapters(m.speech)
        peak=a.lr
    else:
        m.records.requires_grad_(False)
        peak=a.full_lr
    m.eval()
    params=[v for v in m.speech.parameters() if v.requires_grad]
    nweights=sum(x.numel() for x in params)
    if adapter:
        assert nweights==2688
    assert counts(m)["total"]<=1000000
    name=f"{method}-s{a.seed}"
    print(name,nweights,counts(m)["total"],flush=True)
    optimizer=torch.optim.AdamW(params,lr=peak,betas=(.9,.98),weight_decay=.02)
    warm=min(100,a.steps//10)
    ds=Stream(m,253100+a.seed,train,method!="original")
    report=dict(initial=a.initial.name,method=method,seed=a.seed,steps=a.steps,batch=a.batch,
                device=a.device,torch=torch.__version__,trainable=nweights,total=counts(m)["total"],
                lr=peak,warmup=warm,curve=[])
    pos,words,loss,window=0,0,0.,0
    usage=Counter()
    t0=time.perf_counter()
    for i in range(a.steps):
        k,eg=ds.sample(a.batch)
        x,y,mask=stack(eg,a.device)
        ce=m.speech(x,y,mask)
        update(m.speech,optimizer,ce.mean(),schedule(i,a.steps,warm,peak))
        usage[k]+=a.batch
        loss+=ce.detach().sum().item()
        window+=len(ce)
        words+=len(ce)
        pos+=int(x.ne(PAD).sum())
        if (i+1)%a.log==0 or i+1==a.steps:
            dev_nll=dev(m,valid,a.device)
            elapsed=time.perf_counter()-t0
            report["curve"].append(dict(step=i+1,loss=loss/window,dev=dev_nll,examples=dict(usage),
                                        sec=elapsed,scored=words,positions=pos,input_output=ds.text.hexdigest(),
                                        targets=ds.values.hexdigest()))
            print(name,i+1,round(loss/window,4),{k:round(v,4) for k,v in dev_nll.items()},round(elapsed),flush=True)
            (a.out/f"{name}.json").write_text(json.dumps(report,indent=2)+"\n")
            loss,window=0.,0
    m.save(a.work/f"{name}.pt")
    (a.work/f"{name}.input.sha256").write_text("\n".join(sorted(ds.inputs))+"\n")
    return ds.values.hexdigest(),ds.text.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path,default=Path("work/joint/shared.pt"))
    p.add_argument("--steps",type=int,default=2048)
    p.add_argument("--seed",type=int,default=96)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--modes",nargs="+",choices=["original","varied","full"],default=["varied","full","original"])
    p.add_argument("--device",default="cpu")
    p.add_argument("--lr",type=float,default=.007)
    p.add_argument("--full-lr",type=float,default=.0004)
    p.add_argument("--log",type=int,default=256)
    p.add_argument("--work",type=Path,default=Path("work/adapter"))
    p.add_argument("--out",type=Path,default=Path("results/adapter"))
    a=p.parse_args()
    for d in (a.work,a.out):
        d.mkdir(parents=True,exist_ok=True)
    tr,va=negatives("train"),negatives("dev")
    checks={method:fit(Joint.load(a.initial,a.device),tr,va,method,a) for method in a.modes}
    assert len({z[0] for z in checks.values()})==1
    if "varied" in checks and "full" in checks:
        assert checks["varied"]==checks["full"]


if __name__=="__main__":
    main()
