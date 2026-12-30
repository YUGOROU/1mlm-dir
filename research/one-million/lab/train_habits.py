"""Fit two matched models on requests to listen, suggest or reconsider."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from . import habits as H, language as L, train_open as O,train_binding as B, days as D
from .joint import Joint,END,FREE,parser_prompt
from .net import counts,schedule,update
from .train_joint import Corpus
from .train_days import content_hash


WEIGHTS={
    "first":(14,12),"concern":(13,9),"hear":(6,7),"ask":(10,6),
    "other":(7,5),"recap":(8,5),"thanks":(2,5),"hroute":(6,16),
    "start":(4,12),"emotion":(3,10),"recall":(4,9),"router":(2,16),
    "summary":(4,5),"change":(3,8),"reject":(2,8),"detail":(1,6),
    "free":(2,18),"encode":(3,16),"voice":(3,16),"chat":(3,10)}
assert sum(v[0] for v in WEIGHTS.values())==100


def streams(seed):
    return [random.Random(k+seed) for k in (878000,879000,880000,881000)]


def fingerprint(s):
    return hashlib.sha256(s.encode()).hexdigest()


def batch(data,gen,key,n,notes,chars,signature,known):
    rng,slots,noise,neg=gen
    lx=data.lx
    if key in H.KINDS or key=="hroute":
        docs=[H.conversation(rng,key if key in H.KINDS else rng.choice(H.KINDS)) for _ in range(n)]
        for name,d in docs:
            known.update(fingerprint(z.user) for z in d)
        content_hash(signature,[[name,[[z.user,z.text] for z in doc]] for name,doc in docs])
        if key=="hroute":
            return [(parser_prompt(lx.encode(d[-1].user)),[FREE,END]) for _,d in docs],[0]*n,[]
        ready=[H.encode(lx,d,slots.randrange(L.OPEN,L.VOCAB),notes) for d in docs]
        egs,offset,ptr=map(list,zip(*ready))
    else:
        egs,offset,ptr=B.batch(data,rng,key,n,signature,slots)
    if key in ("first","start"):
        for _ in range(4):
            text=D.build(neg,neg.choice(D.ACTIONS))[-1].user
            ptr.append((text,None))
    ptr=[B.altered(x,noise,chars) for x in ptr]
    known.update(fingerprint(s) for s,a in ptr)
    return egs,offset,ptr


@torch.inference_mode()
def development(m,data,chars,device):
    m.eval()
    gen=streams(845011)
    stats={}
    for k in (*H.KINDS,"hroute","start","recall","summary","encode"):
        egs,skips,ptr=batch(data,gen,k,6,m.habits,chars,hashlib.sha256(),set())
        _,txt,plans,_,_=O.loss(m.speech,egs,skips,device)
        z=dict(text=float(txt.mean()),prefix=float(plans.mean()) if len(plans) else None)
        if ptr:
            _,ok=B.span_loss(m.speech,m.lexicon,ptr,device)
            z["boundary"]=float(ok.float().mean())
        stats[k]=z
    m.speech.train()
    return stats


def fit(a,tr,va,mode):
    m=Joint.load(a.initial,a.device)
    assert m.memo and m.agenda and hasattr(m.speech,"boundary")
    assert not hasattr(m.speech,"recurrence")
    m.habits=mode=="note"
    torch.manual_seed(877000+a.seed)
    gen=streams(a.seed)
    net=m.speech.train()
    chars=sorted({c for term in m.lexicon.extra for c in term if c.isalpha()})
    name=f"habit-{mode}-s{a.seed}"
    print(name,counts(m),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.98),weight_decay=.035)
    warm=min(128,a.steps//10)
    run=dict(initial=a.initial.name,mode=mode,steps=a.steps,seed=a.seed,lr=a.lr,warmup=warm,
             span_weight=a.weight,params=counts(m),weights=WEIGHTS,
             device=a.device,torch=torch.__version__,curve=[])
    docs,labels,all_stream=hashlib.sha256(),hashlib.sha256(),hashlib.sha256()
    examples=Counter()
    known=set()
    npos=total=extra=spans=window=pad=0
    ce=0.
    started=time.perf_counter()
    for i in range(a.steps):
        k=gen[0].choices(list(WEIGHTS),weights=[v[0] for v in WEIGHTS.values()])[0]
        b=WEIGHTS[k][1]
        egs,skips,ptr=batch(tr,gen,k,b,m.habits,chars,docs,known)
        content_hash(labels,[[t[s:] for (c,t),s in zip(egs,skips)],ptr])
        content_hash(all_stream,egs)
        loss,visible,codes,nn,padded=O.loss(net,egs,skips,a.device)
        if ptr:
            aux,_=B.span_loss(net,m.lexicon,ptr,a.device)
            loss=loss+a.weight*aux
        update(net,opt,loss,schedule(i,a.steps,warm,a.lr))
        ce+=float(visible.sum().detach())
        window+=len(visible)
        total+=len(visible)
        extra+=len(codes)
        npos+=nn
        spans+=len(ptr)
        pad+=padded
        examples[k]+=b
        if (i+1)%a.log==0 or i+1==a.steps:
            stats=development(m,va,chars,a.device)
            t=time.perf_counter()-started
            row=dict(step=i+1,train=ce/window,sec=t,dev=stats,examples=dict(examples),positions=npos,
                     scored=total,codes=extra,spans=spans,padded=pad,signature=docs.hexdigest(),
                     targets=labels.hexdigest(),stream=all_stream.hexdigest(),unique=len(known))
            run["curve"].append(row)
            print(name,i+1,round(ce/window,4),[round(stats[k]["text"],3) for k in H.KINDS],
                  round(stats["first"]["boundary"],3),round(t),flush=True)
            (a.out/(name+".json")).write_text(json.dumps(run,indent=2)+"\n")
            window,ce=0,0.
        if a.save_every and (i+1)%a.save_every==0 and (i+1)<a.steps:
            m.save(a.work/f"{name}-{i+1}.pt")
    m.save(a.work/(name+".pt"))
    (a.work/(name+".input.sha256")).write_text("\n".join(sorted(known))+"\n")
    return docs.hexdigest(),labels.hexdigest(),total,spans


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path,default=Path("work/binding/varspan-s95.pt"))
    p.add_argument("--modes",nargs="+",default=["note","text"],choices=["note","text"])
    p.add_argument("--seed",type=int,default=109)
    p.add_argument("--steps",type=int,default=3584)
    p.add_argument("--weight",type=float,default=.18)
    p.add_argument("--lr",type=float,default=.00065)
    p.add_argument("--log",type=int,default=256)
    p.add_argument("--save-every",type=int,default=1792)
    p.add_argument("--device",default="cpu")
    p.add_argument("--work",type=Path,default=Path("work/habits"))
    p.add_argument("--out",type=Path,default=Path("results/habits"))
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    a.out.mkdir(exist_ok=True,parents=True)
    lx=Joint.load(a.initial).lexicon
    tr,va=[Corpus(lx,k) for k in ("train","dev")]
    sig=[fit(a,tr,va,mode) for mode in a.modes]
    assert len(set(sig))==1,"mismatched visible data"

if __name__=="__main__":
    main()

