"""Keep Japanese responses and latent decisions fixed; vary user messages."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import time
import torch
from . import days as D,experiences as X,protocol as P,language as L,utterances as U
from . import train_binding as B, train_open as O
from .joint import Joint,END,FREE,parser_prompt
from .train_joint import Corpus,stack
from .train_days import content_hash
from .net import counts,schedule,update

WEIGHTS={"start":(17,14),"emotion":(12,10),"recall":(13,9),"choice":(20,11),
         "route":(8,16),"summary":(5,5),"reject":(3,8),"change":(4,8),"detail":(2,6),
         "proposal":(2,7),"encode":(4,16),"voice":(4,16),"free":(3,16),"chat":(3,10)}
assert sum(v[0] for v in WEIGHTS.values())==100
TREATMENTS=("plain","varied","weighted")
TASKS=(*O.NEW,"choice")


def name_text(lx,z,style):
    d,a,ids=P.read_note(z.code)
    word=lx.decode(ids) if a in (P.MENTION,P.REPLACE) else ""
    s=U.personal(style,d,a,word)
    return s if not word or s.count(word)==1 else z.user


def document(lx,rng,style,key,vary):
    if key=="choice":
        doc=D.build(rng,"initial")
        z=P.parse(doc[-1].code)
        assert len(doc)==1 and z["action"]=="suggest"
        if vary and style.random()<.83:
            u=U.request(style,z["domain"],z["a"],z["b"])
            doc[-1]=replace(doc[-1],user=u)
    else:
        doc=X.training(lx,rng,key)
        if vary and style.random()<.83:
            doc[-1]=replace(doc[-1],user=name_text(lx,doc[-1],style))
    return doc


def streams(seed):
    return [random.Random(s+seed) for s in (821000,822000,823000,824000,825000)]


def batch(ds,generators,key,b,method,chars,known):
    rng,style,slots,noise,neg=generators
    lx=ds.lx
    egs=[]
    ptr=[]
    def track(s):
        known.add(hashlib.sha256(s.encode("utf-8")).hexdigest())
    if key in TASKS+("route",):
        for _ in range(b):
            kind=rng.choice(TASKS) if key=="route" else key
            doc=document(lx,rng,style,kind,method!="plain")
            s=doc[-1].user
            track(s)
            if key=="route":
                egs.append((parser_prompt(lx.encode(s)),[FREE,END]))
                continue
            if key=="choice":
                egs.append(D.example(lx,doc,True))
                ptr.append((s,None))
            else:
                sample,_,span=B.rewrite(lx,doc,slots.sample(range(L.OPEN,L.VOCAB),2))
                egs.append(sample)
                p=B.altered(span,noise,chars)
                ptr.append(p)
                track(p[0])
        if key=="start":
            for _ in range(4):
                s=D.build(neg,neg.choice(D.ACTIONS))[-1].user
                ptr.append((s,None))
                track(s)
    else:
        egs,_=O.batch(ds,rng,True,key,b,hashlib.sha256())
    return egs,ptr


def weight_loss(loss,mask,key,boost):
    if key not in TASKS or boost==1:
        return loss.mean()
    # Decisions appear twice in their own plan before any Japanese text:
    # two/three variable columns, irrespective of the visible reply length.
    order=mask.long().cumsum(1)
    pos=order.ge(2)&order.le(4 if key=="choice" else 3)
    w=1.+(boost-1.)*pos[mask]
    return (loss*w).sum()/w.sum()


@torch.inference_mode()
def dev(m,va,chars,device):
    m.eval()
    stats={}
    for mode in ("plain","varied"):
        gen=streams(98141)
        for k in (*TASKS,"route","summary"):
            egs,ptr=batch(va,gen,k,12,mode,chars,set())
            x,y,mask=stack(egs,device)
            ce=m.speech(x,y,mask)
            row=dict(ce=float(ce.mean()))
            if k in TASKS:
                pos=mask.long().cumsum(1)[mask]
                row["decision"]=float(ce[(pos>=2)&(pos<=(4 if k=="choice" else 3))].mean())
            if ptr:
                _,ok=B.span_loss(m.speech,m.lexicon,ptr,device)
                row["spans"]=float(ok.float().mean())
            stats[mode+"-"+k]=row
    m.speech.train()
    return stats


def fit(a,tr,va,method):
    m=Joint.load(a.initial,a.device)
    assert m.memo and hasattr(m.speech,"boundary") and not hasattr(m.speech,"recurrence")
    torch.manual_seed(820000+a.seed)
    gen=streams(a.seed)
    net=m.speech.train()
    lx=m.lexicon
    chars=sorted({c for w in lx.extra for c in w if c.isalpha()})
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.98),weight_decay=.035)
    name=f"{method}-s{a.seed}"
    boost=6. if method=="weighted" else 1.
    warm=min(a.steps//10,112)
    run=dict(initial=a.initial.name,method=method,seed=a.seed,steps=a.steps,lr=a.lr,warmup=warm,
             decision_weight=boost,weights=WEIGHTS,params=counts(m),torch=torch.__version__,
             device=a.device,curve=[])
    old_targets=hashlib.sha256()
    data=hashlib.sha256()
    known=set()
    examples=Counter()
    tokens=pad=positions=window=0
    cum=0.
    print(name,counts(m),flush=True)
    t0=time.perf_counter()
    for i in range(a.steps):
        k=gen[0].choices(list(WEIGHTS),weights=[a0[0] for a0 in WEIGHTS.values()])[0]
        b=WEIGHTS[k][1]
        egs,ptr=batch(tr,gen,k,b,method,chars,known)
        content_hash(data,[egs,ptr])
        content_hash(old_targets,[y for x,y in egs])
        x,y,mask=stack(egs,a.device)
        ce=net(x,y,mask)
        v=weight_loss(ce,mask,k,boost)
        if ptr:
            aux,_=B.span_loss(net,lx,ptr,a.device)
            v=v+.19*aux
        update(net,opt,v,schedule(i,a.steps,warm,a.lr))
        tokens+=len(ce)
        window+=len(ce)
        cum+=float(ce.detach().sum())
        pad+=x.numel()
        positions+=int(x.ne(0).sum())
        examples[k]+=b
        if (i+1)%a.log==0 or i+1==a.steps:
            stats=dev(m,va,chars,a.device)
            row=dict(step=i+1,ce=cum/window,sec=time.perf_counter()-t0,dev=stats,
                     targets=old_targets.hexdigest(),stream=data.hexdigest(),examples=dict(examples),
                     labels=tokens,positions=positions,padded=pad,unique_input=len(known))
            run["curve"].append(row)
            print(name,i+1,round(row["ce"],4),
                  [round(stats["varied-"+k]["decision"],4) for k in TASKS],
                  round(stats["varied-start"]["spans"],3),round(row["sec"]),flush=True)
            (a.out/f"{name}.json").write_text(json.dumps(run,indent=2)+"\n")
            window=0
            cum=0.
    m.save(a.work/f"{name}.pt")
    (a.work/f"{name}.input.sha256").write_text("\n".join(sorted(known))+"\n")
    return old_targets.hexdigest(),data.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path,default=Path("work/binding/varspan-s95.pt"))
    p.add_argument("--methods",nargs="+",default=["weighted","varied","plain"],choices=TREATMENTS)
    p.add_argument("--steps",type=int,default=3072)
    p.add_argument("--seed",type=int,default=107)
    p.add_argument("--log",type=int,default=256)
    p.add_argument("--lr",type=float,default=.00056)
    p.add_argument("--device",default="cpu")
    p.add_argument("--work",type=Path,default=Path("work/variety"))
    p.add_argument("--out",type=Path,default=Path("results/variety"))
    a=p.parse_args()
    for folder in (a.work,a.out):
        folder.mkdir(exist_ok=True,parents=True)
    lx=Joint.load(a.initial).lexicon
    tr,va=[Corpus(lx,split) for split in ("train","dev")]
    checks={method:fit(a,tr,va,method) for method in a.methods}
    assert len({v[0] for v in checks.values()})==1
    assert len({v[1] for k,v in checks.items() if k!="plain"})<=1


if __name__=="__main__":
    main()
