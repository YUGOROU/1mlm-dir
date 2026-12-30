"""Compare two representations of the same multi-turn Japanese documents."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import torch

from . import days
from .joint import Joint,parser_prompt,FREE,END,PAD
from .train_joint import Corpus,stack
from .net import counts,schedule,update


WEIGHTS={
    "summary":(23,5),"proposal":(10,7),"initial":(3,10),"multi":(4,10),
    "start":(3,16),"half":(3,12),"reject":(6,8),"change":(6,8),
    "detail":(4,6),"flow":(6,6),"voice":(6,16),"encode":(6,16),
    "free":(4,20),"route":(4,20),"chat":(8,12),"social":(4,18)
}
assert sum(z[0] for z in WEIGHTS.values())==100
DOCUMENTS=set(days.ACTIONS)|{"multi"}


def content_hash(s,ex):
    s.update(json.dumps(ex,ensure_ascii=False,separators=(",",":")).encode("utf8"))


def batch(corpus,rng,agenda,kind,b,hasher):
    lx=corpus.lx
    if kind in DOCUMENTS:
        docs=[days.build(rng,kind) for _ in range(b)]
        content_hash(hasher,[[[x.user,x.text] for x in d] for d in docs])
        return [days.example(lx,d,agenda) for d in docs],7 if agenda else 0
    if kind=="route":
        egs=[]
        for _ in range(b):
            doc=days.build(rng,rng.choice(["summary","summary","change","reject","flow"]))
            egs.append((parser_prompt(lx.encode(doc[-1].user)),[FREE,END]))
    else:
        egs=corpus.batch(rng,kind,b)
    content_hash(hasher,egs)
    return egs,0


def loss(net,data,skip,device):
    x,y,score=stack(data,device)
    values=net(x,y,score)
    if skip:
        mask=(score.long().cumsum(1)[score]<=skip)
        scope=values[~mask]
        h=values[mask]
    else:
        scope=values
        h=values.new_zeros(0)
    return values.mean(),scope,h,x.ne(PAD).sum().item(),x.numel()


@torch.inference_mode()
def check(net,corpus,agenda,device):
    rng=random.Random(841701)
    net.eval()
    metrics={}
    for key in ("summary","proposal","change","flow","detail","chat","voice","encode","route"):
        data,k=batch(corpus,rng,agenda,key,10,hashlib.sha256())
        v,txt,aux,_,_=loss(net,data,k,device)
        metrics[key]=dict(target=float(txt.mean()),plan=float(aux.mean()) if k else None)
    net.train()
    return metrics


def fit(m,corpora,a,seed,agenda):
    torch.manual_seed(310000+seed)
    rng=random.Random(330000+seed)
    s=hashlib.sha256()
    tag="agenda" if agenda else "text"
    name=tag+f"-s{seed}"
    print(name,counts(m),flush=True)
    net=m.speech
    net.train()
    m.context=320
    m.agenda=agenda
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.98),weight_decay=.035)
    warm=min(128,a.steps//10)
    run=dict(initial=a.initial.name,seed=seed,method=tag,steps=a.steps,lr=a.lr,warmup=warm,context=m.context,
             weights=WEIGHTS,coefficients=counts(m),device=a.device,torch=torch.__version__,curve=[])
    tr,va=corpora
    n,pad,target,plans,window,wn=0,0,0,0,0.,0
    rows=Counter()
    t0=time.perf_counter()
    for i in range(a.steps):
        k=rng.choices(list(WEIGHTS),weights=[j[0] for j in WEIGHTS.values()])[0]
        examples,skip=batch(tr,rng,agenda,k,WEIGHTS[k][1],s)
        obj,ls,aux,ni,pa=loss(net,examples,skip,a.device)
        update(net,opt,obj,schedule(i,a.steps,warm,a.lr))
        window+=ls.detach().sum().item()
        wn+=ls.numel()
        n+=ni
        pad+=pa
        target+=ls.numel()
        plans+=aux.numel()
        rows[k]+=len(examples)
        if (i+1)%a.log==0 or i+1==a.steps:
            stats=check(net,va,agenda,a.device)
            tel=time.perf_counter()-t0
            e=dict(step=i+1,train=window/wn,dev=stats,sec=tel,examples=dict(rows),positions=n,
                   padded=pad,scored=target,plans=plans,signature=s.hexdigest())
            print(name,i+1,round(e["train"],4),{k:round(v["target"],3) for k,v in stats.items()},
                  "elapsed",int(tel),"pos/s",round(pad/tel),flush=True)
            run["curve"].append(e)
            (a.out/(name+".json")).write_text(json.dumps(run,indent=2)+"\n")
            window,wn=0.,0
        if a.save_every and (i+1)%a.save_every==0:
            m.save(a.work/(name+f"-{i+1}.pt"))
    m.save(a.work/(name+".pt"))
    return s.hexdigest(),target,rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path,default=Path("work/joint/joint81-post.pt"))
    p.add_argument("--work",type=Path,default=Path("work/days"))
    p.add_argument("--out",type=Path,default=Path("results/days"))
    p.add_argument("--steps",type=int,default=4608)
    p.add_argument("--seeds",nargs="+",type=int,default=[92])
    p.add_argument("--modes",nargs="+",choices=["text","agenda"],default=["agenda","text"])
    p.add_argument("--log",type=int,default=256)
    p.add_argument("--save-every",type=int,default=1536)
    p.add_argument("--lr",type=float,default=.0008)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    a.out.mkdir(exist_ok=True,parents=True)
    init=Joint.load(a.initial)
    assert not init.agenda and not hasattr(init.speech,"lexical")
    corpora=[Corpus(init.lexicon,split) for split in ("train","dev")]
    for seed in a.seeds:
        expected=None
        for mode in a.modes:
            m=Joint.load(a.initial,a.device)
            invariant=fit(m,corpora,a,seed,mode=="agenda")
            if expected is None:
                expected=invariant
            else:
                assert expected==invariant,"Unequal training data, targets, or draw counts!"


if __name__=="__main__":
    main()
