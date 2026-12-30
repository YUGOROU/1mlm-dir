"""Matched post-training on unmarked Japanese names and affective dialogues."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import torch

from . import days as D
from . import experiences as X
from .joint import Joint,parser_prompt,FREE,END,PAD
from .train_joint import Corpus,stack
from .train_days import content_hash
from .net import counts,schedule,update

# Update weights and batch sizes. All non-experience examples have identical
# CONTEXTS and targets in the two conditions, including the agenda prefix.
WEIGHTS={
    "start":(17,14),"emotion":(17,10),"recall":(27,8),"router":(7,18),
    "summary":(4,5),"proposal":(2,7),"change":(3,8),"reject":(3,8),
    "detail":(2,6),"half":(2,12),"free":(2,20),"encode":(5,16),
    "voice":(5,16),"social":(2,16),"chat":(2,10)
}
assert sum(w for w,_ in WEIGHTS.values())==100
NEW=("start","emotion","recall")
OLD=("summary","proposal","change","reject","detail","half")


def batch(data,rng,memo,key,n,hasher):
    lx=data.lx
    if key in NEW or key in OLD:
        coded=memo if key in NEW else True
        docs=[X.training(lx,rng,key) if key in NEW else D.build(rng,key) for _ in range(n)]
        content_hash(hasher,[[[x.user,x.text] for x in d] for d in docs])
        return [D.example(lx,d,coded) for d in docs],[len(d[-1].code)*int(coded) for d in docs]
    if key=="router":
        egs=[]
        for _ in range(n):
            doc=X.training(lx,rng,rng.choice(NEW))
            egs.append((parser_prompt(lx.encode(doc[-1].user)),[FREE,END]))
    else:
        egs=data.batch(rng,key,n)
    content_hash(hasher,egs)
    return egs,[0]*n


def loss(net,examples,skips,device):
    x,y,score=stack(examples,device)
    values=net(x,y,score)
    prefix=score.long().cumsum(1)<=torch.tensor(skips,device=device)[:,None]
    aux=prefix[score]
    return values.mean(),values[~aux],values[aux],int(x.ne(PAD).sum()),x.numel()


@torch.inference_mode()
def dev(net,corpus,memo,device):
    # Fresh draws from the fit grammar. No new wording, suffix or name set.
    net.eval()
    rng=random.Random(841789)
    row={}
    for k in NEW+("router","summary","change","chat","voice","encode"):
        examples,skips=batch(corpus,rng,memo,k,12,hashlib.sha256())
        _,txt,aux,_,_=loss(net,examples,skips,device)
        row[k]=dict(nll=float(txt.mean()),prefix=float(aux.mean()) if len(aux) else None)
    net.train()
    return row


def fit(m,corpora,a,seed,memo):
    torch.manual_seed(510000+seed)
    rng=random.Random(530000+seed)
    m.memo=memo
    assert m.agenda and m.context==320 and not hasattr(m.speech,"lexical")
    net=m.speech.train()
    tr,va=corpora
    s=hashlib.sha256()
    tag="memo" if memo else "literal"
    name=f"{tag}-s{seed}"
    print(name,counts(m),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.98),weight_decay=.035)
    warm=min(144,a.steps//10)
    run=dict(initial=a.initial.name,seed=seed,method=tag,steps=a.steps,lr=a.lr,warmup=warm,
             context=m.context,weights=WEIGHTS,coefficients=counts(m),device=a.device,
             torch=torch.__version__,curve=[])
    rows=Counter()
    n,pad,target,plans,window,wn=0,0,0,0,0.,0
    t0=time.perf_counter()
    for i in range(a.steps):
        k=rng.choices(list(WEIGHTS),weights=[v[0] for v in WEIGHTS.values()])[0]
        examples,skips=batch(tr,rng,memo,k,WEIGHTS[k][1],s)
        v,txt,aux,ni,pa=loss(net,examples,skips,a.device)
        update(net,opt,v,schedule(i,a.steps,warm,a.lr))
        window+=txt.detach().sum().item()
        wn+=len(txt)
        n+=ni
        pad+=pa
        target+=len(txt)
        plans+=len(aux)
        rows[k]+=len(examples)
        if (i+1)%a.log==0 or i+1==a.steps:
            stats=dev(net,va,memo,a.device)
            elapsed=time.perf_counter()-t0
            e=dict(step=i+1,train=window/wn,dev=stats,sec=elapsed,examples=dict(rows),positions=n,
                   padded=pad,scored=target,plans=plans,signature=s.hexdigest())
            print(name,i+1,round(e["train"],4),{k:round(v["nll"],3) for k,v in stats.items()},
                  "elapsed",int(elapsed),"pos/s",round(pad/elapsed),flush=True)
            run["curve"].append(e)
            (a.out/(name+".json")).write_text(json.dumps(run,indent=2)+"\n")
            window,wn=0.,0
        if a.save_every and (i+1)%a.save_every==0:
            m.save(a.work/(name+f"-{i+1}.pt"))
    m.save(a.work/(name+".pt"))
    return s.hexdigest(),target,rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path,default=Path("work/days/agenda-s92.pt"))
    p.add_argument("--work",type=Path,default=Path("work/open"))
    p.add_argument("--out",type=Path,default=Path("results/open"))
    p.add_argument("--steps",type=int,default=5120)
    p.add_argument("--seeds",nargs="+",type=int,default=[95])
    p.add_argument("--modes",nargs="+",choices=["literal","memo"],default=["memo","literal"])
    p.add_argument("--log",type=int,default=256)
    p.add_argument("--save-every",type=int,default=1280)
    p.add_argument("--lr",type=float,default=.00075)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    a.out.mkdir(exist_ok=True,parents=True)
    init=Joint.load(a.initial)
    corpora=[Corpus(init.lexicon,split) for split in ("train","dev")]
    for seed in a.seeds:
        expected=None
        for mode in a.modes:
            m=Joint.load(a.initial,a.device)
            invariant=fit(m,corpora,a,seed,mode=="memo")
            if expected is None:
                expected=invariant
            else:
                assert expected==invariant,"unequal visible data or target count"


if __name__=="__main__":
    main()
