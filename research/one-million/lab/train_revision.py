"""Stress the alignment of self-written proposal labels under local edits.

Use an independent RNG to prepend irrelevant, completed consultations only
for local turns. Never demonstrate a summary with a revision. One treatment
uses both valid choices in the training loss for a declined suggestion.
"""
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
from . import protocol as P
from . import scenes as S
from .joint import Joint,PAD
from .train_joint import Corpus,stack
from .train_days import content_hash
from . import train_open
from .net import counts,schedule,update


LOCAL=("reject","change","detail","flow")
OTHER=("summary","proposal","initial","multi","start","half")
FIXED={
    "reject":(25,9),"change":(20,9),"flow":(5,5),"detail":(4,6),
    "summary":(7,5),"proposal":(6,7),"initial":(2,10),"multi":(3,10),
    "start":(2,14),"half":(2,12),"encode":(5,16),"voice":(5,16),
    "free":(4,16),"social":(3,16),"chat":(7,10)}
assert sum(z[0] for z in FIXED.values())==100
REPLAY={"memo_start":(6,14),"emotion":(5,10),"recall":(9,8),"router":(3,16)}
MODES=("continue","prefix","balanced","weighted","uniform")


def distractors(rng,doc):
    """At most two *other* topics. No withheld triple, even mid-edit."""
    d=P.parse(doc[-1].code)["domain"]
    order=rng.sample([j for j in range(3) if j!=d],rng.randrange(3))
    ids=[x for z in doc if (x:=P.parse(z.code)["item"]) is not None]
    assert 1<=len(set(ids))<=2
    while True:
        past=[rng.choice(S.IDEAS[12*k:12*(k+1)]) for k in order]
        if len(past)<2 or all((sum(i.idx for i in past)+x)%3!=2 for x in ids):
            break
    return [D.suggest(rng,D.opening(rng,s),s) for s in past]


def alternatives(doc):
    old,new=(P.parse(z.code)["item"] for z in doc[-2:])
    t=S.IDEAS[old]
    assert new!=old
    choices=[P.ITEM+i.idx for i in S.compatible(t.domain,t.a,t.b) if i.idx!=old]
    assert len(choices)==2 and P.ITEM+new in choices
    return choices


def batch(key,n,tr,memo,rng,other,mode,digest):
    if key not in LOCAL+OTHER:
        return (*train_open.batch(tr,rng,memo,"start" if key=="memo_start" else key,n,digest),None)
    docs=[D.build(rng,key) for _ in range(n)]
    content_hash(digest,[[[z.user,z.text,z.code] for z in d] for d in docs])
    labels=[alternatives(d) for d in docs] if key=="reject" else None
    if key in LOCAL and mode!="continue":
        docs=[distractors(other,d)+d for d in docs]
    egs=[D.example(tr.lx,d,True) for d in docs]
    return egs,[7]*n,labels


def balanced_loss(net,x,y,score,labels,weight):
    # Dense probabilities over the *whole* vocabulary. An item occurs at
    # prefix position five. A hard, sampled target remains for all later
    # tokens, including the visible Japanese conditioned on that item.
    p=net(x)
    at=score&(score.long().cumsum(1)==5)
    choices=torch.as_tensor(labels,device=x.device)
    assert at.sum()==x.size(0) and (choices==y[at][:,None]).any(-1).all()
    ce=-p.gather(-1,y[...,None]).squeeze(-1).clamp_min(1.e-30).log()
    avg=-p[at].gather(1,choices).clamp_min(1.e-30).log().mean(-1)
    loss=(ce[score&~at].sum()+weight*avg.sum())/((score&~at).sum()+weight*len(avg))
    return loss,ce[score]


def fit(a,mode,tr,va):
    m=Joint.load(a.initial,a.device)
    assert m.agenda and not hasattr(m.speech,"lexical")
    torch.manual_seed(710000+a.seed)
    rng=random.Random(730000+a.seed)
    other=random.Random(740000+a.seed)
    net=m.speech.train()
    weights=FIXED|REPLAY if m.memo else FIXED
    name=f"{mode}-s{a.seed}"
    print(name,counts(m),m.memo,flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.98),weight_decay=.03)
    warm=min(96,a.steps//10)
    weight=a.weight if mode in ("balanced","weighted") else 1.
    run=dict(initial=a.initial.name,method=mode,seed=a.seed,steps=a.steps,lr=a.lr,
             weight=weight,warmup=warm,weights=weights,memo=m.memo,
             context=m.context,coefficients=counts(m),device=a.device,torch=torch.__version__,curve=[])
    counts_by_type=Counter()
    seen,targets,template=(hashlib.sha256() for _ in range(3))
    pos,pad,scored,window,wn=0,0,0,0.,0
    t0=time.perf_counter()
    for i in range(a.steps):
        key=rng.choices(list(weights),weights=[z[0] for z in weights.values()])[0]
        n=weights[key][1]
        egs,skips,labels=batch(key,n,tr,m.memo,rng,other,mode,template)
        content_hash(seen,egs)
        content_hash(targets,[t for c,t in egs])
        x,y,mask=stack(egs,a.device)
        if labels is not None and mode in ("balanced","weighted","uniform"):
            if mode=="weighted":
                labels=[[int(z[4])]*2 for _,z in egs]
            loss,per=balanced_loss(net,x,y,mask,labels,weight)
        else:
            per=net(x,y,mask)
            loss=per.mean()
        update(net,opt,loss,schedule(i,a.steps,warm,a.lr))
        counts_by_type[key]+=n
        pos+=int(x.ne(PAD).sum())
        pad+=x.numel()
        scored+=len(per)
        window+=per.detach().sum().item()
        wn+=len(per)
        if (i+1)%a.log==0 or i+1==a.steps:
            tel=time.perf_counter()-t0
            valid=diagnostic(net,va,m.memo,a.device)
            e=dict(step=i+1,ce=window/wn,dev=valid,sec=tel,examples=dict(counts_by_type),
                   positions=pos,padded=pad,scored=scored,inputs=seen.hexdigest(),targets=targets.hexdigest(),
                   template=template.hexdigest())
            run["curve"].append(e)
            print(name,i+1,round(window/wn,3),{k:round(v,4) for k,v in valid.items()},round(tel),flush=True)
            (a.out/(name+".json")).write_text(json.dumps(run,indent=2)+"\n")
            window,wn=0.,0
    m.save(a.work/(name+".pt"))
    return template.hexdigest(),targets.hexdigest(),seen.hexdigest()


@torch.inference_mode()
def diagnostic(net,va,memo,device):
    net.eval()
    rng,other=random.Random(81577),random.Random(81685)
    r={}
    for key in ("reject","change","summary","encode","chat"):
        egs,skips,labels=batch(key,24,va,memo,rng,other,"prefix",hashlib.sha256())
        x,y,mask=stack(egs,device)
        p=net(x)
        ce=-p.gather(-1,y[...,None]).squeeze(-1).clamp_min(1.e-30).log()
        r[key]=float(ce[mask].mean())
        if key=="reject":
            choice=p[mask & (mask.long().cumsum(1)==5)]
            ok=torch.as_tensor(labels,device=device)
            r["legal_mass"]=float(choice.gather(1,ok).sum(-1).mean())
            r["legal_best"]=float((choice.argmax(-1,keepdim=True)==ok).any(-1).float().mean())
    net.train()
    return r


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path,default=Path("work/days/agenda-s92.pt"))
    p.add_argument("--work",type=Path,default=Path("work/revision"))
    p.add_argument("--out",type=Path,default=Path("results/revision"))
    p.add_argument("--steps",type=int,default=1536)
    p.add_argument("--seed",type=int,default=97)
    p.add_argument("--modes",nargs="+",choices=MODES,default=["balanced","prefix","continue"])
    p.add_argument("--log",type=int,default=256)
    p.add_argument("--lr",type=float,default=.00045)
    p.add_argument("--weight",type=float,default=8.)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    a.out.mkdir(exist_ok=True,parents=True)
    init=Joint.load(a.initial)
    tr,va=[Corpus(init.lexicon,split) for split in ("train","dev")]
    checks={method:fit(a,method,tr,va) for method in a.modes}
    assert len(set(t[:2] for t in checks.values()))==1
    assert len({v for k,v in checks.items() if k!="continue"})<=1


if __name__=="__main__":
    main()
