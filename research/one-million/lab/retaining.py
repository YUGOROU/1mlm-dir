"""Training-only counterfactual names and an equal-position replay control."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .corpora import rows
from .eval_spoken import delayed_term,KANA
from .net import counts,schedule,update
from .train_spoken import Examples,dev,load

PREFIXES="アイウエオヤユヨワ"
ALPHABET=KANA+PREFIXES+"ヒフヘホユヨ"
assert set(PREFIXES).isdisjoint(KANA)


def replace_dialog(codec,d,r):
    term=delayed_term(d)
    if term is None:
        return None
    length=len(codec.encode(term))
    if not 2<=length<=12:
        return None
    alphabet=[x for x in ALPHABET if x in codec.ids]
    start=[x for x in PREFIXES if x in codec.ids]
    assert start and alphabet
    for _ in range(16):
        s=r.choice(start)+"".join(r.choices(alphabet,k=length-1))
        if s!=term and all(s not in orig for who,orig in d):
            break
    else:
        return None
    new=[[sp,x.replace(term,s)] for sp,x in d]
    a,b=codec.encode_dialog(d),codec.encode_dialog(new)
    assert len(a)==len(b) and codec.decode_dialog(b)==new and a!=b
    return b,length


def changed(data,codec):
    r=random.Random(871290)
    examples=list(rows("long","train"))
    offset=len(data.rows)-len(examples)
    stats=Counter()
    for i,d in enumerate(examples,offset):
        result=replace_dialog(codec,d,r)
        if result is None:
            continue
        seq,length=result
        prev=data.rows[i]
        assert len(seq)==len(prev) and np.array_equal(prev,np.asarray(codec.encode_dialog(d)))
        assert np.array_equal(np.asarray(seq)<=4,prev<=4)
        data.rows[i]=np.asarray(seq,dtype=np.int32)
        stats[length]+=1
    return dict(n_long=len(examples),replaced=sum(stats.values()),by_length=dict(stats))


def save(model,c,path,step):
    torch.save(dict(mode=model.mode,loops=model.core.loops,chars=c.chars,
                    state=model.state_dict(),step=step),path)


def run(a,kind,tr,real,va,metadata):
    model,c=load(a.initial,a.device)
    assert model.mode=="shift" and "human" in a.initial.name
    torch.manual_seed(a.seed+413)
    rng=random.Random(a.seed+817)
    other=random.Random(a.seed+712311)
    opt=torch.optim.AdamW(model.parameters(),lr=.0009,betas=(.9,.98),weight_decay=.05)
    model.train()
    replay=kind in ("replay","both")
    tag=f"{kind}-r1-{a.seed}"
    report=dict(method=kind,initial=a.initial.name,seed=a.seed,device=a.device,torch=torch.__version__,
                steps=a.steps,peak=.0009,batch=8,length=128,replayed=2 if replay else 0,params=counts(model),
                rename=metadata,curve=[])
    print(tag,"training",metadata,flush=True)
    t0=time.perf_counter()
    loss_sum,ntok,hum,total=0.,0,0,0
    order=hashlib.sha256()
    for i in range(a.steps):
        x,y,mask=tr.batch(8,rng,"cpu")
        if replay:
            rx,ry,rm=real.batch(2,other,"cpu")
            # x and y alias the same contiguous data. Identical overlap is intended.
            x[-2:]=rx
            y[-2:]=ry
            mask[-2:]=rm
            hum+=int(rm.sum())
        order.update(mask.numpy().tobytes())
        x,y,mask=[z.to(a.device) for z in (x,y,mask)]
        loss=(model(x,y)*mask).sum()/mask.sum()
        update(model,opt,loss,schedule(i,a.steps,min(128,a.steps//8),.0009))
        n=int(mask.sum())
        total+=n
        ntok+=n
        loss_sum+=loss.item()*n
        if (i+1)%256==0 or i+1==a.steps:
            dev_nll=dev(model,va,8,a.device)
            elapsed=time.perf_counter()-t0
            row=dict(step=i+1,nll=loss_sum/ntok,dev=dev_nll,supervised=total,human=hum,
                     signature=order.hexdigest(),sec=elapsed)
            report["curve"].append(row)
            print(tag,i+1,round(row["nll"],4),round(dev_nll,4),total,hum,round(elapsed),flush=True)
            (a.out/f"{tag}.json").write_text(json.dumps(report,indent=2)+"\n")
            loss_sum,ntok=0.,0
    save(model,c,a.work/f"{tag}.pt",a.steps)
    return order.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=Path("work/retaining"))
    p.add_argument("--out",type=Path,default=Path("results/retaining"))
    p.add_argument("--initial",type=Path,default=Path("work/spoken/shift-r1-71-human.pt"))
    p.add_argument("--control",type=Path,default=Path("work/spoken/shift-r1-71-post.pt"))
    p.add_argument("--steps",type=int,default=2048)
    p.add_argument("--seed",type=int,default=71)
    p.add_argument("--modes",nargs="+",default=["replay","rename","both"],choices=["replay","rename","both","plain"])
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    a.out.mkdir(exist_ok=True,parents=True)
    m,c=load(a.control,a.device)
    assert m.mode=="shift"
    with torch.no_grad():
        m.head.gains.weight.zero_()
        m.head.gains.bias.zero_()
    save(m,c,a.work/f"without-gain-r1-{a.seed}.pt",a.steps)
    tr,va=[Examples(c,x,"post",128) for x in ("train","dev")]
    real=Examples(c,"train","human",128)
    metadata=None
    signatures={}
    for key in sorted(a.modes,key=lambda z:z in ("both","rename")):
        if key in ("both","rename") and metadata is None:
            metadata=changed(tr,c)
        signatures[key]=run(a,key,tr,real,va,metadata)
    for i,j in [("plain","rename"),("replay","both")]:
        if i in signatures and j in signatures:
            assert signatures[i]==signatures[j]


if __name__=="__main__":
    main()
