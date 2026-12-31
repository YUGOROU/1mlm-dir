"""Estimate the one-symbol-per-utterance model using actual training dialogues.

This is a controlled follow-up to the speech-only baseline. Personal profiles,
names of participants, and evaluation annotations are not used. The label
function below is never called as part of generating or scoring a response.
"""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import torch

from . import open_bits as B
from .corpora import rows
from .net import counts,schedule,update
from .spoken import START,END,USER,BOT,PAD
from .train_spoken import load

RUN=re.compile(r"[一-龥々ァ-ヶーＡ-Ｚａ-ｚA-Za-z0-9０-９]{2,}")


def units(s):
    return {w[i:i+2] for w in RUN.findall(s) for i in range(len(w)-1)}


def cues(codec,history):
    """Derive spelling sets from only the visible history, ending on a speaker.

    The first utterance may have lost its speaker tag or partial UTF-8.
    Its text still counts as visible but has no assumed speaker.
    """
    assert history and history[-1] in (USER,BOT)
    all_words=set()
    partner=set()
    words=[]
    role=None
    for t in history:
        if t>=5:
            words.append(t)
            continue
        if words:
            for i in range(min(4,len(words)+1)):
                try:
                    found=units(codec.decode(words[i:]))
                except UnicodeError:
                    continue
                all_words.update(found)
                if role in (USER,BOT) and role!=history[-1]:
                    partner.update(found)
                break
            words=[]
        role=t
    return all_words,partner


def label(cue,target):
    all_words,partner=cue
    s=units(target)
    question=int("？" in target or "?" in target)
    echo=int(bool(s&partner))
    new=int(bool(s-all_words))
    return question+2*echo+4*new


@dataclass
class Block:
    seq:np.ndarray
    turns:list


def pack(codec,dialogues,n=128,past=48):
    records=[]
    count=Counter()
    freq=np.zeros(B.CODES,np.int64)
    digest=hashlib.sha256()
    for d in dialogues:
        history=[START]
        block=[]
        turns=[]
        def emit():
            if turns:
                seq=np.asarray(history[-past:]+block,dtype=np.int16)
                digest.update(seq.astype("<i2").tobytes())
                digest.update(np.asarray(turns,dtype="<i2").tobytes())
                records.append(Block(seq,turns))
                history.extend(block)
        for role,text in d:
            ids=[USER+role]+codec.encode(text)+[END]
            if len(block)+len(ids)>n:
                emit()
                turns,block=[],[]
            if len(ids)>n:
                history.extend(ids)
                count["oversize"]+=1
                continue
            prefix=history[-past:]+block+ids[:1]
            k=label(cues(codec,prefix),text)
            start=len(prefix)-1
            # (input speaker index, number of Japanese tokens plus EOS, act)
            turns.append((start,len(ids)-1,k))
            block.extend(ids)
            freq[k]+=1
            count["turns"]+=1
            count["labels"]+=len(ids)-1
        emit()
    stats=dict(blocks=len(records),counts=dict(count),prior=freq.tolist(),digest=digest.hexdigest())
    return records,stats


def collate(blocks,mode,device,rng):
    width=max(len(b.seq) for b in blocks)
    stream=np.zeros((len(blocks),width),np.int64)
    starts=[]
    r,t,gold=[],[],[]
    for i,b in enumerate(blocks):
        stream[i,:len(b.seq)]=b.seq
        for start,size,k in b.turns:
            starts.append((i,start))
            r.extend([i]*size)
            t.extend(range(start,start+size))
            gold.append(k)
    x=torch.as_tensor(stream,device=device)
    y=x[:,1:]
    s=torch.tensor(starts,dtype=torch.long,device=device)
    rows=torch.tensor(r,device=device),torch.tensor(t,device=device)
    group=torch.cumsum(x[rows].le(BOT).long(),dim=0)-1
    if mode=="constant":
        gold=[0]*len(gold)
    elif mode=="shuffle":
        rng.shuffle(gold)
    return x[:,:-1],y,rows,(s[:,0],s[:,1]),group,torch.tensor(gold,device=device)


def block_order(n,batch,steps,seed):
    rng=np.random.default_rng(1700000+seed)
    draws=np.concatenate([rng.permutation(n) for _ in range(1+(steps*batch-1)//n)])
    return draws[:steps*batch].reshape(steps,batch)


@torch.inference_mode()
def dev(m,blocks):
    m.eval()
    vals=[]
    rng=random.Random(173907)
    for i in range(0,len(blocks),6):
        x,y,rows,starts,group,target=collate(blocks[i:i+6],"human",m.device,rng)
        a,g=m.components(x,y,rows,starts,group)
        loss=-(a+g).logsumexp(-1).sum()
        code=-a.gather(1,target[:,None]).sum()
        oracle=-g.gather(1,target[:,None]).sum()
        vals.append((len(group),len(a),float(loss),float(code),float(oracle)))
    tokens,turns,bits,code,oracle=np.sum(vals,0).tolist()
    m.train()
    return dict(nats=bits/tokens,predict_code=code/turns,conditional_diagnostic=oracle/tokens)


def fit(a,mode,data,info,valid):
    source,c=load(a.initial)
    torch.manual_seed(1700100+a.seed)
    noise=random.Random(1700200+a.seed)
    m=B.TurnModel(source,mode).to(a.device).train()
    freq=torch.tensor(info["prior"],device=a.device,dtype=torch.float32)
    m.freq.copy_(freq/freq.sum())
    ids=block_order(len(data),a.batch,a.steps,a.seed)
    name=mode+"-s"+str(a.seed)
    report=dict(initial=a.initial.name,name=name,mode=mode,steps=a.steps,batch=a.batch,
                device=a.device,torch=torch.__version__,learn=a.lr,seed=a.seed,params=counts(m),
                data=info,schedule=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),curve=[])
    print(name,counts(m),flush=True)
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr,betas=(.9,.98),weight_decay=.04)
    start=time.perf_counter()
    tokens=turns=positions=padded=0
    cost=code=nt=ns=0.
    for step,group in enumerate(ids):
        examples=[data[i] for i in group]
        batch=collate(examples,mode,a.device,noise)
        loss,action=m.objective(batch)
        update(m,opt,loss,schedule(step,a.steps,min(192,a.steps//10),a.lr))
        n,k=len(batch[4]),len(batch[5])
        cost+=n*float(loss.detach())
        code+=float(action)
        nt+=n
        ns+=k
        tokens+=n
        turns+=k
        positions+=sum(len(b.seq)-1 for b in examples)
        padded+=batch[0].numel()
        if (step+1)%a.log==0 or step+1==a.steps:
            val=dev(m,valid)
            sec=time.perf_counter()-start
            z=dict(step=step+1,tokens=tokens,turns=turns,positions=positions,padded=padded,
                   nats=cost/nt,code=code/ns,dev=val,sec=sec)
            print(name,step+1,round(sec,1),round(cost/nt,5),[round(w,4) for w in val.values()],flush=True)
            report["curve"].append(z)
            (a.out/(name+".json")).write_text(json.dumps(report,indent=2)+"\n")
            nt=ns=cost=code=0.
        if a.snapshot and (step+1)%a.snapshot==0 and step+1<a.steps:
            m.save(a.work/f"{name}-{step+1}.pt",c)
    m.save(a.work/f"{name}.pt",c)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path,default=Path("work/spoken/shift-r1-71-human.pt"))
    p.add_argument("--work",type=Path,default=Path("work/open-bits"))
    p.add_argument("--out",type=Path,default=Path("results/open-bits"))
    p.add_argument("--modes",choices=B.MODES,nargs="+",default=B.MODES)
    p.add_argument("--seed",type=int,default=139)
    p.add_argument("--steps",type=int,default=6144)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--lr",type=float,default=.0008)
    p.add_argument("--log",type=int,default=512)
    p.add_argument("--snapshot",type=int,default=3072)
    p.add_argument("--debug",action="store_true")
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    for d in a.work,a.out:
        d.mkdir(exist_ok=True,parents=True)
    _,c=load(a.initial)
    train=rows("real","train")
    if a.debug:
        from itertools import islice
        train=islice(train,80)
    data,info=pack(c,train)
    valid,_=pack(c,rows("real","dev"))
    valid=random.Random(1700511).sample(valid,24 if a.debug else 96)
    print(info,flush=True)
    for mode in a.modes:
        fit(a,mode,data,info,valid)


if __name__=="__main__":
    main()
