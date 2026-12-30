"""Train the 739,817 coefficient Japanese network and package it with a reader.

Inputs for this module are only procedurally generated text and the CC0
synthetic training split. The parser/speaker share all the weights. No test
sets or human conversation are used to fit the tokenizer or the network.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import time

import torch

from . import language as L
from . import pairs,scenes
from .corpora import rows
from .edit import install
from .experiment import load
from .joint import (JapaneseLM,Joint,Lexicon,BASE,V,PAD,BEG,END,USR,BOT,CHAT,FREE,
                    parser_prompt,voice_prompt,talk_prompt)
from .net import counts,schedule,update


def chunks(source):
    """Yield the residual surfaces between dictionary terms."""
    fixed=Lexicon.pattern([L.LEX[i] for i in range(L.BASE_S,L.OPEN)])
    for text in source:
        for part in fixed.split(text):
            if part:
                yield part


def lex_source():
    for k in ("short","long"):
        for d in rows(k,"train"):
            for _,t in d:
                yield t
    rng=random.Random(229)
    for _ in range(9000):
        yield pairs.plan_pair(rng,1,False)[0]
        yield pairs.plan_pair(rng,1,True)[0]
        x,y=scenes.scene_training(rng)
        yield from x
        yield y
        x,y=pairs.social(rng)
        yield x[0]
        yield y


def vocab():
    chars=Counter()
    grams=Counter()
    for chunk in chunks(lex_source()):
        chars.update(chunk)
        for s in re.split("[。！？、!?…「」\\s]",chunk):
            for n in range(2,5):
                grams.update(s[i:i+n] for i in range(len(s)-n+1))
    # Give frequent characters priority, with a small budget for common
    # strings. No complete utterances are tokenized as reply macros.
    extra=[c for c,n in sorted(chars.items(),key=lambda kv:(-kv[1],kv[0])) if c not in L.ID][:1024]
    for term in scenes.NAMES:
        if len(term)<=4 and term not in L.ID and term not in extra:
            extra.append(term)
    for s,f in sorted(grams.items(),key=lambda kv:(-kv[1]*(len(kv[0])-1)**.72,kv[0])):
        if s not in L.ID and s not in extra:
            extra.append(s)
        if len(extra)==V-BASE:
            break
    return Lexicon(extra)


def signature(extra):
    return hashlib.sha256(json.dumps(extra,ensure_ascii=False).encode("utf8")).hexdigest()


def pair(lx,rng,n,reverse=False):
    text,z,book=pairs.plan_pair(rng,n,reverse)
    word=lx.encode(text,book)
    code=L.Grammar().encode(z,reverse)
    if reverse:
        return voice_prompt(code),word+[END]
    return parser_prompt(word),code


def chat(lx,hist,y):
    book={}
    ctx=[lx.encode(t,book) for t in hist]
    return talk_prompt(ctx),lx.encode(y,book)+[END]


def stack(egs,device):
    """The first target is scored at the last position of the prompt."""
    length=max(len(c)+len(y) for c,y in egs)
    x=torch.tensor([a+b+[PAD]*(length-len(a)-len(b)) for a,b in egs],device=device)
    begin=torch.tensor([len(a) for a,b in egs],device=device)
    idx=torch.arange(1,length,device=device)
    mask=x[:,1:].ne(PAD)&(idx[None]>=begin[:,None])
    return x[:,:-1],x[:,1:],mask


class Corpus:
    def __init__(self,lx,split):
        self.lx=lx
        self.all=[]
        self.free=[]
        self.turns=[]
        for k in ("short","long"):
            for d in rows(k,split):
                prev=[]
                seq=[BEG,CHAT]
                book={}
                for who,text in d:
                    ids=lx.encode(text,book)
                    assert lx.decode(ids,book)==text
                    seq+=[BOT if who else USR]+ids+[END]
                    if who:
                        self.turns.append((talk_prompt(prev),ids+[END]))
                    else:
                        self.free.append(ids)
                    prev.append(ids)
                self.all.append((seq[:2],seq[2:]))
        # Bucketing avoids paying for the outliers on every single step.
        def group(data,f):
            g=defaultdict(list)
            for v in data:
                g[f(v)//24].append(v)
            return list(g.values())
        self.pre=group(self.all,lambda v:len(v[1]))
        self.post=group(self.turns,lambda v:len(v[0])+len(v[1]))

    def pooled(self,rng,table,b):
        pool=rng.choices(table,weights=list(map(len,table)))[0]
        return rng.choices(pool,k=b)

    def batch(self,rng,kind,b):
        lx=self.lx
        if kind=="pre":
            return self.pooled(rng,self.pre,b)
        if kind=="chat":
            return self.pooled(rng,self.post,b)
        if kind=="free":
            out=[]
            for _ in range(b):
                a=rng.random()
                if a<.45:
                    x=lx.encode(scenes.scene_training(rng)[0][-1],{})
                elif a<.6:
                    x=lx.encode(pairs.social(rng)[0][0],{})
                else:
                    x=rng.choice(self.free)
                out.append((parser_prompt(x),[FREE,END]))
            return out
        if kind in ("encode","voice"):
            n=rng.choice([1,1,1,1,2,2,3])
            return [pair(lx,rng,n,kind=="voice") for _ in range(b)]
        if kind=="social":
            return [chat(lx,*pairs.social(rng)) for _ in range(b)]
        sub=kind
        if kind=="init":
            sub=rng.choice(["start","half"])
        return [chat(lx,*scenes.scenario(rng,sub)[:2]) for _ in range(b)]


# Relative update frequency and number of examples per update.
WEIGHTS={"encode":(19,22),"voice":(20,20),"free":(8,24),
         "chat":(13,12),"social":(4,24),"single":(6,12),"multi":(5,9),
         "reject":(7,7),"change":(7,7),"detail":(8,6),"init":(3,16)}


def sample_kind(rng):
    return rng.choices(list(WEIGHTS),weights=[z[0] for z in WEIGHTS.values()])[0]


@torch.inference_mode()
def dev(model,ds,stage,device,nb=2):
    model.eval()
    ans={}
    rng=random.Random(3813)
    for k in (["pre"] if stage=="pre" else WEIGHTS):
        loss,n=0.,0
        for _ in range(nb):
            egs=ds.batch(rng,k,10)
            ce=model(*stack(egs,device))
            loss+=ce.sum().item()
            n+=ce.numel()
        ans[k]=loss/n
    model.train()
    return ans


def fit(model,tr,va,stage,a,log_path):
    pre=stage=="pre"
    total=a.pre if pre else a.post
    if not total:
        return {}
    batch=12
    seed=a.seed+339+int(pre)
    rng=random.Random(seed)
    torch.manual_seed(seed)
    net=model.speech
    net.train()
    peak=.002 if pre else a.lr
    warmup=min(320,total//10)
    optimizer=torch.optim.AdamW(net.parameters(),lr=peak,betas=(.9,.98),weight_decay=.04)
    run=dict(stage=stage,seed=a.seed,stream=seed,steps=total,peak=peak,warmup=warmup,
             sampling={"pre":[1,batch]} if pre else WEIGHTS, speech=counts(net),joint=counts(model),
             lex_hash=signature(model.lexicon.extra),records=str(a.records),scale=a.scale,
             modes=[net.mode,model.records.cfg.kind],torch=torch.__version__,device=a.device,
             lex_size=len(model.lexicon.extra),curve=[])
    loss_sum=Counter()
    n_sum=Counter()
    rows_seen=Counter()
    n_true,n_all,n_train=0,0,0
    t0=time.perf_counter()
    for i in range(total):
        k="pre" if pre else sample_kind(rng)
        egs=tr.batch(rng,k,batch if pre else WEIGHTS[k][1])
        x,y,mask=stack(egs,a.device)
        ce=net(x,y,mask)
        lr=schedule(i,total,warmup,peak)
        update(net,optimizer,ce.mean(),lr)
        loss_sum[k]+=ce.detach().sum().item()
        n_sum[k]+=ce.numel()
        rows_seen[k]+=len(egs)
        n_true+=x.ne(PAD).sum().item()
        n_all+=x.numel()
        n_train+=ce.numel()
        if (i+1)%a.log==0 or i+1==total:
            entry=dict(step=i+1,train={k:loss_sum[k]/n_sum[k] for k in n_sum},
                       dev=dev(net,va,stage,a.device),sec=time.perf_counter()-t0,
                       rows=dict(rows_seen),tokens=n_true,padded=n_all,scored=n_train)
            run["curve"].append(entry)
            print(stage,i+1,"dev",{k:round(v,3) for k,v in entry["dev"].items()},
                  "sec",round(entry["sec"]),"pos/s",round(n_all/entry["sec"]),flush=True)
            loss_sum.clear()
            n_sum.clear()
            log_path.write_text(json.dumps(run,indent=2)+"\n")
        if a.save_every and (i+1)%a.save_every==0:
            model.save(a.work/(a.name+f"-{stage}-{i+1}.pt"))
    return run


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pre",type=int,default=1536)
    p.add_argument("--post",type=int,default=11520)
    p.add_argument("--lr",type=float,default=.0017)
    p.add_argument("--seed",type=int,default=81)
    p.add_argument("--name",default="joint81")
    p.add_argument("--mode",default="shift")
    p.add_argument("--scale",type=float,default=1.5)
    p.add_argument("--log",type=int,default=384)
    p.add_argument("--save-every",type=int,default=2304)
    p.add_argument("--work",type=Path,default=Path("work/joint"))
    p.add_argument("--out",type=Path,default=Path("results/joint"))
    p.add_argument("--records",type=Path,default=Path("work/replicate/scan-small-ASRV-ASRV-r1-s15.pt"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--lexicon",type=Path)
    p.add_argument("--vocab-only",action="store_true")
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    a.out.mkdir(exist_ok=True,parents=True)
    lex=vocab() if a.lexicon is None else Lexicon(json.loads(a.lexicon.read_text()))
    (a.work/(a.name+"-vocab.json")).write_text(json.dumps(lex.extra,ensure_ascii=False))
    print("lexicon",signature(lex.extra),flush=True)
    if a.vocab_only:
        return
    reader=install(load(a.records),a.scale)
    torch.manual_seed(a.seed)
    model=Joint(JapaneseLM(mode=a.mode),reader,lex).to(a.device)
    print("coefficients",counts(model),flush=True)
    tr,va=Corpus(lex,"train"),Corpus(lex,"dev")
    print("train",len(tr.all),len(tr.turns),"dev",len(va.all),len(va.turns),flush=True)
    for stage in ("pre","post"):
        fit(model,tr,va,stage,a,a.out/(a.name+"-"+stage+".json"))
        model.save(a.work/(a.name+"-"+stage+".pt"))


if __name__=="__main__":
    main()
