"""Private text stays on disk. Only numeric, dialogue-level outcomes are saved."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import torch

from .corpora import rows
from .train_spoken import load
from .eval_spoken import RUN,KANA,score,prefix
from .decode_spoken import generate,decoded
from .net import counts


def fragments(source,answer):
    found=set()
    for m in RUN.finditer(source):
        s=m.group()
        for i in range(len(s)-1):
            for j in range(i+2,min(i+8,len(s))+1):
                w=s[i:j]
                if w in answer:
                    found.add(w)
    return sorted(found,key=lambda w:(-len(w),answer.index(w),w))


def eligible(d):
    for t in range(3,len(d)):
        sp,y=d[t]
        for j in range(t-3,max(-1,t-7),-1):
            who,x=d[j]
            if who==sp:
                continue
            for w in fragments(x,y):
                if any(w in text for _,text in d[j+1:t]):
                    continue
                yield t,j,w


def contains(prompt,word):
    n=len(word)
    return any(prompt[j:j+n]==word for j in range(len(prompt)-n+1))


def panel(c,split,seed):
    train="\n".join(s for name in ("real","short","long") for d in rows(name,"train") for _,s in d)
    kana=[z for z in KANA if z in c.ids]
    r=random.Random(seed)
    def nonce(d):
        while True:
            word="".join(r.choices(kana,k=4))
            if word not in train and all(word not in x for _,x in d):
                return word
    tasks=[]
    for i,d in enumerate(rows("real",split)):
        accepted=[]
        for t,j,word in eligible(d):
            sp,y=d[t]
            u,v=nonce(d),nonce(d)
            while u==v:
                v=nonce(d)
            words=[word,u,v]
            prompts=[prefix(c,[(k,x.replace(word,w)) for k,x in d[:t]],sp) for w in words]
            if all(contains(p,c.encode(w)) for p,w in zip(prompts,words)):
                accepted.append((i,t-j,prompts,words,c.encode(y[:y.index(word)])))
        if accepted:
            tasks.append(r.choice(accepted))
    return tasks


@torch.inference_mode()
def evaluate(model,c,ds):
    free=[]
    forced=[]
    for i,gap,contexts,words,lead in ds:
        free.extend(contexts)
        for context in contexts[1:]:
            for w in words[1:]:
                forced.append((context+lead,c.encode(w)))
    lp=-score(model,forced).reshape(-1,2,2)
    diffs=np.column_stack((lp[:,0,0]-lp[:,0,1],lp[:,1,1]-lp[:,1,0]))
    generated=generate(model,free)
    text=[decoded(c,z) for z in generated]
    counters=[dict(valid=bool(x),contains=w in (x or ""),bare=(x or "").strip("。！？!?、 .")==w,
                   matched=w in (x or "") and len(x or "")>=len(w)+4)
              for j,(_,_,_,words,_) in enumerate(ds) for w,x in zip(words,text[j*3:j*3+3])]
    z={k:np.asarray([int(t[k]) for t in counters],dtype=np.uint8).reshape(-1,3) for k in counters[0]}
    info=dict(n=len(ds),distance=dict(Counter(g for _,g,*rest in ds)),forced_both=float((diffs>0).all(1).mean()),
              forced_margin=float(diffs.mean()),original={k:float(v[:,0].mean()) for k,v in z.items()},
              changed={k:float(v[:,1:].mean()) for k,v in z.items()},
              paired={k:float(v[:,1:].all(1).mean()) for k,v in z.items()},
              median_lead=float(np.median([len(k) for *_,k in ds])))
    z.update(diffs=diffs,dialog=np.asarray([i for i,*rest in ds]))
    return info,z


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+",type=Path)
    p.add_argument("--out",type=Path,default=Path("results/real-words"))
    p.add_argument("--seed",type=int,default=990872)
    p.add_argument("--device",default="cpu")
    p.add_argument("--split",default="test")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    reference=ds=None
    for path in a.paths:
        m,c=load(path,a.device)
        if ds is None:
            ds=panel(c,a.split,a.seed)
            reference=c.chars
        assert c.chars==reference
        info,z=evaluate(m,c,ds)
        print(path.name,info["n"],info["original"]["contains"],info["paired"]["contains"],info["forced_both"],flush=True)
        info.update(seed=a.seed,file=path.name,split=a.split,params=counts(m))
        (a.out/(path.stem+".json")).write_text(json.dumps(info,indent=2)+"\n")
        np.savez_compressed(a.out/(path.stem+".npz"),**z)


if __name__=="__main__":
    main()
