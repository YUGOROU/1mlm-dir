"""Vocabulary transfer by input projection. Training terms only in calibration."""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import language as L
from . import pairs
from . import sessions as D
from .joint import LexicalSharing,Joint,parser_prompt,parse_generated
from .decode_spoken import generate
from .eval_joint import any_voice,free_surface,ordered,atoms
from .evaluate import seed_for
from .net import counts


CHOICES=("none","one","role","typed","subject","value","reverse")


def support():
    rng=random.Random(72100)
    freq=Counter()
    for i in range(8192):
        rows=pairs.plan(rng,1+i%3) if i%2 else pairs.acts(rng,1+i%3)
        for a,s,r,v in rows:
            freq[s]+=1
            freq[v]+=1
    return freq


def construct(freq,method):
    assert method in CHOICES
    roles=torch.zeros((L.OPEN,2),dtype=torch.long)
    for token in (*L.S_RANGE,*range(L.BASE_V,L.OPEN)):
        sub=token in L.S_RANGE
        role=1 if sub else 2
        known=freq.get(token,0)>0
        if method=="none":
            continue
        if method=="one":
            role=1
        if method=="typed" and not sub:
            role+=(token-L.BASE_V)//24
        if not known:
            if method=="subject" and not sub or method=="value" and sub:
                continue
            if method=="reverse":
                role=3-role
        roles[token,0 if known else 1]=role
    assert set(roles[:,1].tolist()).issubset(set(roles[:,0].tolist()))
    return roles


def share(net,method,freq=None):
    if hasattr(net,"lexical"):
        delattr(net,"lexical")
    if method!="none":
        net.lexical=LexicalSharing(construct(freq or support(),method)).to(next(net.parameters()).device)
    return net


def probe_data(seed,n,mode,turns):
    rng=random.Random(seed_for(seed,f"word-{mode}-{turns}"))
    rows=[]
    for i in range(n):
        user=pairs.plan(rng,turns,mode)
        book={}
        # Use session-local identifiers for quotes; there is no lookup by truth.
        table={}
        for j,(a,s,r,v) in enumerate(user):
            if v>=L.OPEN:
                table.setdefault(v,L.OPEN+len(table))
                v=table[v]
                book[v]=f"「小川{v-L.OPEN}号」"
                user[j]=a,s,r,v
        text=pairs.natural_user(rng,user,book)
        acts=pairs.acts(rng,turns)
        # Draw the independent voice prompts from the same evaluation domain.
        if mode!="train":
            from .episodes import keys,value
            for j,(a,_,_,_) in enumerate(acts):
                s,r=rng.choice(keys(mode))
                v=L.NONE if a in L.NOVALUE else value(rng,r,mode)
                acts[j]=a,s,r,v
        rows.append((text,user,acts,pairs.book_for(acts)))
    return rows


@torch.inference_mode()
def score(m,rows):
    contexts=[]
    books=[]
    for text,_,_,_ in rows:
        book={}
        ids=m.lexicon.encode(text,book)
        contexts.append(parser_prompt(ids))
        books.append(book)
    predictions=generate(m.speech,contexts,limit=48)
    surface=free_surface(m,[z[2] for z in rows],[z[3] for z in rows])
    metrics=[]
    mistakes=[]
    for row,ids,voice,bindings in zip(rows,predictions,surface,books):
        x,u,y,b=row
        try:
            z=parse_generated(ids,"user",bindings)
        except ValueError:
            z=[]
        code=z==u
        ok=any_voice(voice,y,b)
        metrics.append((code,bool(z),ok,ordered(voice,atoms(y,b))))
        if not (code and ok) and len(mistakes)<4:
            mistakes.append(dict(raw=x,truth=u,parse=z,voice_input=y,voice=voice))
    arr=np.asarray(metrics,dtype=np.uint8)
    names=["read","valid","speak","atoms"]
    return dict(zip(names,arr.mean(0).tolist())),dict(zip(names,arr.T)),mistakes


def main():
    p=argparse.ArgumentParser()
    p.add_argument("ckpt",type=Path)
    p.add_argument("--out",type=Path,default=Path("results/lex-dev"))
    p.add_argument("--methods",nargs="+",default=CHOICES,choices=CHOICES)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--modes",nargs="+",default=["novel"])
    p.add_argument("--turns",type=int,nargs="+",default=[1,2])
    p.add_argument("--seed",type=int,default=861044)
    a=p.parse_args()
    m=Joint.load(a.ckpt)
    freq=support()
    a.out.mkdir(exist_ok=True,parents=True)
    dest=a.out/a.ckpt.stem
    result=dict(file=a.ckpt.name,n=a.n,seed=a.seed,seen={L.LEX[k]:v for k,v in freq.items()},
                experiments={})
    all_bits={}
    for mode in a.modes:
        for t in a.turns:
            ds=probe_data(a.seed,a.n,mode,t)
            for method in a.methods:
                label=f"{mode}-{t}-{method}"
                share(m.speech,method,freq)
                assert counts(m)["total"]<=1_000_000
                stats,raw,errors=score(m,ds)
                all_bits.update({label+"-"+k:v for k,v in raw.items()})
                print(label,stats,flush=True)
                result["experiments"][label]=dict(summary=stats,errors=errors,params=counts(m))
                dest.with_suffix(".json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    np.savez_compressed(dest.with_suffix(".npz"),**all_bits)


if __name__=="__main__":
    main()
