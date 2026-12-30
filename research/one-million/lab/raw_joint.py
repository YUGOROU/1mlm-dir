"""Real chat transfer and content-free initialization of the small language models."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn

from .corpora import rows
from .decode_spoken import decoded,generate
from .eval_spoken import context_test,delayed_test
from .joint import Joint,BEG,CHAT,USR,BOT,END,PAD
from .net import counts
from .train_spoken import load as load_spoken


class UsingSpeech(nn.Module):
    """Adapt a shared Japanese head to the common score/generate interface."""
    def __init__(self,m):
        super().__init__()
        self.shared=m

    @property
    def core(self):
        return self.shared.core

    @property
    def head(self):
        return self.shared.head

    @property
    def recurrence(self):
        return self.shared.recurrence

    def forward(self,x,y):
        # Shared lexical projection is inactive in the chat channel.
        selected=y.ne(PAD)
        cost=self.shared(x,y,selected)
        return cost.new_zeros(y.shape).masked_scatter(selected,cost)


class Codec:
    def __init__(self,lx):
        self.ids=lx.ids
        self.lx=lx

    def prefix(self,history,speaker,keep):
        visible=[]
        for who,s in history:
            visible+=[USR+who]+self.encode(s)+[END]
        return [BEG,CHAT]+(visible+[USR+speaker])[-keep:]

    def encode(self,s):
        return self.lx.encode(s)

    def decode(self,ids):
        return self.lx.decode(ids)


def read_train(sources):
    return {s for name in sources for d in rows(name,"train") for _,s in d}


def overlap(sources):
    corp={k:read_train((k,)) for k in sources}
    both=corp["short"]|corp["long"]
    all_prior=corp["real"]|both
    test={}
    for k in sources:
        finals=[]
        for d in rows(k,"test"):
            for j in ([4,10,18,26] if k=="real" else [-1]):
                if j<len(d) and d[j][1]:
                    finals.append((d[j][1],d[j-1][1]))
        test[k]={}
        for key,known in [("cc0",both),("human",corp["real"]),("all",all_prior)]:
            test[k][key]=dict(n=len(finals),last=sum(t in known for t,_ in finals),
                              previous=sum(s in known for _,s in finals),
                              chars_last_seen=sum(len(t) for t,_ in finals if t in known),
                              chars=sum(len(t) for t,_ in finals))
    return test


def frame(model,codec,context,n,train,examples=False):
    ids=generate(model,[context]*n,limit=80,temperature=1.,seed=59111)
    raw=[decoded(codec,z) for z in ids]
    valid=[s for s in raw if s]
    worst=sum(bool(re.search(r"(.{2,12})\1\1",s)) for s in valid)
    lengths=[len(s) for s in valid]
    report=dict(prefix=context,n=n,valid=len(valid),unique=len(set(valid)),
                exact_training=sum(s in train for s in valid),triples=worst,
                median_chars=float(np.median(lengths)) if lengths else None,
                long=sum(c>=20 for c in lengths))
    if examples:
        report["first"]=raw[:12]
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",type=Path,nargs="*")
    p.add_argument("--out",type=Path,default=Path("results/raw-joint"))
    p.add_argument("--only",nargs="+",default=["real","short","long","delayed","frame"])
    p.add_argument("--split",default="test")
    p.add_argument("--n",type=int,default=256)
    p.add_argument("--max-count",type=int,default=0)
    p.add_argument("--device",default="cpu")
    p.add_argument("--spoken",action="store_true")
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.audit:
        report=overlap(("real","short","long"))
        print(json.dumps(report),flush=True)
        (a.out/"overlap.json").write_text(json.dumps(report,indent=2)+"\n")
    if "frame" in a.only:
        train=read_train(("short","long"))
        if a.spoken:
            train.update(read_train(("real",)))
    for path in a.paths:
        if a.spoken:
            model,c=load_spoken(path,a.device)
            full=counts(model)
        else:
            m=Joint.load(path,a.device)
            full=counts(m)
            model=UsingSpeech(m.speech).eval()
            c=Codec(m.lexicon)
        report=dict(file=path.name,params=full,split=a.split)
        values={}
        for key in a.only:
            if key=="frame":
                for who,role in (("user",USR),("agent",BOT)):
                    prefix=[BEG,role] if a.spoken else [BEG,CHAT,role]
                    info=frame(model,c,prefix,a.n,train,examples=not a.spoken)
                    report[key+"_"+who]=info
                    print(path.name,key,who,{k:v for k,v in info.items() if k!="first"},flush=True)
            else:
                if key=="delayed":
                    result,arr=delayed_test(model,c,a.split,a.max_count)
                else:
                    result,arr=context_test(model,c,key,a.split,a.max_count)
                print(path.name,key,result,flush=True)
                values.update(arr)
                report[key]=result
            (a.out/(path.stem+".json")).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
        if values:
            np.savez_compressed(a.out/(path.stem+".npz"),**values)


if __name__=="__main__":
    main()
