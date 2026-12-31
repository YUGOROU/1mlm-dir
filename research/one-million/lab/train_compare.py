"""Match the data, exact label count and compute across language choices.

The ordinary trial uses varspan-s95 for each language. --combined starts
from the mixed model instead, with more replay of its other speaking tasks.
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
from . import comparison_code as C,comparing as Q,language as L,train_combined as T
from . import compare_views as V
from .joint import Joint,END,FREE,parser_prompt
from .net import counts,schedule,update
from .train_days import content_hash
from .train_joint import Corpus

SPECIAL={"add":(30,12),"choose":(22,8),"revise":(12,7),"review":(9,6),"routing":(9,16)}
REPLAY={"name.start":(2,10),"name.recall":(2,8),"day.initial":(2,10),
        "day.change":(2,8),"voice":(3,14),"encode":(3,14),"free":(2,16),"chat":(2,10)}
assert sum(x for x,n in (SPECIAL|REPLAY).values())==100


def training_weights(combined):
    return SPECIAL|(T.WEIGHTS if combined else REPLAY)


class Source:
    def __init__(self,ds,seed,language,view="serial"):
        self.shared=T.Source(ds,seed+10900)
        self.language=language
        self.view=view
        self.pick,self.teacher,self.registers,self.noise=[random.Random(j+seed)
                                                        for j in (1630000,1631000,1632000,1633000)]
        self.examples=hashlib.sha256()
        self.targets=hashlib.sha256()

    def batch(self,key,n):
        if key not in SPECIAL:
            z=self.shared.batch(key,n)
            content_hash(self.examples,[key,z])
            return z
        egs=[]
        ptrs=[]
        for j in range(n):
            task=self.teacher.choice(Q.ACTS) if key=="routing" else key
            doc=Q.training(self.teacher,task)
            order=self.registers.sample(range(L.OPEN,L.VOCAB),2)
            (c,y),ptr=Q.encode(self.shared.lx,doc,order,self.language)
            record=doc[-1]
            self.shared.mark(record.user)
            text,bound=ptr
            if key=="routing":
                # Use a regular lexicon, exactly as on the first pass at runtime.
                example=parser_prompt(self.shared.lx.encode(text,{})),[FREE,END]
            else:
                example=c,y
            ptr=self.shared.variation(ptr,"compare",key=="routing")
            self.shared.mark(ptr[0])
            content_hash(self.examples,[[z.user,z.response,z.intent,z.offer.__dict__] for z in doc])
            content_hash(self.targets,[y[7:],ptr,order])
            egs.extend([example] if key=="routing" else V.pieces(example,self.view))
            ptrs.append(ptr)
        return egs,ptrs


@torch.inference_mode()
def dev(m,va,device):
    m.eval()
    data=Source(va,849832,m.comparison,m.compare_view)
    results={}
    for key in (*SPECIAL,"voice","day.initial","name.start"):
        egs,p=data.batch(key,8)
        _,ce,score,_,_=T.objective(m,key,egs,p,device)
        results[key]=dict(ce=float(ce.mean()),bound=score)
    m.speech.train()
    return results


def fit(a,language,tr,va,view):
    C.Scheme.parse(language)
    m=Joint.load(a.initial,a.device)
    assert m.agenda and m.memo and not m.comparison
    assert m.stories==a.combined and hasattr(m.speech,"boundary")
    assert not hasattr(m.speech,"recurrence") and not hasattr(m.speech,"lexical")
    m.comparison=language
    m.compare_view=view
    torch.manual_seed(1629000+a.seed)
    stream=Source(tr,a.seed,language,view)
    net=m.speech.train()
    weights=training_weights(a.combined)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.98),weight_decay=.035)
    warm=min(130,a.steps//9)
    name=("union" if a.combined else "compare")+"-"+language+f"-s{a.seed}"
    if view!="serial":
        name+="-"+view
    stats=dict(initial=a.initial.name,language=language,view=view,combined=a.combined,seed=a.seed,
               steps=a.steps,lr=a.lr,warm=warm,torch=torch.__version__,device=a.device,
               params=counts(m),weights=weights,curve=[])
    count=Counter()
    labels=padded=spans=positions=total=0
    loss=0.
    start=time.perf_counter()
    print(name,counts(m),flush=True)
    for i in range(a.steps):
        key=T.alternatives(stream.pick,weights)
        n=weights[key][1]
        egs,ptrs=stream.batch(key,n)
        val,ce,_,pos,pad=T.objective(m,key,egs,ptrs,a.device)
        update(net,opt,val,schedule(i,a.steps,warm,a.lr))
        count[key]+=n
        positions+=pos
        padded+=pad
        spans+=len(ptrs)
        labels+=len(ce)
        total+=len(ce)
        loss+=float(ce.detach().sum())
        if (i+1)%a.log==0 or i+1==a.steps:
            tests=dev(m,va,a.device)
            sec=time.perf_counter()-start
            row=dict(step=i+1,sec=sec,examples=dict(count),labels=labels,train=loss/total,
                     positions=positions,padded=padded,spans=spans,dev=tests,
                     material=stream.examples.hexdigest(),targets=stream.targets.hexdigest(),
                     distinct=len(stream.shared.known))
            print(name,i+1,round(sec),round(loss/total,4),[round(z["ce"],3) for z in tests.values()],flush=True)
            stats["curve"].append(row)
            (a.out/(name+".json")).write_text(json.dumps(stats,indent=2)+"\n")
            loss,total=0.,0
        if a.save_every and (i+1)%a.save_every==0 and (i+1)<a.steps:
            m.save(a.work/f"{name}-{i+1}.pt")
    m.save(a.work/(name+".pt"))
    (a.work/(name+".input.sha256")).write_text("\n".join(sorted(stream.shared.known))+"\n")
    return stream.examples.hexdigest(),stream.targets.hexdigest(),positions,padded,labels,spans


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path)
    p.add_argument("--work",type=Path,default=Path("work/compare"))
    p.add_argument("--out",type=Path,default=Path("results/compare"))
    p.add_argument("--languages",nargs="+",default=[C.HAND])
    p.add_argument("--views",nargs="+",choices=V.MODES,default=["serial"])
    p.add_argument("--seed",type=int,default=131)
    p.add_argument("--lr",type=float)
    p.add_argument("--steps",type=int,default=3072)
    p.add_argument("--log",type=int,default=256)
    p.add_argument("--save-every",type=int,default=1536)
    p.add_argument("--combined",action="store_true")
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    if a.initial is None:
        a.initial=Path("work/combined/combined-s127.pt" if a.combined else "work/binding/varspan-s95.pt")
    if a.lr is None:
        a.lr=.00048 if a.combined else .00068
    lx=Joint.load(a.initial).lexicon
    tr,va=[Corpus(lx,k) for k in ("train","dev")]
    for path in (a.work,a.out):
        path.mkdir(exist_ok=True,parents=True)
    same_examples=set()
    for view in dict.fromkeys(a.views):
        stats=[fit(a,s,tr,va,view) for s in dict.fromkeys(a.languages)]
        assert len(set(stats))==1,"underlying data, order or positions differed across schemes"
        same_examples.update((x,y,labels,spans) for x,y,_,_,labels,spans in stats)
    assert len(same_examples)==1,"underlying data, order or labels differed across views"


if __name__=="__main__":
    main()
