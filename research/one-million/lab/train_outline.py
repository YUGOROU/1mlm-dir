"""Disjoint views for output breadth and detail, with matched target tokens.

We fit no detailed three-plan examples and never emit a blank in place of
a teacher symbol. A language-model prefix determines where to switch views.
"""
from __future__ import annotations
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from . import train_paragraphs as T,paragraphs as C,protocol as P
from .joint import Joint,END
from .train_joint import Corpus
from .train_days import content_hash
from .net import counts,schedule,update

WEIGHTS={
    "one":(8,5),"two":(22,4),"summary":(21,6),"instruction":(4,14),
    "change":(4,8),"reject":(3,8),"proposal":(8,7),"detail":(2,6),
    "start":(4,12),"emotion":(4,9),"recall":(5,8),"router":(2,16),
    "voice":(4,14),"encode":(4,14),"free":(2,14),"chat":(3,10)}
assert sum(v[0] for v in WEIGHTS.values())==100
MODES=("ordinary","split","rotated")


def separate(c,y):
    assert len(y)>=8 and y[:2]==[P.SEP,33]
    a,b=C.contexts(c,y[:2])
    egs=[(c,y[:2]),(a,y[2:7]),(b,y[7:8])]
    if len(y)>8:
        egs.append((c+y[:8],y[8:]))
    assert sum((z for _,z in egs),[])==y
    return egs


def examples(doc,mode,swap):
    ctx,header,bodies=doc
    steps=T.format_example(*doc,"local")
    if mode=="ordinary":
        return steps
    result=separate(ctx,header)
    if mode=="rotated" and swap:
        assert len(bodies)==2
        # A counterfactual successor on each of the same two page fragments.
        # We do not show the Japanese user a reversed-order consultation.
        right,left=header[3],header[2]
        slots=[right,left]
        result.extend([(P.page_prompt(slots,0),bodies[1][:-1]+[P.NEXT]),
                       (P.page_prompt(slots,1),bodies[0][:-1]+[END])])
    else:
        result.extend(steps[1:])
    return result


def streams(seed):
    return [random.Random(a+seed) for a in (809000,810000,811000,812000)]


def batch(data,gen,key,n,mode,alphabet,digest):
    rng,extra,noise,swap=gen
    if key in ("one","two"):
        rows=[T.make(data.lx,rng,1 if key=="one" else 2) for _ in range(n)]
        content_hash(digest,rows)
        result=[v for doc in rows for v in examples(doc,mode,key=="two" and swap.random()<.5)]
        return result,[]
    examples0,ptr=T.batch(data,rng,extra,noise,alphabet,key,n,"local",digest)
    if key=="summary" and mode!="ordinary":
        examples0=[eg for c,y in examples0 for eg in separate(c,y)]
    return examples0,ptr


@torch.inference_mode()
def assess(m,data,chars,mode,device):
    m.eval()
    out={}
    gen=streams(840133)
    for k in ("one","two","summary","change","encode","recall"):
        egs,_=batch(data,gen,k,5,mode,chars,hashlib.sha256())
        out[k]=float(m.speech(*T.stack(egs,device)).mean())
    m.speech.train()
    return out


def fit(a,tr,va,mode):
    m=Joint.load(a.initial,a.device)
    assert m.layout=="local" and m.memo and m.agenda
    m.layout="local" if mode=="ordinary" else "split"
    torch.manual_seed(808000+a.seed)
    gen=streams(a.seed)
    rng=gen[0]
    chars=sorted({c for term in m.lexicon.extra for c in term if c.isalpha()})
    net=m.speech.train()
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.98),weight_decay=.035)
    warm=min(64,a.steps//10)
    name=mode+f"-s{a.seed}"
    data=hashlib.sha256()
    sequence=hashlib.sha256()
    report=dict(initial=a.initial.name,params=counts(m),mode=mode,steps=a.steps,
                seed=a.seed,lr=a.lr,warm=warm,weights=WEIGHTS,device=a.device,
                torch=torch.__version__,curve=[])
    labels=positions=padded=n=0
    cumulative=0.
    histogram=Counter()
    print(name,counts(m),flush=True)
    start=time.perf_counter()
    for i in range(a.steps):
        k=rng.choices(list(WEIGHTS),weights=[z[0] for z in WEIGHTS.values()])[0]
        b=WEIGHTS[k][1]
        egs,spans=batch(tr,gen,k,b,mode,chars,data)
        content_hash(sequence,[sum((y for _,y in egs),[]),spans])
        val,ce,pos,pad=T.objective(m,egs,spans,a.device)
        update(net,opt,val,schedule(i,a.steps,warm,a.lr))
        labels+=len(ce)
        n+=len(ce)
        cumulative+=float(ce.detach().sum())
        positions+=pos
        padded+=pad
        histogram[k]+=b
        if (i+1)%a.log==0 or i+1==a.steps:
            dev=assess(m,va,chars,mode,a.device)
            sec=time.perf_counter()-start
            row=dict(step=i+1,examples=dict(histogram),labels=labels,train=cumulative/n,
                     positions=positions,padded=padded,targets=sequence.hexdigest(),
                     data=data.hexdigest(),dev=dev,sec=sec)
            report["curve"].append(row)
            (a.out/(name+".json")).write_text(json.dumps(report,indent=2)+"\n")
            print(name,i+1,round(cumulative/n,4),[round(v,4) for v in dev.values()],round(sec),flush=True)
            cumulative=0.
            n=0
    m.save(a.work/(name+".pt"))
    return data.hexdigest(),labels,sequence.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path,default=Path("work/paragraphs/local-s99.pt"))
    p.add_argument("--work",type=Path,default=Path("work/outline"))
    p.add_argument("--out",type=Path,default=Path("results/outline"))
    p.add_argument("--modes",nargs="+",choices=MODES,default=["split","rotated","ordinary"])
    p.add_argument("--device",default="cpu")
    p.add_argument("--steps",type=int,default=768)
    p.add_argument("--seed",type=int,default=113)
    p.add_argument("--log",type=int,default=128)
    p.add_argument("--lr",type=float,default=.00042)
    a=p.parse_args()
    for folder in (a.work,a.out):
        folder.mkdir(exist_ok=True,parents=True)
    lx=Joint.load(a.initial).lexicon
    tr,va=[Corpus(lx,k) for k in ("train","dev")]
    checks={k:fit(a,tr,va,k) for k in a.modes}
    assert len({v[:2] for v in checks.values()})==1
    if "split" in checks and "ordinary" in checks:
        assert checks["split"]==checks["ordinary"]


if __name__=="__main__":
    main()

