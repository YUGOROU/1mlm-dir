"""Identical emitted token supervision, two causal attention layouts.

The long-turn training distribution contains NO three-paragraph answer.
Each target includes normal Japanese and a control stream. The monolithic
arm and the cursor arm get the exact same scored tokens in the same order.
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

from . import days as D, scenes as S, protocol as P, train_binding as B
from .joint import Joint,END,FREE,parser_prompt,talk_prompt
from .net import counts,schedule,update
from .train_joint import Corpus,stack
from .train_days import content_hash

REQUESTS=["案を一つずつ理由と手順まで詳しく説明して。",
          "決まったことを全部、準備の仕方も含めて順番に教えて。",
          "ここまでの提案について、理由も手順もまとめてほしい。",
          "それぞれのやり方まで、順番に詳しくお願い。"]
ALT=["全部やるとしたら、どう進めたらいい？最初から最後まで教えて。",
     "今の案がいい理由と、実際の進め方を一つずつお願いできる？"]
WEIGHTS={"one":(12,4),"two":(30,3),"instruction":(5,16),
         "summary":(10,5),"change":(4,8),"reject":(3,8),"proposal":(4,7),
         "detail":(3,6),"half":(1,12),"start":(4,12),"emotion":(4,9),"recall":(6,9),
         "router":(2,18),"voice":(3,14),"encode":(3,14),"free":(2,14),"chat":(4,10)}
assert sum(v[0] for v in WEIGHTS.values())==100


def explanation(rng,q):
    # All of the underlying steps are known. Their concatenation across
    # three distinct choices is withheld, along with the triple of IDs.
    start=rng.choice(["{}がいいと思うよ。","おすすめは{}だよ。","{}にしよう。"]).format(q.name)
    reason=q.reason+rng.choice(["からね。","よ。"])
    return start+reason+S.explain(rng,q)


def make(lx,rng,n):
    if n not in (1,2):
        raise ValueError("three detailed paragraphs are for transfer only")
    domains=rng.sample(range(3),n)
    actual=[rng.choice(S.IDEAS[k*12:(k+1)*12]) for k in domains]
    history=[D.suggest(rng,D.opening(rng,q),q) for q in actual]
    request=rng.choice(REQUESTS)
    ctx=talk_prompt(D.transcript(lx,history,True)+[lx.encode(request)],320)
    ordered=sorted(actual,key=lambda q:q.domain)
    header=P.outline([q.idx for q in ordered])+[P.EXPAND]
    bodies=[lx.encode(explanation(rng,q))+[P.NEXT if i+1<n else END] for i,q in enumerate(ordered)]
    return ctx,header,bodies


def format_example(ctx,header,bodies,layout):
    if layout=="stream":
        return [(ctx,header+sum(bodies,[]))]
    if layout!="local":
        raise ValueError(layout)
    return [(ctx,header)]+[(P.page_prompt(header[2:5],j),body) for j,body in enumerate(bodies)]


def batch(data,rng,extra,noise,charset,kind,b,layout,signature):
    lx=data.lx
    if kind in ("one","two"):
        docs=[make(lx,rng,1 if kind=="one" else 2) for _ in range(b)]
        content_hash(signature,docs)
        return [eg for doc in docs for eg in format_example(*doc,layout)],[]
    if kind=="instruction":
        egs=[(parser_prompt(lx.encode(rng.choice(REQUESTS))),[FREE,END]) for _ in range(b)]
        content_hash(signature,egs)
        return egs,[(lx.decode(src[2:-1]),None) for src,tgt in egs]
    egs,skips,spans=B.batch(data,rng,kind,b,signature,extra)
    if kind in ("start","summary","change","reject","detail","proposal","half"):
        spans.extend((D.build(noise,noise.choice(D.ACTIONS))[-1].user,None) for _ in range(3))
    if spans:
        spans=[B.altered(z,noise,charset) for z in spans]
    return egs,spans


def objective(m,egs,spans,device):
    x,y,score=stack(egs,device)
    losses=m.speech(x,y,score)
    val=losses.mean()
    if spans:
        v,ok=B.span_loss(m.speech,m.lexicon,spans,device)
        val=val+.12*v
    return val,losses,int(x.ne(0).sum()),x.numel()


@torch.inference_mode()
def dev(m,va,charset,device):
    m.eval()
    rng,extra,noise=[random.Random(k) for k in (1177314,871351,1724)]
    stats={}
    for key in ("one","two","summary","change","recall","encode","chat"):
        examples,spans=batch(va,rng,extra,noise,charset,key,5,m.layout,hashlib.sha256())
        _,loss,_,_=objective(m,examples,spans,device)
        stats[key]=float(loss.mean())
    m.speech.train()
    return stats


def fit(a,tr,va,layout):
    m=Joint.load(a.initial,a.device)
    assert m.agenda and m.memo and hasattr(m.speech,"boundary")
    assert not hasattr(m.speech,"recurrence")
    m.layout=layout
    torch.manual_seed(731000+a.seed)
    rng,extra,noise=[random.Random(j+a.seed) for j in (741000,751000,761000)]
    net=m.speech.train()
    charset=sorted({c for w in m.lexicon.extra for c in w if c.isalpha()})
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.98),weight_decay=.035)
    name=f"{layout}-s{a.seed}"
    warm=min(a.steps//10,80)
    run=dict(initial=a.initial.name,layout=layout,coefficients=counts(m),seed=a.seed,
             lr=a.lr,warmup=warm,steps=a.steps,weights=WEIGHTS,torch=torch.__version__,
             device=a.device,curve=[])
    examples=Counter()
    pos=pad=labels=n=0
    window=0.
    raw=hashlib.sha256()
    tgt=hashlib.sha256()
    start=time.perf_counter()
    print(name,counts(m),flush=True)
    for i in range(a.steps):
        k=rng.choices(list(WEIGHTS),weights=[q[0] for q in WEIGHTS.values()])[0]
        b=WEIGHTS[k][1]
        egs,spans=batch(tr,rng,extra,noise,charset,k,b,layout,raw)
        content_hash(tgt,[sum([v for c,v in egs],[]),spans])
        val,loss,count,padded=objective(m,egs,spans,a.device)
        update(net,opt,val,schedule(i,a.steps,warm,a.lr))
        window+=float(loss.detach().sum())
        n+=len(loss)
        labels+=len(loss)
        pos+=count
        pad+=padded
        examples[k]+=b
        if (i+1)%a.log==0 or i+1==a.steps:
            metrics=dev(m,va,charset,a.device)
            row=dict(step=i+1,train=window/n,dev=metrics,sec=time.perf_counter()-start,
                     examples=dict(examples),positions=pos,padded=pad,labels=labels,
                     data=raw.hexdigest(),targets=tgt.hexdigest())
            print(name,i+1,round(window/n,4),[round(v,4) for v in metrics.values()],
                  round(row["sec"]),flush=True)
            run["curve"].append(row)
            (a.out/f"{name}.json").write_text(json.dumps(run,indent=2)+"\n")
            window,n=0.,0
        if a.save_every and (i+1)%a.save_every==0 and i+1<a.steps:
            m.save(a.work/f"{name}-{i+1}.pt")
    m.save(a.work/f"{name}.pt")
    return raw.hexdigest(),tgt.hexdigest(),labels


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path,default=Path("work/binding/varspan-s95.pt"))
    p.add_argument("--work",type=Path,default=Path("work/paragraphs"))
    p.add_argument("--out",type=Path,default=Path("results/paragraphs"))
    p.add_argument("--layouts",nargs="+",choices=["local","stream"],default=["local","stream"])
    p.add_argument("--steps",type=int,default=2048)
    p.add_argument("--seed",type=int,default=99)
    p.add_argument("--log",type=int,default=128)
    p.add_argument("--save-every",type=int,default=1024)
    p.add_argument("--lr",type=float,default=.00045)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    a.out.mkdir(exist_ok=True,parents=True)
    lx=Joint.load(a.initial).lexicon
    tr,va=[Corpus(lx,split) for split in ("train","dev")]
    checks=[fit(a,tr,va,layout) for layout in a.layouts]
    assert len(set(checks))==1,"mismatched training streams"


if __name__=="__main__":
    main()
