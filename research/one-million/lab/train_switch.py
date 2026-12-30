"""Learn to switch between two stories and test on longer interleavings."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from . import experiences as X,protocol as P,language as L,days as D
from . import train_binding as B
from .joint import Joint,END,talk_prompt
from .train_days import content_hash
from .train_joint import Corpus,stack
from .net import counts,schedule,update

WEIGHTS={
    "intro":(17,11),"reaction":(12,9),"review":(30,9),"single":(9,9),
    "router":(3,16),"summary":(5,4),"change":(4,8),"reject":(4,8),
    "detail":(2,6),"proposal":(2,7),"encode":(4,14),"voice":(4,14),
    "free":(2,20),"chat":(2,10)}
assert sum(z[0] for z in WEIGHTS.values())==100
METHODS=("switch","all")
KEYS=("intro","reaction","review","single")


def stories(lx,rng,kind):
    """One target per conversation; draw data independently of layout."""
    if kind=="single":
        return X.training(lx,rng,rng.choice(("start","emotion","recall")))
    domains=rng.sample(range(4),2)
    used=[]
    base=[]
    end=[]
    for j,d in enumerate(domains):
        while True:
            a,b=X.distinct(rng,d,"fit",2)
            if not any(x in used for x in (a,b)):
                break
        used.extend([a,b])
        acts=X.flow(rng)
        if j==1 and kind=="reaction" and len(acts[:-2])==1+int(P.REPLACE in acts):
            acts.insert(-2,rng.choice([P.TIPS,P.HEAR,P.NEGATIVE,P.POSITIVE]))
        if P.REPLACE not in acts:
            b=a
        script=X.script(lx,rng,d,a,b,acts)
        if j==0 and rng.random()<.20:
            base.extend(script.turns)
            if kind=="review":
                end.extend(script.turns[-2:])
            continue
        if j==1 and kind!="review":
            wanted=[P.MENTION,P.REPLACE] if kind=="intro" else [
                P.NEGATIVE,P.POSITIVE,P.TIPS,P.HEAR,P.APPRECIATE]
            h=rng.choice([k for k,act in enumerate(acts) if act in wanted])
            return base+script.turns[:h+1]
        base.extend(script.turns[:-2])
        end.extend(script.turns[-2:])
    assert kind=="review"
    rng.shuffle(end)
    return base+end[:rng.randint(1,len(end))]


def encode_story(lx,doc,slots):
    book={}
    inverse={}
    history=[]
    for j,z in enumerate(doc):
        domain,act,body=P.read_note(z.code)
        word=lx.decode(body)
        if act in (P.MENTION,P.REPLACE):
            assert word and word not in book
            slot=slots[len(book)]
            book[word]=slot
            inverse[slot]=word
        note=P.note(domain,act,[book[word]] if word else [])
        if j<len(doc)-1:
            history.extend(([],note))
    def replace(text):
        i,j=B.cut(text,word)
        return lx.encode(text[:i])+[book[word]]+lx.encode(text[j:])
    current=act in (P.MENTION,P.REPLACE)
    question=replace(z.user) if current else lx.encode(z.user)
    surface=replace(z.text) if word else lx.encode(z.text)
    assert lx.decode(question,inverse)==z.user and lx.decode(surface,inverse)==z.text
    return (history,question,note+surface+[END]),(z.user,B.cut(z.user,word) if current else None)


def layout(record,method):
    h,u,y=record
    first=P.first_view(h,method)
    prompt=talk_prompt(first+[u],320)
    if method=="all":
        return [(prompt,y)]
    prefix=y[:2]
    other=P.read_again(h,prefix,method)
    focused=talk_prompt(other+[u],320)
    # Keep the input and labels together whenever both visible prefixes agree.
    if focused==prompt:
        return [(prompt,y)]
    return [(prompt,prefix),(focused+prefix,y[2:])]


def batch(data,kind,b,rng,extra,noise,charset,method,digest):
    lx=data.lx
    if kind not in KEYS:
        egs,skips,ptr=B.batch(data,rng,kind,b,digest,extra)
        return egs,ptr
    docs=[stories(lx,rng,kind) for _ in range(b)]
    ready=[encode_story(lx,d,extra.sample(range(L.OPEN,L.VOCAB),4)) for d in docs]
    content_hash(digest,ready)
    egs=[eg for rec,z in ready for eg in layout(rec,method)]
    ptr=[B.altered(z,noise,charset) for rec,z in ready]
    if kind in ("intro","single"):
        ptr.extend((D.build(noise,noise.choice(D.ACTIONS))[-1].user,None) for _ in range(3))
    return egs,ptr


@torch.inference_mode()
def dev(m,va,chars,device):
    m.eval()
    rng,extra,noise=[random.Random(q) for q in (8817,8891,8902)]
    stats={}
    for k in (*KEYS,"summary","encode"):
        egs,_=batch(va,k,12,rng,extra,noise,chars,m.focus,hashlib.sha256())
        stats[k]=float(m.speech(*stack(egs,device)).mean())
    m.speech.train()
    return stats


def fit(a,tr,va,method):
    m=Joint.load(a.initial,a.device)
    assert m.memo and hasattr(m.speech,"boundary") and not hasattr(m.speech,"recurrence")
    m.focus=method
    torch.manual_seed(804000+a.seed)
    rng,extra,noise=[random.Random(q+a.seed) for q in (805000,806000,807000)]
    chars=sorted({c for w in m.lexicon.extra for c in w if c.isalpha()})
    net=m.speech.train()
    name=f"{method}-s{a.seed}"
    warm=min(96,a.steps//10)
    run=dict(initial=a.initial.name,method=method,seed=a.seed,steps=a.steps,lr=a.lr,
             warmup=warm,torch=torch.__version__,device=a.device,weights=WEIGHTS,
             params=counts(m),curve=[])
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.98),weight_decay=.03)
    s,t=hashlib.sha256(),hashlib.sha256()
    n=seen=positions=padded=0
    total=0.
    examples=Counter()
    print(name,counts(m),flush=True)
    t0=time.perf_counter()
    for i in range(a.steps):
        key=rng.choices(list(WEIGHTS),weights=[v[0] for v in WEIGHTS.values()])[0]
        b=WEIGHTS[key][1]
        egs,spans=batch(tr,key,b,rng,extra,noise,chars,method,s)
        content_hash(t,[sum([y for _,y in egs],[]),spans])
        x,y,mask=stack(egs,a.device)
        ce=net(x,y,mask)
        cost=ce.mean()
        if spans:
            v,_=B.span_loss(net,m.lexicon,spans,a.device)
            cost=cost+.15*v
        update(net,opt,cost,schedule(i,a.steps,warm,a.lr))
        total+=float(ce.detach().sum())
        n+=len(ce)
        seen+=len(ce)
        positions+=int(x.ne(0).sum())
        padded+=x.numel()
        examples[key]+=b
        if (i+1)%a.log==0 or i+1==a.steps:
            stats=dev(m,va,chars,a.device)
            row=dict(step=i+1,train=total/n,dev=stats,sec=time.perf_counter()-t0,
                     examples=dict(examples),targets=t.hexdigest(),data=s.hexdigest(),
                     labels=seen,positions=positions,padded=padded)
            print(name,i+1,round(total/n,4),[round(q,4) for q in stats.values()],int(row["sec"]),flush=True)
            run["curve"].append(row)
            (a.out/f"{name}.json").write_text(json.dumps(run,indent=2)+"\n")
            total,n=0.,0
    m.save(a.work/f"{name}.pt")
    return s.hexdigest(),t.hexdigest(),seen


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path,default=Path("work/binding/varspan-s95.pt"))
    p.add_argument("--work",type=Path,default=Path("work/switch"))
    p.add_argument("--out",type=Path,default=Path("results/switch"))
    p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    p.add_argument("--steps",type=int,default=1536)
    p.add_argument("--log",type=int,default=128)
    p.add_argument("--seed",type=int,default=103)
    p.add_argument("--lr",type=float,default=.00048)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    for d in (a.work,a.out):
        d.mkdir(exist_ok=True,parents=True)
    lx=Joint.load(a.initial).lexicon
    tr,va=[Corpus(lx,split) for split in ("train","dev")]
    checks=[fit(a,tr,va,method) for method in a.methods]
    assert len(set(checks))==1,"different prompts or loss labels"


if __name__=="__main__":
    main()
