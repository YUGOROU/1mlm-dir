"""Re-encode the *same* personal conversations through self-selected spans.

Only this training script sees the name. Permute the 64 free registers for
each conversation. The action, register use, and text are learned without
vocabulary masks. The extra loss is computed on the current utterance alone.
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
from torch.nn import functional as F

from . import experiences as X, days as D, protocol as P, language as L, binding
from . import train_open as O
from .joint import Joint,END,PAD,talk_prompt
from .net import counts,schedule,update
from .train_days import content_hash
from .train_joint import Corpus
from .corpora import rows


def cut(s,term):
    assert term and term in s
    i=s.index(term)
    return i,i+len(term)


def rewrite(lx,doc,registers):
    """Return the actual model stream and a training-only pointer label."""
    aliases=iter(registers)
    book={}
    history=[]
    for i,z in enumerate(doc):
        d,a,payload=P.read_note(z.code)
        word=lx.decode(payload)
        if word:
            if a in (P.MENTION,P.REPLACE):
                assert word not in book
                book[word]=next(aliases)
            alias=book[word]
            note=P.note(d,a,[alias])
        else:
            note=z.code
        if i<len(doc)-1:
            history.extend(([],note))
    def splice(text):
        lo,hi=cut(text,word)
        return lx.encode(text[:lo])+[book[word]]+lx.encode(text[hi:])
    current=a in (P.MENTION,P.REPLACE)
    prompt=splice(z.user) if current else lx.encode(z.user)
    surface=splice(z.text) if word else lx.encode(z.text)
    inverse={k:w for w,k in book.items()}
    assert len(inverse)==len(book)
    assert lx.decode(prompt,inverse)==z.user and lx.decode(surface,inverse)==z.text
    src=talk_prompt(history+[prompt],320)
    target=note+surface+[END]
    return (src,target),len(note),(z.user,cut(z.user,word) if current else None)


def encode_label(bounds):
    return [0,0] if bounds is None else [bounds[0]+2,bounds[1]+1]


def altered(inp,rng,charset):
    """Only the encoder example is augmented. No test name list is read."""
    text,span=inp
    if span is None or rng.random()>=.65:
        return inp
    a,b=span
    # Vary length, repetitions and orthography with training characters only.
    n=rng.randint(1,16)
    fill="".join(rng.choices(charset,k=n))
    return text[:a]+fill+text[b:],(a,a+n)


def batch(tr,rng,key,b,signature,extra):
    if key not in O.NEW:
        egs,skips=O.batch(tr,rng,True,key,b,signature)
        return egs,skips,[]
    docs=[X.training(tr.lx,rng,key) for _ in range(b)]
    content_hash(signature,[[[z.user,z.text] for z in d] for d in docs])
    out=[rewrite(tr.lx,d,extra.sample(range(L.OPEN,L.VOCAB),2)) for d in docs]
    egs,skips,ptr=zip(*out)
    return list(egs),list(skips),list(ptr)


def span_loss(net,lx,items,device):
    labels=torch.tensor([encode_label(v) for _,v in items],device=device)
    z=binding.logits(net,lx,[text for text,_ in items])
    return F.cross_entropy(z.flatten(0,1),labels.flatten()),z.argmax(-1).eq(labels).all(-1)


@torch.inference_mode()
def diagnostic(m,va,device):
    m.eval()
    rng=random.Random(841789)
    extra=random.Random(24166)
    res={}
    for key in O.NEW+("router","summary","change","chat","voice","encode"):
        egs,skips,spans=batch(va,rng,key,12,hashlib.sha256(),extra)
        _,txt,aux,_,_=O.loss(m.speech,egs,skips,device)
        res[key]=dict(nll=float(txt.mean()),prefix=float(aux.mean()) if len(aux) else None)
        if spans:
            v,ok=span_loss(m.speech,m.lexicon,spans,device)
            res[key].update(boundary=float(v),rate=float(ok.float().mean()))
    m.speech.train()
    return res


def fit(a,tr,va,pool,mode):
    m=Joint.load(a.initial,a.device)
    assert m.agenda and not m.memo and m.context==320 and not hasattr(m.speech,"lexical")
    m.memo=True
    lx=m.lexicon
    torch.manual_seed(613202+a.seed)
    binding.attach(m.speech)
    torch.manual_seed(510000+a.seed)
    rng=random.Random(530000+a.seed)
    extra=random.Random(632300+a.seed)
    syntax=random.Random(775900+a.seed)
    noise=random.Random(674400+a.seed)
    charset=sorted({c for w in lx.extra for c in w if c.isalpha()})
    s,stream=hashlib.sha256(),hashlib.sha256()
    net=m.speech.train()
    name=mode+f"-s{a.seed}"
    print(name,counts(m),len(charset),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.98),weight_decay=.035)
    warm=min(144,a.steps//10)
    run=dict(initial=a.initial.name,method=mode,seed=a.seed,steps=a.steps,lr=a.lr,warmup=warm,
             context=m.context,span_weight=a.weight,weights=O.WEIGHTS,coefficients=counts(m),
             device=a.device,torch=torch.__version__,curve=[])
    pos=pad=target=plans=boundary_pos=correct=nlabels=npos=wn=0
    window=0.
    hist=Counter()
    t0=time.perf_counter()
    for i in range(a.steps):
        k=rng.choices(list(O.WEIGHTS),weights=[v[0] for v in O.WEIGHTS.values()])[0]
        egs,skips,spans=batch(tr,rng,k,O.WEIGHTS[k][1],s,extra)
        content_hash(stream,egs)
        loss,txt,aux,ni,pa=O.loss(net,egs,skips,a.device)
        if spans:
            if k=="start":
                # A negative is an ordinary chat turn where no new private
                # binding has to be made. Initial role labels are unaffected.
                for _ in range(5):
                    negative=syntax.choice(pool) if syntax.random()<.45 else D.build(
                        syntax,syntax.choice(D.ACTIONS))[-1].user
                    spans.append((negative,None))
            if mode=="varspan":
                spans=[altered(t,noise,charset) for t in spans]
            b_loss,exact=span_loss(net,lx,spans,a.device)
            loss=loss+a.weight*b_loss
            correct+=int(exact.sum())
            nlabels+=len(spans)
            npos+=sum(s0 is not None for _,s0 in spans)
            boundary_pos+=sum(len(x)+3 for x,_ in spans)
        update(net,opt,loss,schedule(i,a.steps,warm,a.lr))
        pos+=ni
        pad+=pa
        window+=txt.detach().sum().item()
        target+=len(txt)
        wn+=len(txt)
        plans+=len(aux)
        hist[k]+=len(egs)
        if (i+1)%a.log==0 or i+1==a.steps:
            dev=diagnostic(m,va,a.device)
            tel=time.perf_counter()-t0
            e=dict(step=i+1,dev=dev,train=window/wn,examples=dict(hist),positions=pos,padded=pad,
                   signature=s.hexdigest(),stream=stream.hexdigest(),scored=target,plans=plans,sec=tel,
                   boundary_positions=boundary_pos,boundary_pairs=nlabels,positive=npos,
                   exact_boundary_in_train=correct/max(nlabels,1))
            run["curve"].append(e)
            (a.out/(name+".json")).write_text(json.dumps(run,indent=2)+"\n")
            print(name,i+1,round(window/wn,4),round(correct/max(nlabels,1),4),
                  [round(dev[k]["nll"],4) for k in O.NEW],round(tel),flush=True)
            window,wn=0.,0
        if a.save_every and (i+1)%a.save_every==0:
            m.save(a.work/(name+f"-{i+1}.pt"))
    m.save(a.work/(name+".pt"))
    return s.hexdigest(),stream.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path,default=Path("work/days/agenda-s92.pt"))
    p.add_argument("--work",type=Path,default=Path("work/binding"))
    p.add_argument("--out",type=Path,default=Path("results/binding"))
    p.add_argument("--steps",type=int,default=5120)
    p.add_argument("--seed",type=int,default=95)
    p.add_argument("--modes",nargs="+",choices=["span","varspan"],default=["varspan","span"])
    p.add_argument("--log",type=int,default=256)
    p.add_argument("--save-every",type=int,default=1280)
    p.add_argument("--lr",type=float,default=.00075)
    p.add_argument("--weight",type=float,default=.17)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    a.out.mkdir(exist_ok=True,parents=True)
    init=Joint.load(a.initial)
    tr,va=[Corpus(init.lexicon,split) for split in ("train","dev")]
    pool=[s for k in ("long","short") for d in rows(k,"train") for speaker,s in d if speaker==0 and len(s)<=55]
    checks=[fit(a,tr,va,pool,method) for method in a.modes]
    assert len(set(checks))==1


if __name__=="__main__":
    main()
