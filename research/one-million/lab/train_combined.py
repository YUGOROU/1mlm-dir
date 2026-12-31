"""A single budget for records, short dialogue, news and longer generations.

Training sees natively worded prompts and the desired next-token sequence.
At test time no training module, judge, dictionary of advice or topic
inventory is consulted to choose the answer. See joint.reply_batch.
"""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import time

import torch

from . import days as D, experiences as X, habits as H, language as L, protocol as P
from . import train_binding as B, train_switch as W, train_variety as V
from . import train_outline as O, train_paragraphs as T, train_revision as R
from . import friendly as F, stories as S, wording, utterances
from .joint import Joint, END, FREE, PAD, talk_prompt, parser_prompt
from .train_joint import Corpus, stack
from .train_days import content_hash
from .train_habits import fingerprint
from .net import counts, schedule, update


# Relative sampling mass, batch size. Rows are bucketed by typical length.
WEIGHTS={
    "story.tell":(6,12),"story.react":(4,9),"story.shift":(5,7),
    "story.support":(2,6),"story.recap":(5,5),"story.hear":(2,6),"story.thanks":(1,6),
    "habit.first":(6,12),"habit.concern":(6,9),"habit.hear":(2,8),
    "habit.ask":(4,7),"habit.other":(4,6),"habit.recap":(3,5),"habit.thanks":(1,5),
    "name.start":(4,13),"name.emotion":(3,10),"name.recall":(2,8),
    "name.intro":(3,10),"name.reaction":(2,8),"name.review":(5,8),
    "day.initial":(4,10),"day.reject":(4,9),"day.change":(3,8),"day.flow":(2,6),
    "day.detail":(1,6),"day.proposal":(2,7),"day.start":(1,14),"day.half":(1,11),
    "day.multi":(2,10),"day.summary":(4,6),
    "long.one":(2,5),"long.two":(5,4),
    "voice":(5,16),"encode":(5,16),"parse":(5,14),"chat":(5,10),"social":(1,14),
    "free":(2,18),"route":(8,17)}
assert sum(w for w,b in WEIGHTS.values())==132
FAMILIES=tuple(s for s in WEIGHTS if "." in s)
DEV=("story.tell","story.react","story.shift","story.recap","habit.first","habit.concern",
     "habit.other","name.review","name.start","day.initial","day.reject","day.summary",
     "long.two","parse","encode","voice","chat")


def record_views(history,query,gold,fixed=False):
    """Use the exact same two views as at inference. No future action read."""
    first=P.first_view(P.history_view(history,"reopen"),"switch")
    prompt=talk_prompt(first+[query],320)
    prefix=gold[:2]
    rest=P.after_header(history,prefix,"reopen","switch")
    other=talk_prompt(rest+[query],320)
    if not fixed and prompt==other:
        return [(prompt,gold)]
    return [(prompt,prefix),(other+prefix,gold[2:])]


def alternatives(rng,key):
    return rng.choices(list(key),weights=[z[0] for z in key.values()])[0]


class Source:
    def __init__(self,corpus,seed):
        self.corpus=corpus
        self.lx=corpus.lx
        self.pick,self.rng,self.style,self.slots,self.noise,self.extra=[
            random.Random(base+seed) for base in range(1520000,1526000,1000)]
        self.chars=sorted({c for t in self.lx.extra for c in t if c.isalpha()})
        self.known=set()
        self.history=hashlib.sha256()

    def mark(self,text):
        self.known.add(fingerprint(text))

    def day(self,k):
        rng,r=self.rng,self.style
        doc=D.build(rng,k)
        z=doc[-1]
        if k=="initial" and r.random()<.72:
            fields=P.parse(z.code)
            doc[-1]=replace(z,user=utterances.request(r,fields["domain"],fields["a"],fields["b"]))
        elif k in ("summary","detail","reject") and r.random()<.48:
            words=dict(summary=F.SHORT,detail=F.DETAIL,reject=F.OTHER)[k]
            doc[-1]=replace(z,user=F.sentence(r,words))
        if k in R.LOCAL:
            doc=R.distractors(self.extra,doc)+doc
        final=doc[-1]
        return doc,final.user

    def word(self,k):
        d=(W.stories(self.lx,self.rng,k) if k in W.KEYS
           else X.training(self.lx,self.rng,k))
        if self.style.random()<.57:
            d[-1]=replace(d[-1],user=V.name_text(self.lx,d[-1],self.style))
        return d

    def variation(self,span,kind,routing=False):
        s,z=span
        g=self.noise
        if z is None:
            return span
        i,j=z
        if kind=="story":
            if g.random()>.29:
                return span
            # The final predicate remains grammatical, the preceding
            # arbitrary argument becomes unpredictable.
            mid=g.randint(1,11)
            fill="".join(g.choices(self.chars,k=mid))+s[max(i,j-4):j]
            return s[:i]+fill+s[j:],(i,i+len(fill))
        if routing and g.random()>.5:
            return span
        return B.altered(span,g,self.chars)

    def make(self,key,route=False):
        lx=self.lx
        family,k=key.split(".")
        g=self.rng
        ptr=None
        if family=="long":
            n=1 if k=="one" else 2
            ctx,header,bodies=T.make(lx,g,n)
            # The request is the final framed user turn, before END and BOT.
            point=max(j for j,t in enumerate(ctx) if t==3)
            u=lx.decode(ctx[point+1:-2])
            if self.style.random()<.56:
                u=F.sentence(self.style,F.LONG)
                ctx=ctx[:point+1]+lx.encode(u)+[END,4]
            egs=O.examples((ctx,header,bodies),"rotated",n==2 and self.extra.random()<.5)
        elif family=="day":
            doc,u=self.day(k)
            h=D.transcript(lx,doc[:-1],True)
            z=doc[-1]
            y=z.code+lx.encode(z.text)+[END]
            x=lx.encode(u)
            if k=="summary":
                egs=O.separate(talk_prompt(h+[x],320),y)
            else:
                egs=record_views(h,x,y,fixed=k=="reject")
        elif family=="name":
            doc=self.word(k)
            item,ptr=W.encode_story(lx,doc,self.slots.sample(range(L.OPEN,L.VOCAB),4))
            u=ptr[0]
            egs=record_views(*item)
        elif family=="habit":
            doc=H.conversation(g,k)
            if self.style.random()<.44:
                doc=F.reword_habit(self.style,doc)
            eg,_,ptr=H.encode(lx,doc,self.slots.randrange(L.OPEN,L.VOCAB),True)
            u=ptr[0]
            egs=[eg]
        elif family=="story":
            doc=S.conversation(g,k)
            eg,ptr=S.encode(lx,doc,self.slots.randrange(L.OPEN,L.VOCAB))
            u=ptr[0]
            egs=[eg]
        else:
            raise ValueError(family)
        self.mark(u)
        ptr=self.variation(ptr or (u,None),family,route)
        self.mark(ptr[0])
        if route:
            egs=[(parser_prompt(lx.encode(ptr[0],{})),[FREE,END])]
        return egs,ptr

    def batch(self,key,n):
        egs=[]
        spans=[]
        if key in FAMILIES or key=="route":
            for _ in range(n):
                k=self.rng.choice(FAMILIES) if key=="route" else key
                part,pointer=self.make(k,key=="route")
                egs.extend(part)
                spans.append(pointer)
        elif key=="parse":
            k=self.rng.choice((0,1,1,1,1,1,1,1,2,2,3))
            for j in range(n):
                if k==0:
                    s=wording.negative(self.rng)
                    x,y=self.lx.encode(s,{}),[FREE,END]
                    spans.append((s,None))
                else:
                    s,x,y=wording.example(self.lx,self.rng,self.style,k,True)
                self.mark(s)
                egs.append((parser_prompt(x),y))
        else:
            egs=self.corpus.batch(self.rng,key,n)
        if key in ("story.tell","habit.first","name.start","name.intro"):
            for j in range(4):
                negative=wording.negative(self.extra) if j%2 else D.build(self.extra,self.extra.choice(D.ACTIONS))[-1].user
                spans.append((negative,None))
                self.mark(negative)
        content_hash(self.history,[key,egs,spans])
        return egs,spans


def objective(m,key,egs,spans,device):
    x,y,mask=stack(egs,device)
    ce=m.speech(x,y,mask)
    if key in ("day.reject","habit.other"):
        # Day rejections are split after the first two tokens. The third
        # remaining label is the proposal. Habit turns have one full prefix.
        at=3 if key=="day.reject" else 5
        target=mask.long().cumsum(1)[mask].eq(at)
        coeff=1.+7.*target
        value=(ce*coeff).sum()/coeff.sum()
        assert int(target.sum())==len(spans)
    else:
        value=ce.mean()
    correct=None
    if spans:
        aux,success=B.span_loss(m.speech,m.lexicon,spans,device)
        value=value+.15*aux
        correct=float(success.float().mean())
    return value,ce,correct,int(x.ne(PAD).sum()),x.numel()


@torch.inference_mode()
def dev(m,data,device):
    m.eval()
    stream=Source(data,849271)
    result={}
    for k in DEV:
        egs,spans=stream.batch(k,6)
        _,ce,p,_,_=objective(m,k,egs,spans,device)
        result[k]=dict(ce=float(ce.mean()),bounds=p)
    m.speech.train()
    return result


def fit(a):
    m=Joint.load(a.initial,a.device)
    assert m.layout=="split" and m.memo and m.agenda and hasattr(m.speech,"boundary")
    assert not hasattr(m.speech,"lexical") and not hasattr(m.speech,"recurrence")
    m.habits=True
    m.stories=True
    m.view="reopen"
    m.focus="switch"
    torch.manual_seed(1530000+a.seed)
    data=Source(Corpus(m.lexicon,"train"),a.seed)
    valid=Corpus(m.lexicon,"dev")
    net=m.speech.train()
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.98),weight_decay=.035)
    warm=min(280,a.steps//10)
    name=f"combined-s{a.seed}"
    report=dict(initial=a.initial.name,params=counts(m),seed=a.seed,lr=a.lr,steps=a.steps,
                warm=warm,weights=WEIGHTS,torch=torch.__version__,device=a.device,curve=[])
    print(name,counts(m),flush=True)
    seen=Counter()
    tokens=padded=labels=spans=total=0
    loss=0.
    start=time.perf_counter()
    for i in range(a.steps):
        k=alternatives(data.pick,WEIGHTS)
        n=WEIGHTS[k][1]
        egs,ptr=data.batch(k,n)
        value,ce,_,pos,pad=objective(m,k,egs,ptr,a.device)
        update(net,opt,value,schedule(i,a.steps,warm,a.lr))
        seen[k]+=n
        tokens+=pos
        padded+=pad
        labels+=len(ce)
        spans+=len(ptr)
        total+=len(ce)
        loss+=float(ce.sum().detach())
        if (i+1)%a.log==0 or i+1==a.steps:
            z=dev(m,valid,a.device)
            t=time.perf_counter()-start
            entry=dict(step=i+1,examples=dict(seen),labels=labels,positions=tokens,padded=padded,
                       spans=spans,distinct_inputs=len(data.known),train=loss/total,
                       stream=data.history.hexdigest(),dev=z,sec=t)
            report["curve"].append(entry)
            (a.out/(name+".json")).write_text(json.dumps(report,indent=2)+"\n")
            print(name,i+1,round(t),round(loss/total,3),[round(v["ce"],3) for v in z.values()],flush=True)
            total,loss=0,0.
        if (a.save_every and (i+1)%a.save_every==0) or i+1==a.steps:
            label=name if i+1==a.steps else name+"-"+str(i+1)
            m.save(a.work/(label+".pt"))
            (a.work/(label+".input.sha256")).write_text("\n".join(sorted(data.known))+"\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path,default=Path("work/outline/rotated-s113.pt"))
    p.add_argument("--work",type=Path,default=Path("work/combined"))
    p.add_argument("--out",type=Path,default=Path("results/combined"))
    p.add_argument("--seed",type=int,default=127)
    p.add_argument("--lr",type=float,default=.0007)
    p.add_argument("--steps",type=int,default=12288)
    p.add_argument("--log",type=int,default=512)
    p.add_argument("--save-every",type=int,default=3072)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    for path in (a.work,a.out):
        path.mkdir(exist_ok=True,parents=True)
    fit(a)


if __name__=="__main__":
    main()
