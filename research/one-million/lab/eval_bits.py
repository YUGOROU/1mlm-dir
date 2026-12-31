"""Held-out speakers. Only aggregate numbers are placed in results/.

All texts, token sequences, and participant profiles are excluded from
outputs. Paired numerical outcomes stay local for computing uncertainty.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re

import numpy as np
import torch

from . import open_bits as B, train_bits as T, real_words
from .calibrate_echo import f1,grams
from .corpora import rows
from .decode_spoken import decoded
from .eval_spoken import context_items,prefix
from .net import counts
from .spoken import END

NAMES=("question","reuse","novel")


@dataclass
class Item:
    doc:int
    prompts:list
    reference:str
    other:str
    answer:list
    past:tuple
    sign:int


def items(c,split,maximum=0):
    """Same 4-way negatives as eval_spoken.context_test. Rotated reference
    used only for a null comparison of character bigram similarity."""
    data=[]
    r=random.Random(93074)
    for (pos,who),group in sorted(context_items(c,"real",split).items()):
        for j,(i,h,y) in enumerate(group):
            if not y:
                continue
            choices=r.sample(range(len(group)-1),3)
            histories=[h]+[group[a+(a>=j)][1] for a in choices]
            pp=[prefix(c,d,who) for d in histories]
            if any(q==pp[0] for q in pp[1:]):
                continue
            other=group[(j+1)%len(group)][2]
            cue=T.cues(c,pp[0])
            data.append(Item(i,pp,y,other,c.encode(y)+[END],cue,T.label(cue,y)))
    if maximum:
        r.shuffle(data)
        data=data[:maximum]
    return data


def likelihood(m,data):
    a,g=m.score([(p,t.answer) for t in data for p in t.prompts])
    joint=a+g
    marginal=joint.logsumexp(1)
    nll=-marginal.cpu().numpy().reshape(-1,4)
    prior=a[::4]
    post=joint[::4].log_softmax(-1)
    info=(post.exp()*(post-prior)).sum(-1)
    select=np.arange(len(data))
    best=nll==nll.min(1,keepdims=True)
    hit=best[:,0]/best.sum(1)
    chars=np.asarray([len(t.reference) for t in data])
    tags=np.asarray([t.sign for t in data])
    doc=np.asarray([t.doc for t in data])
    prior_score=-prior.cpu().numpy()[select,tags]
    prior_const=-m.freq.log().cpu().numpy()[tags]
    result=dict(n=len(data),dialogs=len(np.unique(doc)),chars=int(chars.sum()),
                bits_per_char=float(nll[:,0].sum(dtype=np.float64)/math.log(2)/chars.sum()),
                retrieval4=float(hit.mean()),
                advantage_nats=float((nll[:,1:].mean(1)-nll[:,0]).mean()),
                predicted_entropy=float(-(prior*prior.exp()).sum(1).mean()),
                posterior_entropy=float(-(post*post.exp()).sum(1).mean()),
                kl=float(info.mean()))
    if m.mode=="human":
        result.update(weak_nats=float(prior_score.mean()),weak_baseline_nats=float(prior_const.mean()),
                      weak_acc=float((prior.argmax(1).cpu().numpy()==tags).mean()),
                      baseline_acc=float((tags==int(m.freq.argmax())).mean()))
    return result,dict(dialog=doc,nll=nll,hit=hit,chars=chars,information=info.cpu().numpy())


def values(items0):
    return {k:np.asarray([t[k] for t in items0]) for k in items0[0]}


def average(arrays):
    return {k:float(x.mean()) for k,x in arrays.items()}


def quality(text,ref,wrong,cue,known):
    run=grams(text,4)
    pair1=f1(text,ref)
    pair2=f1(text,wrong)
    tag=T.label(cue,text)
    true=T.label(cue,ref)
    w=T.units(text)
    r=T.units(ref)
    unrelated=T.units(wrong)
    overlap=w&r
    old,new=w&cue[1],w-cue[0]
    return dict(valid=bool(text),length=len(text),long=len(text)>=20,
                repeated4=max(run.values(),default=0)>1,
                loop=bool(re.search(r"(.{1,12})\1\1",text)),
                seen=text in known if text else False,identical=text==ref,
                bigram=pair1,other=pair2,contrast=pair1-pair2,content_hit=bool(overlap),
                content_other=bool(w&unrelated),content_hit_new=bool(overlap-cue[0]),
                content_hit_past=bool(overlap&cue[1]),
                novel_content_count=len(new),reuse_count=len(old),same_code=bool(text) and true==tag,
                **{name:bool((tag>>i)&1) for i,name in enumerate(NAMES)})


def responses(m,c,data,known,rule):
    y,z,a=B.generate(m,[t.prompts[0] for t in data],rule=rule)
    text=[decoded(c,row) or "" for row in y]
    stats=[quality(s,t.reference,t.other,t.past,known) for s,t in zip(text,data)]
    nums=values(stats)
    freq=Counter(s for s in text if s)
    matched=np.array([bool(s) and tag==T.label(t.past,s) for s,t,tag in zip(text,data,z)])
    result=dict(average(nums),n=len(data),distinct=len(freq),
                most_common_count=max(freq.values(),default=0))
    if rule!="bayes":
        result.update(symbols={str(k):v for k,v in sorted(Counter(z).items())})
    if rule!="bayes" and m.mode=="human":
        result["follows_prediction"]=float(matched.mean())
    return result,nums


def intervene(m,c,data):
    """All 8 controls, one preselected independent prompt per dialogue.
    Flip a single bit, averaging over all other bit assignments."""
    index={}
    for t in data:
        index.setdefault(t.doc,[]).append(t)
    rand=random.Random(172741)
    sample=[rand.choice(index[i]) for i in sorted(index)]
    pp=[t.prompts[0] for t in sample for _ in range(B.CODES)]
    y,z,_=B.generate(m,pp,"force",forced=list(range(B.CODES))*len(sample))
    text=[decoded(c,row) or "" for row in y]
    observed=np.array([T.label(sample[i//B.CODES].past,s) for i,s in enumerate(text)]).reshape(-1,B.CODES)
    pred=((observed[:,:,None]>>np.arange(3))%2).astype(np.float64)
    goal=(np.arange(B.CODES)[:,None]>>np.arange(3))%2
    effects={}
    arrays={}
    for i,bit in enumerate(NAMES):
        off,on=(pred[:,goal[:,i]==k,:].mean(1) for k in (0,1))
        d=on-off
        effects[bit]=dict(off=float(off[:,i].mean()),on=float(on[:,i].mean()),
                          change={k:float(d[:,j].mean()) for j,k in enumerate(NAMES)})
        arrays[bit]=d
    valid=np.array([bool(s) for s in text]).reshape(-1,B.CODES)
    result=dict(dialogs=len(sample),n=len(text),valid=float(valid.mean()),
                follows=float(((observed==np.arange(B.CODES))&valid).mean()),effects=effects)
    return result,arrays


def delayed(m,c,data,rule):
    sets=[p for i,g,ps,w,l in data for p in ps]
    y,_,_=B.generate(m,sets,rule=rule,limit=56)
    text=[decoded(c,row) or "" for row in y]
    stats=[]
    for i,(_,gap,_,words,_) in enumerate(data):
        for word,u in zip(words,text[3*i:3*i+3]):
            stats.append(dict(valid=bool(u),contains=word in u,
                              matched=word in u and len(u)>=len(word)+4,
                              bare=u.strip("。！？!?、 .")==word))
    arrays={k:z.reshape(-1,3) for k,z in values(stats).items()}
    result=dict(n=len(data),original=average({k:v[:,0] for k,v in arrays.items()}),
                both=average({k:v[:,1:].all(1) for k,v in arrays.items()}))
    return result,arrays


def main():
    p=argparse.ArgumentParser()
    p.add_argument("models",type=Path,nargs="+")
    p.add_argument("--out",type=Path,default=Path("results/bits-test"))
    p.add_argument("--private",type=Path,default=Path("work/bits-paired"))
    p.add_argument("--split",choices=["dev","test"],default="test")
    p.add_argument("--device",default="cpu")
    p.add_argument("--max-count",type=int,default=0)
    p.add_argument("--rules",nargs="+",choices=("map","bayes","balanced"),default=["map","bayes","balanced"])
    p.add_argument("--only",nargs="+",default=["likelihood","generation","intervene","delayed"])
    a=p.parse_args()
    for folder in (a.out,a.private):
        folder.mkdir(exist_ok=True,parents=True)
    known=set(u for d in rows("real","train") for _,u in d)
    speech=real=chars=None
    for path in a.models:
        m,c=B.TurnModel.load(path,a.device)
        if speech is None:
            speech=items(c,a.split,a.max_count)
            if "delayed" in a.only:
                real=real_words.panel(c,a.split,990872)
                if a.max_count:
                    real=real[:a.max_count]
            chars=c.chars
        assert chars==c.chars
        output=dict(model=path.name,mode=m.mode,parameters=counts(m),split=a.split,
                    inference={},reference=average({key:np.array([bool((t.sign>>i)&1) for t in speech])
                                                  for i,key in enumerate(NAMES)}))
        aux={}
        def record(name,res):
            info,arrays=res
            output["inference"][name]=info
            aux.update({name+"_"+k:v for k,v in arrays.items()})
            print(path.name,name,str(info)[:290],flush=True)
            (a.out/(path.stem+".json")).write_text(json.dumps(output,indent=2)+"\n")
            np.savez_compressed(a.private/(path.stem+".npz"),**aux)
        if "likelihood" in a.only:
            record("likelihood",likelihood(m,speech))
        if "intervene" in a.only and m.mode!="constant":
            record("flip",intervene(m,c,speech))
        for rule in a.rules:
            if (m.mode=="constant" and rule!="map") or (rule=="balanced" and m.mode!="human"):
                continue
            if "generation" in a.only:
                record("speech_"+rule,responses(m,c,speech,known,rule))
            if "delayed" in a.only:
                record("delayed_"+rule,delayed(m,c,real,rule))


if __name__=="__main__":
    main()
