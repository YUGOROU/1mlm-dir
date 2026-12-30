"""Multi-turn tests. The script and goal are never passed to a model."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch

from . import episodes as E
from . import language as L
from . import pairs
from .evaluate import seed_for,decode,parse_output
from .experiment import load
from .net import counts


@dataclass
class Turn:
    name:str
    u:list
    y:list
    text:str


def compact_quotes(rows):
    """Name references in their order of first mention, including distractors."""
    table={}
    for turn in rows:
        new=[]
        for a,s,r,v in turn:
            if v>=L.OPEN:
                table.setdefault(v,L.OPEN+len(table))
                v=table[v]
            new.append((a,s,r,v))
        turn[:]=new
    return {v:f"「{['水音','若竹','青葉','東雲','白鳥','ひばり','夕凪','七色'][v%8]}{v-L.OPEN+1}号」"
            for v in table.values()}


def script(rng,mode="train",gap=0,held=False,canonical=False):
    pool=E.keys(mode)
    s,r=rng.choice(pool)
    if mode=="quote":
        s,r=rng.choice([z for z in pool if z[1]==L.ID["集合場所"]])
    distractors=[z for z in pool if z!=(s,r) and (z[0]==s or z[1]==r)]
    d,f=rng.choice(distractors)
    others=[z for z in distractors if z!=(d,f)]
    vals=[]
    while len(vals)<3:
        v=E.value(rng,r,mode)
        if v not in vals:
            vals.append(v)
    old,new,decoy=vals
    other=E.value(rng,f,mode if mode!="quote" else "train")
    turns=[
        ("set",[(L.SET,s,r,old)]),("other",[(L.SET,d,f,other)]),
        ("update",[(L.SET,s,r,new)]),("maybe",[(L.MAY,s,r,decoy)]),
        ("implicit",[(L.ASK,L.IT,r,L.NONE)]),
        ("wrong",[(L.CHECK,s,r,old)]),
        ("offer",[(L.OFFER,s,r,decoy)]),
        ("first",[(L.FIRST,s,r,L.NONE)]),
        ("clear",[(L.CLEAR,s,r,L.NONE)]),
        ("blank",[(L.ASK,s,r,L.NONE)]),
        ("restart",[(L.SET,s,r,decoy)]),
        ("joint",[(L.ASK,s,r,L.NONE),(L.ASK,d,f,L.NONE)])]
    distract=[]
    for _ in range(gap):
        sub,prop=rng.choice(others)
        act=rng.choice([L.SET,L.MAY,L.SET,L.CLEAR])
        val=L.NONE if act==L.CLEAR else E.value(rng,prop,"train" if mode=="quote" else mode)
        distract.append(("gap",[(act,sub,prop,val)]))
    if gap:
        turns[5:5]=distract+[("delayed",[(L.ASK,s,r,L.NONE)])]
    book=compact_quotes([z for _,z in turns])
    result=[]
    truth=[]
    for kind,u in turns:
        y=E.answer(truth,u)
        text=L.text(u,book) if canonical else pairs.natural_user(rng,u,book,held)
        result.append(Turn(kind,u,y,text))
        truth+=u+y
    return result,book


def new_titles(rng):
    """A fresh local dictionary. Only the user-facing spelling is presented."""
    ds,_=script(rng,mode="novel")
    subjects={}
    values={}
    words={}
    for t in ds:
        for a,s,r,v in t.u:
            if s!=L.IT:
                subjects.setdefault(s,L.BASE_R-8+len(subjects))
            if v in L.V_RANGE:
                values.setdefault(v,L.OPEN+len(values))
    for i in subjects.values():
        event=rng.choice(["衣装合わせ","舟遊び","棚卸し","遠泳大会","鮎の放流会","古本市","朗読の夕べ","夕涼み会"])
        words[i]=f"『{event}{rng.randrange(1000,9999)}』"
    for i in values.values():
        words[i]=f"「{rng.choice(['天藍','螢石','薄墨','一葉','緑風','梓','星屑'])}{rng.randrange(10000,99999)}号」"
    assert len(set(words.values()))==len(words)
    history=[]
    result=[]
    for t in ds:
        u=[(a,subjects.get(s,s),r,values.get(v,v)) for a,s,r,v in t.u]
        y=E.answer(history,u)
        text=pairs.natural_user(rng,u,words)
        result.append(Turn(t.name,u,y,text))
        history+=u+y
    return result,words


def scripts(seed,n,label):
    rng=random.Random(seed_for(seed,"scripts-"+label))
    if label=="titles":
        return [new_titles(rng) for _ in range(n)]
    mode=label if label in ("cross","novel","quote") else "train"
    gap=int(label[3:]) if label.startswith("gap") else 0
    return [script(rng,mode,gap,held=label=="unseen",canonical=label=="canonical")
            for _ in range(n)]


def labels_for_episode(y,book):
    return [[book.get(j,L.LEX[j]) for j in z] for z in y]


def trace_row(i,e,p,book):
    return dict(session=i,step=e.name,user=e.text,truth=labels_for_episode(e.y,book),
                predicted=labels_for_episode(p,book))


def summarize(rows,names):
    v=np.asarray(rows,dtype=np.bool_)   # steps x sessions
    names=np.asarray(names)
    if names.ndim==1:
        names=np.broadcast_to(names[:,None],v.shape)
    assert names.shape==v.shape
    by_stage={name:float(v[names==name].mean()) for name in dict.fromkeys(names.flatten().tolist())}
    all_ok=v.all(0)
    runs=v.cumprod(axis=0).mean(axis=1)
    return dict(n=v.shape[1],turns=v.shape[0],rate=float(v.mean()),all=int(all_ok.sum()),
                session=float(all_ok.mean()),first_error_free=runs.tolist(),steps=by_stage)


@torch.inference_mode()
def structured(model,ds):
    """No queries, predicted histories, or answers are taken from the future."""
    n=len(ds)
    histories=[[] for _ in ds]
    names=[]
    results=[]
    fails=[]
    for j in range(len(ds[0][0])):
        turns=[seq[j] for seq,_ in ds]
        obs=[(histories[i],turn.u) for i,turn in enumerate(turns)]
        pred=decode(model,obs)
        outcomes=[]
        for i,(turn,ids) in enumerate(zip(turns,pred)):
            p=parse_output(model.grammar,ids)
            outcomes.append(p==turn.y)
            histories[i]+=turn.u+p
            if p!=turn.y and len(fails)<8:
                fails.append(trace_row(i,turn,p,ds[i][1]))
        names.append([turn.name for turn in turns])
        results.append(outcomes)
    return {**summarize(results,names),"failures":fails},np.asarray(results,dtype=np.uint8)


@torch.inference_mode()
def openers(model,n,seed):
    """A frame alone, then unconstrained sampling. No subject in input."""
    from .memory import input_tensors,shifted
    h,u=input_tensors([([],[(L.GREET,L.NONE,L.NONE,L.NONE)])],model.grammar,
                      next(model.parameters()).device)
    g=torch.Generator(device=h.device).manual_seed(seed)
    prefix=[(L.HELLO,L.NONE,L.NONE,L.NONE)]
    expected=prefix+[(L.TOPIC,L.BASE_S,L.NONE,L.NONE)]
    targets=torch.tensor([model.grammar.encode(expected,True)],device=h.device)
    pos=4+model.grammar.permutation(True).index(1)
    p=model.prob(model.prepare(h,u),shifted(targets))[0,pos]
    subset=p[L.BASE_S:L.BASE_R]
    m=subset.sum()
    q=subset/m.clamp_min(1e-30)
    entropy=float(-(q*q.clamp_min(1e-30).log()).sum())
    counts=Counter()
    examples=[]
    ok=0
    for k in range(0,n,32):
        size=min(32,n-k)
        decoded=model.generate(h.expand(size,-1,-1),u.expand(size,-1,-1),limit=24,temperature=1.,generator=g)
        for y in decoded.tolist():
            ids=y[:y.index(L.END)+1] if L.END in y else y
            out=parse_output(model.grammar,ids)
            good=(len(out)==2 and out[:1]==prefix and out[1][0]==L.TOPIC and out[1][1] in L.S_RANGE)
            if good:
                counts[L.LEX[out[1][1]]]+=1
            ok+=int(good)
            if len(examples)<10:
                examples.append(dict(ids=ids,text=L.text(out) if good else None))
    return dict(n=n,form=ok/n,subjects=len(counts),counts=dict(counts),examples=examples,
                mass_given_hello_and_act=float(m),entropy_given_hello_and_act=entropy)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("ckpts",nargs="+",type=Path)
    p.add_argument("--out",type=Path,default=Path("results/sessions"))
    p.add_argument("--seed",type=int,default=861099)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--tests",nargs="+",default=["train","cross","novel","quote","gap20"])
    p.add_argument("--methods",nargs="+",default=["base"])
    p.add_argument("--openers",type=int,default=512)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    from .stress import variant
    for ck in a.ckpts:
        for method in a.methods:
            model=variant(load(ck,a.device),method)
            r=dict(seed=a.seed,model=ck.stem,method=method,coefficients=counts(model),sets={})
            bits={}
            for label in a.tests:
                result,mask=structured(model,scripts(a.seed,a.n,label))
                r["sets"][label]=result
                bits[label]=mask
                print(ck.stem,method,label,round(result["rate"],4),round(result["session"],4),flush=True)
            if a.openers:
                r["greeting"]=openers(model,a.openers,a.seed)
            stem=ck.stem+"-"+method
            (a.out/(stem+".json")).write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n")
            np.savez_compressed(a.out/(stem+".npz"),**bits)


if __name__=="__main__":
    main()
