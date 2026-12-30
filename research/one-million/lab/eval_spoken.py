"""Context attribution and delayed name use in real and synthetic Japanese."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import random
import re

import numpy as np
import torch

from .corpora import rows
from .train_spoken import load
from .decode_spoken import generate,decoded
from .spoken import START,END,USER,BOT,PAD
from .net import counts


@torch.inference_mode()
def score(model, pairs, batch=16):
    """Sum negative log prob of the suffix only, with no padding on the left."""
    device=next(model.parameters()).device
    result=np.empty(len(pairs))
    ids=sorted(range(len(pairs)),key=lambda i:len(pairs[i][0])+len(pairs[i][1]))
    for off in range(0,len(pairs),batch):
        group=ids[off:off+batch]
        examples=[pairs[i] for i in group]
        z=[x+suffix for x,suffix in examples]
        size=max(map(len,z))
        idx=torch.tensor([r+[PAD]*(size-len(r)) for r in z],device=device)
        if hasattr(model,"suffix_nll"):
            pos=torch.arange(1,idx.size(1),device=device)
            starts=torch.tensor([len(x) for x,y in examples],device=device)
            mask=(pos[None,:]>=starts[:,None])&idx[:,1:].ne(PAD)
            ce=model.suffix_nll(idx[:,:-1],idx[:,1:],mask).cpu().numpy()
        else:
            ce=model(idx[:,:-1],idx[:,1:]).cpu().numpy()
        for i,j in enumerate(group):
            x,y=pairs[j]
            result[j]=ce[i,len(x)-1:len(x)+len(y)-1].sum(dtype=np.float64)
    return result


def prefix(codec,history,speaker,keep=140):
    if hasattr(codec,'prefix'):
        return codec.prefix(history,speaker,keep)
    return (codec.encode_dialog(history)+[USER+speaker])[-keep:]


def context_items(codec,k,split):
    ds=list(rows(k,split))
    bins=defaultdict(list)
    for i,d in enumerate(ds):
        for j in ([4,10,18,26] if k=="real" else [-1]):
            if j>=len(d):
                continue
            bins[j,d[j][0]].append((i,d[:j],d[j][1]))
    return bins


def context_test(model,codec,k,split,max_count):
    rng=random.Random(93074)
    bins=context_items(codec,k,split)
    cases=[]
    for (pos,sp),batch in sorted(bins.items()):
        for j,(i,h,y) in enumerate(batch):
            if not y:
                continue
            choices=rng.sample(range(len(batch)-1),3)
            fakes=[batch[a+(a>=j)][1] for a in choices]
            ctxs=[h]+fakes
            if k=="long":
                ctxs+= [fakes[0][:-1]+[h[-1]]]
            yy=codec.encode(y)+[END]
            pp=[prefix(codec,d,sp) for d in ctxs]
            if any(q==pp[0] for q in pp[1:4]):
                continue
            cases.append((i,len(y),[(x,yy) for x in pp]))
    if max_count:
        rng.shuffle(cases)
        cases=cases[:max_count]
    n=len(cases)
    nll=score(model,[xy for i,nc,sets in cases for xy in sets]).reshape(n,-1)
    characters=np.array([nc for i,nc,xx in cases])
    d_ids=np.array([i for i,nc,xx in cases])
    # Ties receive fractional credit.
    best=nll[:,:4]==nll[:,:4].min(1,keepdims=True)
    hit=best[:,0]/best.sum(1)
    result=dict(n=n,dialogs=len(np.unique(d_ids)),chars=int(characters.sum()),
                bits_per_char=float(nll[:,0].sum()/math.log(2)/characters.sum()),
                advantage_nats=float((nll[:,1:4].mean(1)-nll[:,0]).mean()),
                retrieval4=float(hit.mean()))
    if k=="long":
        result["old_context_advantage_nats"]=float((nll[:,4]-nll[:,0]).mean())
    return result,{k+"_dialog":d_ids,k+"_chars":characters,k+"_nll":nll,k+"_hit":hit}


RUN=re.compile(r"[一-龥々ァ-ヶーＡ-Ｚａ-ｚA-Za-z0-9０-９]{2,}")
KANA="カキクケコサシスセソタチツテトナニヌネノマミムメモラリルレロ"

def delayed_term(d):
    old,final=d[-6][1],d[-1][1]
    recent=[s for _,s in d[-4:-1]]
    choices=[]
    for match in RUN.finditer(old):
        t=match.group()
        for i in range(len(t)-1):
            for j in range(i+2,len(t)+1):
                piece=t[i:j]
                if piece in final and all(piece not in s for s in recent):
                    choices.append(piece)
    return max(choices,key=lambda t:(len(t),-final.index(t))) if choices else None


def delayed_items(codec,split):
    train="\n".join(s for name in ("real","short","long") for d in rows(name,"train") for _,s in d)
    rng=random.Random(2407)
    kana=[a for a in KANA if a in codec.ids]
    def new_word():
        while True:
            t="".join(rng.choices(kana,k=4))
            if t not in train:
                return t
    out=[]
    for i,d in enumerate(rows("long",split)):
        term=delayed_term(d)
        if not term:
            continue
        words=[new_word(),new_word()]
        while words[0]==words[1]:
            words[1]=new_word()
        lead=d[-1][1].split(term,1)[0]
        ctxs=[]
        for s in [term]+words:
            h=[[u,x.replace(term,s)] for u,x in d[:-1]]
            ctxs.append(prefix(codec,h,1))
        # No filtering based on any model prediction. Include only cases
        # where the tested phrase actually survives truncation for all arms.
        if not all(any(c[j:j+len(w)]==w for j in range(len(c)-len(w)+1))
                   for c,w in zip(ctxs,map(codec.encode,[term]+words))):
            continue
        out.append((i,ctxs,term,words,lead))
    return out


def delayed_test(model,codec,split,max_count):
    ds=delayed_items(codec,split)
    if max_count:
        random.Random(991).shuffle(ds)
        ds=ds[:max_count]
    greedy,probes=[],[]
    for _,ctxs,term,words,lead in ds:
        greedy+=ctxs
        for context in ctxs[1:]:
            for val in words:
                probes.append((context+codec.encode(lead),codec.encode(val)))
    p=-score(model,probes).reshape(-1,2,2)
    diffs=np.column_stack((p[:,0,0]-p[:,0,1],p[:,1,1]-p[:,1,0]))
    result=generate(model,greedy)
    outs=[decoded(codec,r) for r in result]
    valid=np.array([v is not None and v!="" for v in outs]).reshape(-1,3)
    hits=np.array([s in (ans or "") for i,(_,_,term,words,_) in enumerate(ds)
                   for s,ans in zip([term]+words,outs[3*i:3*i+3])]).reshape(-1,3)
    exact=np.array([((ans or "").strip("。！？!?、 .") == word) for i,(_,_,term,words,_) in enumerate(ds)
                    for word,ans in zip([term]+words,outs[i*3:i*3+3])]).reshape(-1,3)
    info=dict(n=len(ds),valid_original=float(valid[:,0].mean()),
              recall_original=float(hits[:,0].mean()),bare_repeat=float(exact[:,0].mean()),
              valid_swap=float(valid[:,1:].mean()),recall_swap=float(hits[:,1:].mean()),
              both_swap=float(hits[:,1:].all(1).mean()),
              forced_prefix_both=float((diffs>0).all(1).mean()),
              forced_prefix_margin=float(diffs.mean()))
    return info,dict(delayed_indices=np.array([i for i,*_ in ds]),delayed_diffs=diffs,
                     delayed_valid=valid,delayed_hits=hits,delayed_bare=exact)


def examples(model,codec,path):
    prompts=json.loads(path.read_text())
    contexts=[prefix(codec,[[j%2,x] for j,x in enumerate(p)],1) for p in prompts]
    samples=[dict(inputs=p) for p in prompts]
    for temp in (0.,.8):
        out=generate(model,contexts,temperature=temp,seed=117)
        for z,ids in zip(samples,out):
            r=decoded(codec,ids)
            z[f"temp{temp}"]=r
            if r is None:
                z[f"invalid{temp}"]=ids
    return samples


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("--out",type=Path,default=Path("results/spoken-eval"))
    p.add_argument("--split",choices=("dev","test"),default="test")
    p.add_argument("--max-count",type=int,default=0)
    p.add_argument("--device",default="cpu")
    p.add_argument("--prompts",type=Path,default=Path("notes/chat_prompts.json"))
    p.add_argument("--only",nargs="+",default=["real","short","long","delayed","prompts"])
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for path in a.paths:
        m,c=load(path,a.device)
        report=dict(path=path.name,split=a.split,params=counts(m),torch=torch.__version__)
        all_scores={}
        for key in a.only:
            if key=="prompts":
                report["prompts"]=examples(m,c,a.prompts)
            else:
                if key=="delayed":
                    res,raw=delayed_test(m,c,a.split,a.max_count)
                else:
                    res,raw=context_test(m,c,key,a.split,a.max_count)
                print(path.name,key,res,flush=True)
                report[key]=res
                all_scores.update(raw)
        (a.out/f"{path.stem}.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
        np.savez_compressed(a.out/f"{path.stem}.npz",**all_scores)


if __name__=="__main__":
    main()
