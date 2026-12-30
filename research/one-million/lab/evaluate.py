"""Exact autoregressive evaluation. Gold is read only by the scorer."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch

from . import language as L
from . import episodes as E
from .memory import input_tensors
from .experiment import batches,load,teacher
from .net import counts


PAIRED=("now","first","inert","distant")
STANDARD=("common","multi","cross","quote","novel","ellipsis","offer","long_context",
          "list8","list16","list_cross")+PAIRED


def seed_for(seed,label):
    return int(hashlib.sha256(f"{seed}|{label}".encode()).hexdigest()[:12],16)


def data(seed,label,n):
    return E.challenge(random.Random(seed_for(seed,label)),label,n)


def truncate(tokens):
    return tokens[:tokens.index(L.END)+1] if L.END in tokens else tokens


def parse_output(g,ids):
    try:
        clauses=g.parse(ids,True)
        if not clauses or not all(c[0] in L.REPLY_ACTS for c in clauses):
            return []
        return clauses
    except ValueError:
        return []


@torch.inference_mode()
def decode(model,observations,batch=32,limit=96,temperature=0.,generator=None):
    groups=defaultdict(list)
    for i,(h,u) in enumerate(observations):
        groups[len(h),len(u)].append(i)
    pred=[None]*len(observations)
    for group in groups.values():
        for start in range(0,len(group),batch):
            batch_ids=group[start:start+batch]
            obs=[observations[k] for k in batch_ids]
            h,u=input_tensors(obs,model.grammar,next(model.parameters()).device)
            gen=model.generate(h,u,limit,temperature,generator)
            for j,row in zip(batch_ids,gen.tolist()):
                pred[j]=truncate(row)
    return pred


def grounded(row,available):
    a,s,r,v=row
    if v>=L.OPEN and v not in available:
        return False
    if L.BASE_V<=v<L.OPEN and r in L.R_RANGE:
        return (v-L.BASE_V)//24==r-L.BASE_R
    return True


def evaluate(model,ds,label,batch=32,rollout=True,verify=False):
    info=teacher(model,ds,batch)
    if not rollout:
        return info,None,[]
    pred=decode(model,[z.observable() for z in ds],batch)
    records=[]
    examples=[]
    exact_by_act=defaultdict(list)
    for i,(e,ids) in enumerate(zip(ds,pred)):
        y=e.target
        p=parse_output(model.grammar,ids)
        valid=bool(p)
        available=set(row[3] for row in e.history+e.user)
        right_roles=valid and all(grounded(c,available) for c in p)
        ok=p==y
        same_n=int(len(y)==len(p))
        match=lambda j,k: j<len(p) and y[j][k]==p[j][k]
        miss=[j for j,c in enumerate(y) if c[0] in (L.UNKNOWN,L.BLANKED)]
        present=[j for j,c in enumerate(y) if c[3] in L.V_RANGE]
        a=Counter(exact=int(ok),n=1,valid=int(valid),grounded=int(right_roles),
                  end=int(L.END in ids),length=same_n,gold_clauses=len(y),
                  clause=sum(int(x==z) for x,z in zip(y,p)),
                  act=sum(match(j,0) for j in range(len(y))),
                  subject=sum(match(j,1) for j in range(len(y))),
                  relation=sum(match(j,2) for j in range(len(y))),
                  value=sum(match(j,3) for j in present),need_value=len(present),
                  unknown=len(miss),
                  asserted_in_unknown=sum(j<len(p) and p[j][3] in L.V_RANGE for j in miss))
        exact_by_act[L.LEX[y[0][0]]].append(ok)
        a["raw_len"]=len(ids)
        records.append(a)
        if not ok and len(examples)<3:
            examples.append(dict(idx=i,history=e.history,user=e.user,gold=y,pred=p,raw=ids))
    sums=sum(records,Counter())
    exact=[z["exact"] for z in records]
    if verify:
        assert abs(mean(exact)-info["em"])<1.e-10, (label,mean(exact),info)
    info.update(dict(free_em=mean(exact),valid=sums["valid"]/len(ds),
                     grounded=sums["grounded"]/len(ds),stop=sums["end"]/len(ds),
                     length=sums["length"]/len(ds),
                     **{k:sums[k]/sums["gold_clauses"] for k in ("clause","act","subject","relation")},
                     value_acc=sums["value"]/max(1,sums["need_value"]),
                     n_values=sums["need_value"],
                     asserted_in_unknown=sums["asserted_in_unknown"],
                     n_unknown=sums["unknown"],
                     actions={k:[int(sum(v)),len(v)] for k,v in exact_by_act.items()}))
    if label in PAIRED:
        info["both"]=mean(int(a and b) for a,b in zip(exact[::2],exact[1::2]))
        info["changed"]=mean(int(a!=b) for a,b in zip(pred[::2],pred[1::2]))
    return info,np.asarray(exact,dtype=np.uint8),examples


def run(args,ckpt,disable=()):
    model=load(ckpt,args.device)
    model.disabled=tuple(disable)
    suffix="-drop-"+"-".join(disable) if disable else ""
    title=ckpt.stem+suffix
    report=dict(cfg=model.cfg.to_dict(),params=counts(model),disabled=model.disabled,
                eval_seed=args.seed,split=args.label,tests={})
    arrays,failures={},{}
    for label in args.tests:
        ds=data(args.seed,label,args.n)
        m,arr,examples=evaluate(model,ds,label,args.batch,not args.fast,verify=args.verify)
        report["tests"][label]=m
        if arr is not None:
            arrays[label]=arr
            failures[label]=examples
        print(title,label,round(m["em"],4),round(m["nats_per_clause"],3),
              round(m.get("free_em",-1),4),m.get("both"),flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/(title+".json")).write_text(json.dumps(report,indent=2)+"\n")
    if arrays:
        np.savez_compressed(args.out/(title+".npz"),**arrays)
        (args.out/(title+".errors.json")).write_text(json.dumps(failures)+"\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--label",default="dev")
    p.add_argument("--tests",nargs="+",choices=STANDARD,default=STANDARD)
    p.add_argument("--n",type=int,default=256)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--fast",action="store_true")
    p.add_argument("--verify",action="store_true")
    p.add_argument("--disable",nargs="+",default=[])
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    for path in a.paths:
        run(a,path,tuple(a.disable))


if __name__=="__main__":
    main()
