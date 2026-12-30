"""Can the v0.2 topic intervention transfer to other lexical roles?

Only check single-slot, unmodified verb sentences here. All role projections
are estimated before any label, holdout file, or compatibility table is read.
"""
from __future__ import annotations
from collections import defaultdict
import argparse
from pathlib import Path
import json
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from m1_japanese_lm.lang.vocabulary import TOKEN_TO_ID as ID,ID_TO_TOKEN
from m1_japanese_lm.data.holdout import HoldoutSplit
from .audit import load_model,last_logp,read_samples
from .wsp import SMOKE_SHA

NAMES={"time":"@time","location":"@loc","goal":"@goal","partner":"@with",
       "object":"@obj","verb_adverb":"@adv","pred":"@topic"}


def estimate(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SMOKE_SHA
    stream=np.fromfile(path,dtype="<i4")
    ends=(stream==ID["@end"]).astype(np.int32).cumsum()
    terminals=np.flatnonzero(stream==ID["@end"])-1
    refs={}
    for family,mark in NAMES.items():
        i=np.flatnonzero(stream==ID[mark])
        # Skip the optional adjective, keeping the actual role filler.
        is_adj=np.asarray([ID_TO_TOKEN[j].startswith("a:") for j in range(len(ID))])
        x=stream[i+1+is_adj[stream[i+1]].astype(int)]
        y=stream[terminals[ends[i]]]
        allow=np.array([ID_TO_TOKEN[j].startswith("a:" if family=="pred" else "v:") for j in range(len(ID))])
        freq=np.zeros((len(ID),len(ID)),np.int64)
        take=allow[y]
        np.add.at(freq,(x[take],y[take]),1)
        # Similarity in observed context sets. Keep even context-specific singletons.
        bind=np.flatnonzero(freq.sum(1))
        co=(freq[bind]>0).astype(float)
        both=co@co.T
        jac=both/(co.sum(1)[:,None]+co.sum(1)[None]-both)
        refs[family]=(bind,jac,freq)
    return refs


class Projection(nn.Module):
    """Single module with every role compiled, including dense zero rows."""
    def __init__(self,base,refs,minimum=1,only=None):
        super().__init__()
        self.base=base
        w=base.embed.weight.detach()
        d=torch.zeros((len(refs)+1,*w.shape),dtype=w.dtype)
        roles=torch.zeros(len(ID),dtype=torch.long)
        for j,(family,(ix,jac,_)) in enumerate(refs.items(),1):
            if only is not None and family not in only:
                continue
            same=(jac>=.5).astype(float)
            small=same.sum(1)<minimum
            same[small]=np.eye(len(ix))[small]
            mat=torch.tensor(same/same.sum(1)[:,None],dtype=w.dtype)
            d[j,ix]=mat@w[ix]-w[ix]
            roles[ID[NAMES[family]]]=j
        self.delta=nn.Parameter(d,requires_grad=False)
        self.register_buffer("roles",roles)
        self.n=sum(t.numel() for t in self.parameters())+sum(t.numel() for t in self.buffers())
        assert self.n<=1_000_000

    def forward(self,idx):
        role=F.pad(self.roles[idx[:,:-1]],(1,0))
        x=self.base.embed(idx)+self.delta[role,idx]
        for layer in self.base.prelude:
            x=layer(x,self.base.rope)
        for i in range(self.base.config.iterations):
            x=x+self.base.iter_embed[i]
            for layer in self.base.recurrent:
                x=layer(x,self.base.rope)
        for layer in self.base.coda:
            x=layer(x,self.base.rope)
        return F.linear(self.base.final_norm(x),self.base.embed.weight),None


def panel(family,split):
    """Exact unconstrained sampler law conditional on a simple prefix."""
    from m1_japanese_lm.lang.lexicon import (
        VERB_SLOTS,SLOT_FILLERS,VERB_OBJECT_FILLERS,TIME_ORIENTATION,ADVERBS)
    from m1_japanese_lm.data.sampler import SamplerConfig
    cfg=SamplerConfig()
    verbs=sorted(VERB_SLOTS)
    possible=defaultdict(dict)
    for v in verbs:
        slots=VERB_SLOTS[v]
        if family=="time":
            fillers=SLOT_FILLERS["time"]
        elif family=="verb_adverb":
            fillers=[z.key for z in ADVERBS]
        elif family not in slots:
            continue
        elif family=="object":
            fillers=VERB_OBJECT_FILLERS.get(v,SLOT_FILLERS["object"])
        else:
            fillers=SLOT_FILLERS[family]
        # Other optional slots must all be absent. Every other factor
        # (frame, included slot probability, no modifiers) cancels for a fixed filler.
        prob=np.prod([1-getattr(cfg,"p_"+k) for k in slots if k!=family])/len(fillers)
        for f in fillers:
            possible[f][v]=prob
    xs=sorted(possible)
    token_type={"time":"time","verb_adverb":"adv"}.get(family,"n")
    prompts=[]
    for f in xs:
        past=family=="time" and TIME_ORIENTATION[f]=="past"
        prompts.append(["@decl","@plain","@past" if past else "@nonpast","@pos",
                        NAMES[family],f"{token_type}:{f}","@v"])
    p=np.array([[possible[f].get(v,0.) for v in verbs] for f in xs])
    q=p/p.sum(1,keepdims=True)
    withheld=np.array([[(v,f) in split.held_out[family] for v in verbs] for f in xs])
    assert (withheld<=(p>0)).all()
    return prompts,[ID["v:"+v] for v in verbs],q,withheld


def measure(model,prompts,vids,q,hold):
    lp=last_logp(model,prompts).double().numpy()[:,vids]
    p=np.exp(lp)
    k=hold.any(1)
    return dict(n=len(p),held_pairs=int(hold.sum()),held_fillers=int(k.sum()),
                legal_mass=float((p*(q>0)).sum(1).mean()),sampler_held_mass=float((q*hold).sum(1)[k].mean()),
                generated_held_mass=float((p*hold).sum(1)[k].mean()),
                held_nats=float(-lp[hold].mean()),
                kl=float((q*(np.log(q.clip(1.e-80))-lp)).sum(1).mean()))


@torch.inference_mode()
def evaluate_sequence(model,stream):
    # Sentence-boundary teacher forcing, score every token except the first.
    total,n=0.,0
    for i in range(0,len(stream),64):
        seqs=stream[i:i+64]
        lens=torch.tensor([len(x)-1 for x in seqs])
        ids=torch.tensor([[ID[x] for x in row]+[0]*(max(len(s) for s in seqs)-len(row)) for row in seqs])
        logits=model(ids[:,:-1])[0]
        ce=F.cross_entropy(logits.flatten(0,1),ids[:,1:].reshape(-1),reduction="none").view(len(seqs),-1)
        mask=torch.arange(ce.size(1))[None,:]<lens[:,None]
        total+=ce[mask].double().sum().item()
        n+=lens.sum().item()
    return dict(n=len(stream),n_tokens=n,nll=total/n)


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--upstream",type=Path,required=True)
    parser.add_argument("--ckpt",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=Path("results/roles.json"))
    parser.add_argument("--stream",type=Path,default=Path("work/smoke/train.bin"))
    parser.add_argument("--rows",type=int,default=1024)
    args=parser.parse_args()
    refs=estimate(args.stream)
    model,meta=load_model(args.ckpt)
    models={"base":model,"share":Projection(model,refs),"min4":Projection(model,refs,4),
            "topic":Projection(model,refs,only={"pred"})}
    root=args.upstream/"data"
    split=HoldoutSplit.load(root/"holdout-v0.2.json")
    report={"n":models["share"].n,"panels":{},"total":{}}
    for key in list(NAMES)[:-1]:
        prompts,verbs,q,hold=panel(key,split)
        counts=refs[key][2][np.ix_([ID[s[5]] for s in prompts],verbs)]
        assert (counts[hold]==0).all()
        result={name:measure(net,prompts,verbs,q,hold) for name,net in models.items() if name!="topic"}
        report["panels"][key]=result
        print(key,{k:(round(s["legal_mass"],4),round(s["generated_held_mass"],4),round(s["kl"],4))
                   for k,s in result.items()},flush=True)
    if args.rows:
        for part in ["valid","holdout"]:
            ds=read_samples(root,part)[:args.rows]
            report["total"][part]={key:evaluate_sequence(net,ds) for key,net in models.items()}
            print(part,report["total"][part],flush=True)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
