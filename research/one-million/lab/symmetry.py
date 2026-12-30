"""Training-support symmetry, compiled to a role-specific input table for v0.2."""
from __future__ import annotations
import argparse
from collections import Counter
import itertools
import json
import hashlib
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from m1_japanese_lm.lang.vocabulary import TOKEN_TO_ID as ID, ID_TO_TOKEN
from m1_japanese_lm.lang.lexicon import NOUNS, ADJECTIVES, topic_nouns_for_adj
from m1_japanese_lm.data.holdout import HoldoutSplit
from .audit import load_model,last_logp
from .wsp import SMOKE_SHA


NAMES = sorted(n.key for n in NOUNS)
ADJ = sorted(a.key for a in ADJECTIVES)
NIDS = [ID["n:"+n] for n in NAMES]
AIDS = [ID["a:"+a] for a in ADJ]


def supports(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SMOKE_SHA
    t=np.fromfile(path,dtype="<i4")
    j=np.flatnonzero(t==ID["@topic"])
    assert np.all(t[j+2]==ID["@pred"])
    freq=np.zeros((len(ID),len(ID)),np.int64)
    np.add.at(freq,(t[j+1],t[j+3]),1)
    return freq[np.ix_(NIDS,AIDS)]


def mixing(freq,kind):
    if kind=="category":
        # Explicit lexicon comparison ONLY.
        cls={n.key:n.category for n in NOUNS}
        matrix=np.array([[cls[n]==cls[m] for m in NAMES] for n in NAMES],float)
    else:
        binary=(freq>0).astype(float)
        inter=binary@binary.T
        size=binary.sum(1)
        union=size[:,None]+size[None,:]-inter
        matrix=(inter/np.maximum(1,union)>=.50).astype(float)
        np.fill_diagonal(matrix,1.)
        if kind=="shuffle":
            rng=random.Random(631)
            for i,row in enumerate(matrix):
                ids=[j for j in range(len(NAMES)) if j!=i]
                rng.shuffle(ids)
                row[[j for j in range(len(NAMES)) if j!=i]]=row[ids]
        elif kind!="support":
            raise ValueError(kind)
    return matrix/matrix.sum(1)[:,None]


class Edited(nn.Module):
    """A fixed input residual at a single lexical role. No new logits."""
    def __init__(self,base,matrix,alpha):
        super().__init__()
        self.base=base
        assert not base.config.wsp_markers
        # Count even the dense zeros. Store no relation data or output lookup.
        w=base.embed.weight.detach()
        d=torch.zeros_like(w)
        d[NIDS]=alpha*(torch.as_tensor(matrix,device=w.device,dtype=w.dtype)@w[NIDS]-w[NIDS])
        self.delta=nn.Parameter(d,requires_grad=False)
        self.marker=nn.Parameter(F.one_hot(torch.tensor(ID["@topic"]),num_classes=len(ID))
                                 .to(w.dtype).to(w.device),requires_grad=False)
        assert sum(v.numel() for v in self.parameters())+sum(v.numel() for v in self.buffers())<=1_000_000

    def forward(self,idx):
        base=self.base
        # A single previous-position shift. No lookahead.
        on=F.pad(self.marker[idx[:,:-1]],(1,0))
        x=base.embed(idx)+on[...,None]*F.embedding(idx,self.delta)
        for layer in base.prelude:
            x=layer(x,base.rope)
        for i in range(base.config.iterations):
            x=x+base.iter_embed[i]
            for layer in base.recurrent:
                x=layer(x,base.rope)
        for layer in base.coda:
            x=layer(x,base.rope)
        return F.linear(base.final_norm(x),base.embed.weight),None


def references(split):
    # For this construction an adjective is sampled uniformly, then a topic
    # uniformly among compatible nouns. The absence of a time word is independent.
    unnormalized=np.array([[float(n in topic_nouns_for_adj(a))/len(topic_nouns_for_adj(a))
                            for a in ADJ] for n in NAMES])
    legal=unnormalized>0
    held=np.array([[(a,n) in split.held_out["pred"] for a in ADJ] for n in NAMES])
    assert (held<=legal).all() and legal.any(1).all()
    return unnormalized,legal,held


def evaluate(lp,unnorm,legal,missing):
    # Shape 16 x nouns x adjectives. We do NOT normalize model outputs
    # over the legal set. Uniform over speech frames and over included nouns.
    p=np.exp(lp)
    touched=missing.any(axis=1)
    m=(p*missing).sum(2)
    out=dict(legal_mass=float((p*legal).sum(2).mean()),
             held_mass=float(m[:,touched].mean()),frame0_mass=float(m[0,touched].mean()),
             held_mass_by_noun=m[:,touched].mean(0).tolist(),
             median_held_prob=float(np.median(p[:,missing])),
             min_held_prob=float(p[:,missing].min()),
             held_pairs_above_1pc=int((p[:,missing].mean(0)>.01).sum()))
    for name,mask in (("all",legal),("seen",legal&~missing),("held",missing)):
        q=mask*unnorm
        keep=q.any(1)
        q=q[keep]/q[keep].sum(1,keepdims=True)
        kl=(q*(np.log(q.clip(1.e-80))-lp[:,keep])).sum(2)
        out[name+"_kl"]=float(kl.mean())
        out[name+"_nll"]=float(-(q*lp[:,keep]).sum(2).mean())
        if name=="all":
            out["sampler_held_mass"]=float((q*missing).sum(1)[touched].mean())
            out["kl_by_noun"]=kl.mean(0).tolist()
    return out


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--upstream",required=True,type=Path)
    p.add_argument("--ckpt",required=True,type=Path)
    p.add_argument("--stream",type=Path,default=Path("work/smoke/train.bin"))
    p.add_argument("--out",type=Path,default=Path("results/symmetry.json"))
    a=p.parse_args()
    model,meta=load_model(a.ckpt)
    freq=supports(a.stream)
    matrices={kind:mixing(freq,kind) for kind in ["support","shuffle","category"]}
    frames=list(itertools.product(["@decl","@int"],["@plain","@polite"],
                                   ["@nonpast","@past"],["@pos","@neg"]))
    prefixes=[list(frame)+["@topic","n:"+n,"@pred"] for frame in frames for n in NAMES]
    # Only the evaluator reads the held-out list.
    split=HoldoutSplit.load(a.upstream/"data"/"holdout-v0.2.json")
    q,leg,hold=references(split)
    assert not (freq[hold]>0).any()
    report=dict(meta=meta,frames=len(frames),nouns=NAMES,adjectives=ADJ,
                n_pairs=int(leg.sum()),n_held=int(hold.sum()),n_held_nouns=int(hold.any(1).sum()),
                seen_in_stream=int((freq>0).sum()),count=int(freq.sum()),
                neighbors={n:[m for j,m in enumerate(NAMES) if matrices["support"][i,j]>0]
                           for i,n in enumerate(NAMES)},scores=[])
    keep=hold.any(1)
    report["held_nouns"]=[n for k,n in zip(keep,NAMES) if k]
    ref=None
    for kind,alpha in (("support",0.),("support",.5),("support",.75),
                       ("support",1.),("shuffle",.5),("shuffle",.75),("shuffle",1.),("category",1.)):
        net=Edited(model,matrices[kind],alpha)
        probe=torch.tensor([[ID[k] for k in z] for z in prefixes[:96]])
        assert torch.equal(model(probe)[0][:,:5],net(probe)[0][:,:5])
        if alpha==0.:
            assert torch.equal(model(probe)[0],net(probe)[0])
        lp=last_logp(net,prefixes)[:,AIDS].reshape(len(frames),len(NAMES),len(ADJ)).double().numpy()
        metrics=evaluate(lp,q,leg,hold)
        if ref is None:
            ref=lp
        metrics.update(kind=kind,alpha=alpha,
                       params=sum(z.numel() for z in net.parameters())+sum(z.numel() for z in net.buffers()),
                       improved_pairs=int(((lp-ref)[:,hold].mean(0)>0).sum()))
        print(kind,alpha,{k:round(v,5) for k,v in metrics.items() if isinstance(v,float)},flush=True)
        report["scores"].append(metrics)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
