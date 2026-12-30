"""Signed corrections for Japanese token reuse. Runtime has no corpus access.

The rank is zero for a token not seen in the left context, 1..24 for an
n-gram completed in that context and 25 for the end of an utterance. Tied
lengths prefer repetitions inside the current turn. A current-turn n-gram
with more than one antecedent gets a separate category. No future tokens.
"""
from __future__ import annotations
import torch
from torch import nn
from .spoken import END,USER,BOT

MAX_LEN=6
STOP=4*MAX_LEN+1
NCLASS=STOP+1


def classes(x,locations,vocab):
    """For selected next-symbol positions, classify every potential token.

    x contains the observed prefix (and may contain suffixes when fitting).
    locations are two 1-D integer arrays of batch and last observed index.
    The returned matrix is (#locations, vocab). Controls cannot match text.
    """
    row,t=locations
    b,n=len(row),x.size(1)
    j=torch.arange(n,device=x.device)
    role=torch.where((x==USER)|(x==BOT),j,-1).cummax(1).values
    prev=x.gather(1,role.clamp_min(0))
    boundary=role[row,t,None]
    speaker=prev[row,t,None]
    curr=(j>boundary)&(boundary>=0)
    same=(prev[row]==speaker)&(role[row]>=0)&(boundary>=0)
    source=torch.where(curr,3,1+same.long())
    old=x[row]
    good=(old>BOT)&(j<=t[:,None])
    degree=good.long()
    for k in range(1,MAX_LEN):
        right=x[row,(t-k+1).clamp_min(0)]
        left=old[:,(j-k).clamp_min(0)]
        good=good & (j>=k) & (t[:,None]>=k-1) & (right[:,None]>BOT) & left.eq(right[:,None])
        degree+=good.long()
    score=torch.where(degree>0,4*(degree-1)+source,0)
    cat=x.new_zeros((b,vocab))
    cat.scatter_reduce_(1,old,score,reduce="amax")
    multiple=curr & score.gt(0)&score.eq(cat.gather(1,old))
    times=x.new_zeros((b,vocab)).scatter_add_(1,old,multiple.long())
    cat+=times.ge(2)
    cat[:,END]=STOP
    return cat


def totals(p,cat):
    return p.new_zeros((p.size(0),NCLASS)).scatter_add_(1,cat,p)


def expand(theta):
    """A single global reuse coefficient skips END. Zero for new symbols."""
    if theta.numel()==1:
        return torch.cat((theta.new_zeros(1),theta.expand(STOP-1),theta.new_zeros(1)))
    if theta.numel()!=STOP:
        raise ValueError("expected one or 25 coefficients")
    return torch.cat((theta.new_zeros(1),theta))


def change(mass,goal,theta):
    """Exact NLL difference with any input distribution; zero mass is fine."""
    a=expand(theta)
    return torch.logsumexp(mass.log()+a,1)-a[goal]


class Reuse(nn.Module):
    def __init__(self,theta):
        super().__init__()
        assert theta.numel() in (1,STOP)
        self.register_buffer("theta",theta.detach().flatten().float())

    def forward(self,p,x,where):
        cat=classes(x,where,p.size(1))
        return (p.log()+expand(self.theta)[cat]).softmax(-1)


class Calibrated(nn.Module):
    """Expose only next-token costs. Cache handles the incremental path."""
    def __init__(self,model,theta):
        super().__init__()
        self.model=model
        self.reuse=Reuse(theta).to(next(model.parameters()).device)

    @property
    def core(self):
        return self.model.core

    @property
    def head(self):
        return self.model.head

    def forward(self,x,y):
        p=self.model(x)
        return -p.gather(-1,y[...,None]).squeeze(-1).clamp_min(1.e-30).log()+self._add(x,y,p,y.ne(0))

    def suffix_nll(self,x,y,mask):
        p=self.model(x)
        original=-p.gather(-1,y[...,None]).squeeze(-1).clamp_min(1.e-30).log()
        return original+self._add(x,y,p,mask)

    def _add(self,x,y,p,mask):
        locations=mask.nonzero(as_tuple=True)
        cat=classes(x,locations,p.size(-1))
        count=totals(p[locations],cat)
        target=cat.gather(1,y[locations][:,None]).flatten()
        shift=change(count,target,self.reuse.theta)
        return p.new_zeros(y.shape).masked_scatter(mask,shift)

