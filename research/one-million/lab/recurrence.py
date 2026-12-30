"""A signed, context-dependent adjustment of previously visible token mass.

Both repeated and novel tokens remain possible. No inference-time lexical
classes, labels, or duplicate rejection. The gain is fit from ordinary next
token likelihood; see train_recurrence.py. This file has no training imports.
"""
from __future__ import annotations

import torch
from torch import nn

from . import language as L

BOT=4
CHAT,SEP=L.VOCAB+2,L.VOCAB+3


def positions(x):
    """Last visible start of a response, and scopes known *at that time*."""
    pos=torch.arange(x.shape[1],device=x.device).expand_as(x)
    b=pos.masked_fill(x!=BOT,0).cummax(-1).values
    first=x.ne(L.PAD).long().argmax(1,keepdim=True)
    # Clamp to avoid reading a later token even for an inactive position.
    header=x.gather(1,torch.minimum(first+1,pos))
    is_chat=(b>first)&header.eq(CHAT)
    starts=x.gather(1,torch.minimum(b+1,pos))
    plan=is_chat&starts.eq(SEP)&(pos>b)&(pos-b<=6)
    return b,is_chat,plan


def seen(x,n,last=False,valid=None):
    if last:
        # Ignore left padding in cached inference. A genuine generated
        # special token remains a visible symbol.
        bits=torch.zeros(len(x),1,n,dtype=torch.float32,device=x.device)
        add=torch.ones_like(x,dtype=bits.dtype) if valid is None else valid.float()
        return bits.scatter_add_(2,x[:,None],add[:,None])>0
    hit=torch.zeros(len(x),x.shape[1],n,dtype=torch.float32,device=x.device)
    hit.scatter_(2,x[...,None],1.)
    return hit.cumsum(1)>0


def earlier(h,b):
    return h.gather(1,b[...,None].expand(-1,-1,h.shape[-1]))


class Recurrence(nn.Module):
    def __init__(self,theta,scope):
        super().__init__()
        if scope not in ("plan","chat"):
            raise ValueError("unknown recurrence scope")
        self.register_buffer("theta",theta.detach().float().clone().flatten())
        self.scope=scope

    def forward(self,p,h,x,last=False,valid=None):
        b,chat,plan=positions(x)
        take=chat if self.scope=="chat" else plan
        if last:
            b,take=b[:,-1:],take[:,-1:]
        z=h[:,-1:] if last else h
        d=z.shape[-1]
        w=self.theta
        if w.numel()==1:
            g=w[0].expand_as(take)
        elif w.numel()==d:
            g=z@w
        else:
            assert w.numel()==2*d
            g=z@w[:d]+earlier(h,b)@w[d:]
        known=seen(x,p.shape[-1],last,valid)
        # log(p) preserves exact zeros. Recalibrate in FP32; the use of
        # softmax also avoids exponentiating a large positive gain directly.
        changed=(p.float().log()+g[...,None].float()*known).softmax(-1)
        return torch.where(take[...,None],changed,p)
