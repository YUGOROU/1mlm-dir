"""A learned, optional quote operation on an already observed utterance.

The language model predicts both ends by position. Only the dictionary
lookup is deterministic. The recurrent conversation state has no truth
values or externally produced entities.
"""
from __future__ import annotations
import torch
from torch import nn

from . import language as L


def attach(speech):
    if hasattr(speech,"boundary"):
        raise ValueError("already using learned quotes")
    device=next(speech.parameters()).device
    speech.boundary=nn.Linear(speech.core.d,2,bias=False).to(device)
    nn.init.normal_(speech.boundary.weight,std=.02)


def indices(lexicon,s):
    # One position per code point. Overlapping multi-character dictionary
    # entries cannot remove the edges we want to choose. The original input
    # is never discarded, even when the auxiliary read sees an unknown.
    return [L.BEG,L.VOCAB+4]+[lexicon.ids.get(c,L.VOCAB+5) for c in s]+[L.END]


def logits(speech,lexicon,raw):
    n=max(map(len,raw))+3
    x=torch.tensor([indices(lexicon,s)+[L.PAD]*(n-3-len(s)) for s in raw],
                   device=next(speech.parameters()).device)
    nonempty=x.ne(L.PAD)
    # Only the current user text is in x. No output, future message or
    # template may enter the bidirectional pass. BOS also means "no span".
    h=speech.core(x,mask=nonempty[:,None,None,:])
    z=speech.boundary(h).transpose(-2,-1)
    return z.masked_fill(~nonempty[:,None,:],-torch.inf)


@torch.inference_mode()
def choose(speech,lexicon,raw,batch=64):
    result=[]
    for start in range(0,len(raw),batch):
        res=logits(speech,lexicon,raw[start:start+batch]).argmax(-1).tolist()
        result.extend(None if i==j==0 else (i-2,j-1) for i,j in res)
    return result


def splice(lx,raw,interval,book,order=()):
    lo,hi=interval
    if not 0<=lo<hi<=len(raw):
        raise ValueError("invalid learned quote")
    literal=raw[lo:hi]
    idx=next((k for k in range(L.OPEN,L.VOCAB) if book.get(k)==literal),None)
    if idx is None:
        if order and sorted(order)!=list(range(L.OPEN,L.VOCAB)):
            raise ValueError("expected a permutation of empty register addresses")
        idx=next((k for k in (order or range(L.OPEN,L.VOCAB)) if k not in book),None)
    if idx is None:
        raise ValueError("literal register exhausted")
    book[idx]=literal
    ids=lx.encode(raw[:lo],book)+[idx]+lx.encode(raw[hi:],book)
    if lx.decode(ids,book)!=raw:
        raise ValueError("literal round trip")
    return ids


def compact(lexical):
    """A role contributes OR reads. Retain a signed ID for each lexeme."""
    r=lexical.roles
    if r.ndim==1:
        return
    if torch.any((r[:,0]!=0)&(r[:,1]!=0)):
        raise ValueError("inseparable two-role row")
    lexical.roles=r[:,0]-r[:,1]

def subjects_only(lexical):
    """Further storage reduction for the subject-only sharing design.

    Discard contribution groups never read by any output row.
    """
    compact(lexical)
    r=lexical.roles
    if r.shape==(len(L.S_RANGE),):
        return
    group=r[L.BASE_S:L.BASE_R]
    if r.shape!=(L.OPEN,) or torch.any(r[:L.BASE_S]<0) or torch.any(r[L.BASE_R:]<0):
        raise ValueError("not a subject-only design")
    if set(group.tolist())!={-1,1} or torch.any(r[:L.BASE_S]==1) or torch.any(r[L.BASE_R:]==1):
        raise ValueError("not a single isolated subject group")
    lexical.roles=group.clone()
    lexical.ngroups=2
