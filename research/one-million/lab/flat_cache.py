"""KV cache for the long, flat transformer control; no change to teacher scoring."""
from __future__ import annotations
import math

import torch
from torch.nn import functional as F

from .decode_spoken import Cache
from .language import PAD,BEG,END


class FlatInput(torch.nn.Module):
    def __init__(self,m,memory):
        super().__init__()
        self.net=m.eval()
        self.src,self.split=memory
        self.size=self.src.size(1)
        self.head=None

    @property
    def core(self):
        return self.net.core

    def lexical(self,next_ids,visible,w):
        # Offsets follow FlatLM.prob including both input delimiters.
        n=visible.size(1)
        ids=torch.arange(n-next_ids.size(1),n,device=w.device)
        segment=(ids>=self.split).long()+(ids>=self.size).long()
        phase=torch.where(ids<self.split,(ids-1)%4,(ids-self.size)%4)
        phase=torch.where((ids==0)|(ids==self.split),4,phase)
        return F.embedding(next_ids,w)+(self.net.phase(phase)+self.net.source(segment))


class FlatCache:
    def __init__(self,m,memory):
        self.net=m
        self.src=memory[0]
        self.size=self.src.size(1)
        self.state=Cache(FlatInput(m,memory))
        self.keys=None

    @torch.inference_mode()
    def advance(self,y):
        m=self.net
        if self.state.x is None:
            y=torch.cat((self.src,y),1)
        p=self.state.advance(y)
        if not m.copy or "pointer" in m.disabled:
            return p
        h=self.state.hidden
        if self.keys is None:
            self.keys=m.qk(h[:,:self.size]).chunk(2,-1)[1].contiguous()
        q=m.qk(h[:,-1:]).chunk(2,-1)[0]
        dist=(q@self.keys.transpose(1,2)/math.sqrt(q.size(-1))).float().softmax(-1)[:,0]
        gate=m.mix(h[:,-1]).float().sigmoid()
        return ((1-gate)*p).scatter_add(1,self.src,gate*dist)


@torch.inference_mode()
def generate(model,h,u,limit=96,temperature=0.,generator=None):
    m=FlatCache(model,model.prepare(h,u))
    x=torch.full((h.size(0),1),BEG,dtype=torch.long,device=h.device)
    outputs=[]
    done=torch.zeros(len(x),dtype=torch.bool,device=h.device)
    for _ in range(limit):
        p=m.advance(x)
        if temperature>0:
            p=F.softmax(p.clamp_min(1.e-35).log()/temperature,dim=-1)
            z=torch.multinomial(p,1,generator=generator)[:,0]
        else:
            z=p.argmax(-1)
        outputs.append(z.masked_fill(done,PAD))
        done|=z.eq(END)
        if done.all():
            break
        x=outputs[-1][:,None]
    return torch.stack(outputs,1) if outputs else x[:,:0]
