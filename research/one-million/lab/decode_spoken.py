"""Batched left-padding and incremental inference for the raw Japanese LM."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from .spoken import PAD,END


class Cache:
    def __init__(self,model):
        self.m=model.eval()
        self.kv=[]
        self.hidden=None
        self.x=None

    @torch.inference_mode()
    def advance(self,next_ids,hidden_only=False):
        m=self.m
        c=m.core
        start=0 if self.x is None else self.x.shape[1]
        self.x=next_ids if self.x is None else torch.cat((self.x,next_ids),1)
        b,t=next_ids.shape
        ktotal=self.x.shape[1]
        seq=torch.arange(ktotal,device=self.x.device)
        # Left padding is used only in inference; generated PAD is a real token.
        if start==0:
            self.left=(next_ids!=PAD).long().argmax(1)
        valid=seq[None,:]>=self.left[:,None]
        allow=valid[:,None,None,:] & (seq[None,:]<=seq[start:,None])
        phases=torch.outer(seq[start:],c.freq)
        cos,sin=phases.cos(),phases.sin()
        def rotate(h):
            a,b=h.chunk(2,-1)
            return torch.cat((a*cos-b*sin,a*sin+b*cos),-1)
        z=(m.lexical(next_ids,self.x,c.emb.weight) if hasattr(m,"lexical") else c.emb(next_ids))
        new=[]
        # A separately cached key and value at every unrolled depth.
        def block(layer,z):
            x=layer.norm1(z)
            projected=layer.qkv(x)
            if hasattr(layer,"adapter"):
                projected=layer.adapter(x,projected,self.x)
            q,k,v=projected.view(b,t,3,layer.heads,-1).permute(2,0,3,1,4).unbind()
            q,k=rotate(q),rotate(k)
            if start:
                k0,v0=self.kv[len(new)]
                k=torch.cat((k0,k),2)
                v=torch.cat((v0,v),2)
            new.append((k,v))
            h=F.scaled_dot_product_attention(q,k,v,attn_mask=allow)
            z=z+layer.proj(h.transpose(1,2).reshape(b,t,-1))
            u,f=layer.up(layer.norm2(z)).chunk(2,-1)
            return z+layer.down(F.silu(u)*f)
        z=block(c.blocks[0],z)
        for i in range(c.loops):
            if c.loops>1:
                z=z+c.clock[i]
            for layer in c.blocks[1:-1]:
                z=block(layer,z)
        z=c.norm(block(c.blocks[-1],z))
        self.kv=new
        self.hidden=z if not start else torch.cat((self.hidden,z),1)
        if hidden_only:
            return z
        last=z[:,-1:]
        p=F.linear(last,c.emb.weight).float().softmax(-1)
        if m.head is None:
            return p[:,0]
        # Logits computed only for the new row. No padding columns in pointer.
        s=m.head
        q,k=s.qk(self.hidden).chunk(2,-1)
        scores=(q[:,-1:]@k.transpose(1,2))/8.
        if s.mode in ("shift","plastic"):
            n=min(3,ktotal)
            eq=self.x[:,-n:,None].eq(self.x[:,None,:])
            eq &= valid[:,-n:,None] & valid[:,None,:]
            feats=F.conv2d(F.pad(eq.float()[:,None],(3,0,3-n,0)),s.kernel,s.bias).relu()
            scores=scores+(s.gains(last).transpose(1,2).unsqueeze(-1)*feats).sum(1)
        ptr=scores.masked_fill(~valid[:,None,:],-torch.inf).float().softmax(-1)
        g=s.mix(last).float().sigmoid()
        p=((1-g)*p).scatter_add(2,self.x[:,None,:],g*ptr)
        if hasattr(m,"recurrence"):
            p=m.recurrence(p,self.hidden,self.x,last=True,valid=valid)
        if hasattr(m,"reuse"):
            rows=torch.arange(b,device=p.device)
            return m.reuse(p[:,0],self.x,(rows,torch.full_like(rows,ktotal-1)))
        return p[:,0]


@torch.inference_mode()
def generate(model,contexts,limit=56,batch=32,temperature=0.,seed=7723,read_again=None,
             pause=None,pause_position=None):
    dev=next(model.parameters()).device
    rng=torch.Generator(device=dev).manual_seed(seed)
    assert all(len(c)>0 and c[0]!=PAD for c in contexts)
    result=[]
    for start in range(0,len(contexts),batch):
        prompts=contexts[start:start+batch]
        n=max(map(len,prompts))
        x=torch.tensor([[PAD]*(n-len(row))+row for row in prompts],device=dev)
        state=Cache(model)
        outputs=[]
        done=torch.zeros(len(x),dtype=torch.bool,device=dev)
        for _ in range(limit):
            p=state.advance(x)
            if temperature>0:
                prob=(p.clamp_min(1.e-35).log()/temperature).softmax(-1)
                nxt=torch.multinomial(prob,1,generator=rng).squeeze(1)
            else:
                nxt=p.argmax(-1)
            outputs.append(nxt)
            done=done|nxt.eq(END)
            if pause is not None and (pause_position is None or len(outputs)==pause_position):
                done=done|nxt.eq(pause)
            x=nxt[:,None]
            if done.all():
                break
            if read_again is not None and len(outputs)==2:
                # Use the ACTUAL sampled header. There is no resampling,
                # branching over candidates, or inspection of future tokens.
                prefixes=torch.stack(outputs,dim=1).tolist()
                new_prompts=[read_again(start+j,seq) for j,seq in enumerate(prefixes)]
                if new_prompts!=prompts:
                    state=Cache(model)
                    width=max(map(len,new_prompts))
                    x=torch.tensor([[PAD]*(width-len(c))+c+seq
                                    for c,seq in zip(new_prompts,prefixes)],device=dev)
        for row in torch.stack(outputs,dim=1).tolist():
            row=row[:row.index(END)+1] if END in row else row
            if pause is not None:
                if pause_position is None:
                    if pause in row:
                        row=row[:row.index(pause)+1]
                elif len(row)>=pause_position and row[pause_position-1]==pause:
                    row=row[:pause_position]
            result.append(row)
    return result


def decoded(codec,ids):
    if not ids or ids[-1]!=END:
        return None
    try:
        return codec.decode(ids[:-1])
    except (UnicodeDecodeError,ValueError):
        return None
