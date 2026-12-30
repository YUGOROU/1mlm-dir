"""Recover an old WSP run. No hidden-layer updates or vocabulary masks."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from m1_japanese_lm.eval.metrics import score_sequences
from m1_japanese_lm.lang.vocabulary import TOKEN_TO_ID as ID,decode_ids
from m1_japanese_lm.train.pretrain import load_stream_bin

from .net import counts,schedule
from .wsp import MARKER_CLASS_BLOCKS, Intervention, STRUCT, SMOKE_SHA

GROUPS=[[ID[k] for k in names] for _,names,size in MARKER_CLASS_BLOCKS]
IDS=sum(GROUPS,[])


def capture(base,x):
    buf=[]
    handle=base.final_norm.register_forward_hook(lambda m,inp,out:buf.append(out))
    logits=base(x)[0]
    handle.remove()
    return buf[0],logits


def within(z,t):
    u=z.clone()
    for g in GROUPS:
        s=z[...,g]
        u[...,g]=(t*s).log_softmax(-1)+s.logsumexp(-1,keepdim=True)
    return u


class Readout(nn.Module):
    def __init__(self,base,mode,w=None):
        super().__init__()
        self.base=base
        self.mode=mode
        if w is not None:
            self.probe=nn.Parameter(w.detach(),requires_grad=False)
        self.register_buffer("indices",torch.tensor(IDS,dtype=torch.long))
        if mode in ["scaled","within"]:
            self.register_buffer("temperature",torch.tensor(4.))
        assert counts(self)["total"]<=1_000_000

    def forward(self,x):
        h,z=capture(self.base,x)
        if self.mode=="probe":
            z=z.index_copy(-1,self.indices,F.linear(h,self.probe))
        elif self.mode=="within":
            z=within(z,self.temperature)
        elif self.mode=="scaled":
            z=z.index_copy(-1,self.indices,z[...,self.indices]*self.temperature)
        return z


def reduced(z,labels):
    keep=[k for k in range(len(ID)) if k not in IDS]
    reduced_y=torch.full((len(ID),),len(IDS),dtype=torch.long)
    reduced_y[IDS]=torch.arange(len(IDS))
    return z[...,keep].logsumexp(-1,keepdim=True),reduced_y[labels]


def train_head(model,stream,args):
    t0=time.perf_counter()
    state=[]
    pooled=[]
    labels=[]
    with torch.no_grad():
        for rows in stream.split(64):
            h,z=capture(model,rows[:,:-1])
            logz,y=reduced(z,rows[:,1:])
            state.append(h.flatten(0,1))
            pooled.append(logz.flatten(0,1))
            labels.append(y.flatten())
    h,z,y=map(torch.cat,(state,pooled,labels))
    elapsed=time.perf_counter()-t0
    start=time.perf_counter()
    w=nn.Parameter(model.embedding_weight()[IDS].detach().clone())
    opt=torch.optim.AdamW([w],lr=.01,weight_decay=.01)
    gen=torch.Generator().manual_seed(550)
    score=[]
    for j in range(args.steps):
        i=torch.randint(len(h),(1024,),generator=gen)
        logits=torch.cat((F.linear(h[i],w),z[i]),1)
        loss=F.cross_entropy(logits,y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.param_groups[0]["lr"]=schedule(j,args.steps,20,.01)
        opt.step()
        if (j+1)%64==0:
            score.append(float(loss.detach()))
    return w.detach(),dict(rows=len(h),feature_sec=elapsed,readout_sec=time.perf_counter()-start,
                           updates=args.steps,extra=w.numel(),reduced_train_snapshot=score)


@torch.inference_mode()
def test(model,stream,n):
    metrics=[]
    for rows in stream.split(64):
        y=rows[:,1:].flatten()
        z=model(rows[:,:-1]).flatten(0,1)
        ce=F.cross_entropy(z,y,reduction="none")
        keep=torch.isin(y,torch.tensor(STRUCT))
        metrics.append(torch.stack((ce.double().sum(),torch.tensor(len(y)),
                                    ce[keep].double().sum(),keep.sum(),(-ce[keep]).exp().double().sum(),
                                    (z[keep].argmax(-1)==y[keep]).sum())))
    loss,num,struct,count,p,correct=torch.stack(metrics).sum(0).tolist()
    torch.manual_seed(1307)
    samples=[]
    for begin in range(0,n,64):
        x=torch.full((min(n-begin,64),1),ID["@decl"])
        for _ in range(40):
            probs=model(x)[:,-1].softmax(-1)
            x=torch.cat((x,torch.multinomial(probs,1)),1)
            if x.eq(ID["@end"]).any(-1).all():
                break
        samples.extend([decode_ids(seq) for seq in x.tolist()])
    r=score_sequences(samples)
    lengths=[len(z["tokens"]) for z in r["samples"]]
    return dict(nll=loss/num,struct_nll=struct/count,n_tokens=int(num),n_struct=int(count),p_struct=p/count,
                acc_struct=correct/count,clean=r["clean_rate"],valid=r["valid_rate"],distinct=r["distinct"],
                avg_length=sum(lengths)/n,num_generations=n,examples=r["samples"][:3],params=counts(model))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[0])
    p.add_argument("--steps",type=int,default=512)
    p.add_argument("--tokens",type=int,default=65536)
    p.add_argument("--samples",type=int,default=512)
    p.add_argument("--data",type=Path,default=Path("work/smoke"))
    p.add_argument("--work",type=Path,default=Path("work/wsp"))
    p.add_argument("--out",type=Path,default=Path("results/recovery"))
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256((a.data/"train.bin").read_bytes()).hexdigest()==SMOKE_SHA
    stream=load_stream_bin(a.data/"train.bin")[:a.tokens+1].long().unfold(0,33,32)
    vl=[j for line in (a.data/"valid.jsonl").read_text().splitlines() for j in json.loads(line)["token_ids"]]
    v=torch.tensor(vl).unfold(0,33,32)
    for seed in a.seeds:
        model=Intervention("old").eval()
        model.load_state_dict(torch.load(a.work/f"old-{seed}.pt",weights_only=True,map_location="cpu"))
        model.requires_grad_(False)
        w,train=train_head(model,stream,a)
        report=dict(seed=seed,head=train,results={})
        for mode in ("base","scaled","within","probe"):
            result=test(Readout(model,mode,w if mode=="probe" else None).eval(),v,a.samples)
            report["results"][mode]=result
            print(seed,mode,round(result["nll"],5),result["clean"],round(result["avg_length"],2),flush=True)
        (a.out/f"old-{seed}.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
