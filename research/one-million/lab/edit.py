"""No-gradient experiments on the learned write logits.

A single scalar can be compiled away by multiplying the final weight
and bias of the write layer. It does not change the grammar or tokens.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
from statistics import mean

import torch

from .evaluate import data
from .experiment import load,teacher,batches
from .memory import input_tensors
from . import language as L


@torch.no_grad()
def install(model, scale=1., shift=0., order=0.):
    w=model.read.scores
    w.weight.mul_(scale)
    w.bias.add_(shift).mul_(scale)
    model.position[1].add_(order)
    return model


@torch.inference_mode()
def trace(model,examples,b=16):
    blocks=[]
    for group in batches(examples,b):
        ds=[e for _,e in group]
        h,u=input_tensors([e.observable() for e in ds],model.grammar,next(model.parameters()).device)
        logits=[]
        hook=model.read.scores.register_forward_hook(lambda _,args,val: logits.append(val))
        _,mass,_,_=model.prepare(h,u)
        hook.remove()
        # The scoring oracle identifies the last actual declaration. No part
        # of the selection is given to the model or the edit.
        ix=[]
        for e in ds:
            _,sub,prop,_=e.user[0]
            ix.append(max(i for i,(a,s,r,_) in enumerate(e.history) if (s,r)==(sub,prop) and a==L.SET))
        ids=torch.tensor(ix,device=h.device)
        resp=mass[:,0]
        captured=resp[torch.arange(len(h)),:,ids]
        z=logits[0][:,0].transpose(-1,-2)
        after=torch.arange(h.shape[1],device=h.device)[None,:]>ids[:,None]
        g=z.sigmoid()
        later_expected=(g*after[:,None,:]).sum(-1)
        survival=(torch.nn.functional.logsigmoid(-z)*after[:,None,:]).sum(-1).exp()
        blocks.append(torch.stack((captured,g[torch.arange(len(h)),:,ids],later_expected,survival,1-resp.sum(-1)),dim=1))
    t=torch.cat(blocks).cpu()
    return {k:v.tolist() for k,v in zip(["weight_correct_row","correct_gate","expected_writes_after",
               "survival_after","unused"],t.mean(0))}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--out",type=Path,default=Path("results/edit"))
    p.add_argument("--seed",type=int,default=2280)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--device",default="cpu")
    p.add_argument("--sweep",choices=["scale","bias","position"],default="scale")
    p.add_argument("--scales",type=float,nargs="+",default=[1.,1.5,2.,3.,5.,10.])
    a=p.parse_args()
    base=load(a.path,a.device)
    ds={key:data(a.seed,key,a.n) for key in
        ("common","cross","ellipsis","offer","now","first","list16","long_context","distant")}
    a.out.mkdir(exist_ok=True,parents=True)
    table=[]
    options=dict(scale=[(s,0.,0.) for s in a.scales],
                 bias=[(s,b,0.) for s in [1.,2.,4.] for b in [-3.,-2.,-1.,0.,1.,2.]],
                 position=[(s,0.,o) for s in [1.,2.] for o in [-4.,-2.,0.,2.,4.]])
    for s,b,o in options[a.sweep]:
        model=install(copy.deepcopy(base),s,b,o).eval()
        info=dict(scale=s,shift=b,order=o,seed=a.seed)
        info["distant_trace"]=trace(model,ds["distant"])
        info["scores"]={k:teacher(model,v) for k,v in ds.items()}
        info["mean_em"]=mean(x["em"] for x in info["scores"].values())
        table.append(info)
        print(a.path.stem,s,b,o,round(info["mean_em"],5),{k:round(z["em"],3) for k,z in info["scores"].items()},flush=True)
        print("correct", [round(x,4) for x in info["distant_trace"]["weight_correct_row"]],flush=True)
        (a.out/f"{a.path.stem}-{a.sweep}.json").write_text(json.dumps(table,indent=2)+"\n")


if __name__=="__main__":
    main()
