"""Small independent learners for an exhaustive, replayable language search.

The only task here is to emit three symbols. The proxy is given a question
type and oracle records. End-to-end Japanese results require a separate fit.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import torch
from torch import nn
from .comparison_code import ATTRIBUTES,SCHEMES,Scheme,withheld
from .net import Core,counts,schedule,update
from .spoken import SpanHead,SpokenLM

ORIGIN=16
REG=40
VOC=72


class Proxy(SpokenLM):
    def __init__(self,mode="shift"):
        nn.Module.__init__(self)
        self.mode=mode
        self.core=Core(VOC,32,2,64,2,1,.02)
        self.head=SpanHead(32,mode)


def draws(rng,n,topics=2,held=False):
    # A row is [[r1,g1,b1],[r2,g2,b2],...,query]. One row per
    # counterfactual. Siblings differ only in the priority and target.
    rows=[]
    for i in range(n):
        registers=rng.sample(range(REG,VOC),topics)
        goals=rng.sample(range(ATTRIBUTES),topics)
        proposals=[]
        for k,(q,g) in enumerate(zip(registers,goals)):
            b=rng.choice([t for t in range(ATTRIBUTES) if t!=g and withheld(g,t)==held])
            proposals.append([q,g,b])
        for z in rng.sample(proposals,2):
            rows.append([*proposals,z])
    return torch.tensor(rows,dtype=torch.long)


def compile_cases(rows,lang):
    leading=rows.shape[:-2]
    flat=rows.flatten(0,-3)
    n=len(flat)
    def fixed(v):
        return torch.tensor(v,dtype=torch.long).expand(n,-1)
    def codes(values,answer):
        order,off=lang.structure(answer,ORIGIN)
        return values[...,["RGB".index(c) for c in order]]+torch.tensor([off[c] for c in order])
    old=codes(flat[:,:-1],False)
    target=codes(flat[:,-1],True)
    k=old.shape[1]
    # The only vocabulary common to the question and proposal is control
    # symbols. Even a matched goal is never literally present in the request.
    hist=torch.cat((fixed([3,2,4,5,6,7])[:,None].expand(-1,k,-1),old,
                    fixed([5,2])[:,None].expand(-1,k,-1)),2).flatten(1)
    x=torch.cat((fixed([1]),hist,fixed([3]),flat[:,-1,1:2]+10,
                 fixed([2,4,5,6,8]),target[:,:2]),1)
    return x.reshape(*leading,-1),target.reshape(*leading,-1)


def panel(seed,n):
    ds={}
    for j,(name,k,ho) in enumerate((("dev",2,False),("held",2,True),
                                    ("long",3,False),("both",3,True))):
        ds[name]=draws(random.Random(1508200+seed+17*j),n,k,ho)
    return ds


def dataset(seed,steps,batch):
    assert batch%2==0
    r=random.Random(1507000+seed)
    return draws(r,steps*batch//2).reshape(steps,batch,3,3)


def identity(rows):
    return hashlib.sha256(rows.numpy().tobytes()).hexdigest()


@torch.inference_mode()
def evaluate(net,raw,lang,device):
    x,y=[t.to(device) for t in compile_cases(raw,lang)]
    p=torch.cat([net(z)[:,-3:] for z in x.split(48)])
    correct=p.argmax(-1).eq(y)
    # Equality of all predicted tokens under teacher forcing is equivalent
    # to the exact triple under greedy generation, by induction on length.
    valid=correct.all(-1)
    both=valid.reshape(-1,2).all(-1)
    err=-p.gather(2,y[...,None]).squeeze(-1).clamp_min(1e-30).log()
    order,_=lang.structure(True,ORIGIN)
    fields={c:float(correct[:,j].double().mean()) for j,c in enumerate(order)}
    rate=float(both.double().mean())
    loss=float(err.double().mean())
    return dict(both=rate,exact=float(valid.double().mean()),fields=fields,nll=loss,
                reward=rate+.15*sum(fields.values())/3-.05*loss)


def experiment(train,tests,lang,a):
    x,y=[z.to(a.device) for z in compile_cases(train,lang)]
    torch.manual_seed(1506000+a.seed)
    net=Proxy(a.mode).to(a.device)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,betas=(.9,.98),weight_decay=.01,foreach=True)
    metrics={}
    for i,(u,t) in enumerate(zip(x,y)):
        p=net(u)[:,-3:]
        loss=-p.gather(2,t[...,None]).squeeze(-1).clamp_min(1e-30).log().mean()
        update(net,opt,loss,schedule(i,a.steps,min(20,a.steps//8),a.lr))
        if i+1==a.steps//2:
            net.eval()
            metrics["half"]=evaluate(net,tests["dev"],lang,a.device)
            net.train()
    net.eval()
    for name,rows in tests.items():
        metrics[name]=evaluate(net,rows,lang,a.device)
    return metrics


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["pointer","shift"],default="shift")
    p.add_argument("--names",nargs="*")
    p.add_argument("--steps",default=448,type=int)
    p.add_argument("--seed",default=121,type=int)
    p.add_argument("--n",default=64,type=int)
    p.add_argument("--batch",default=16,type=int)
    p.add_argument("--lr",default=.004,type=float)
    p.add_argument("--log",default=6,type=int)
    p.add_argument("--out",type=Path,default=Path("results/compare-proxy"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    train=dataset(a.seed,a.steps,a.batch)
    tests=panel(a.seed,a.n)
    names=a.names or [Scheme(spec).name for spec in SCHEMES]
    path=a.out/f"{a.mode}-s{a.seed}.json"
    setup=dict(mode=a.mode,seed=a.seed,n=a.n,lr=a.lr,batch=a.batch,steps=a.steps,
               torch=torch.__version__,device=a.device,names=names,parameters=counts(Proxy(a.mode)),
               train=identity(train),tests={k:identity(v) for k,v in tests.items()})
    z=dict(setup=setup,results={},elapsed=0.)
    if a.resume and path.exists():
        z=json.loads(path.read_text())
        assert z["setup"]==setup
    print(path,setup["parameters"],len(names),flush=True)
    start=time.perf_counter()
    old=z["elapsed"]
    for i,name in enumerate(names):
        if name in z["results"]:
            continue
        result=experiment(train,tests,Scheme.parse(name),a)
        z["results"][name]=result
        if (i+1)%a.log==0 or i+1==len(names):
            z["elapsed"]=old+time.perf_counter()-start
            tmp=path.with_suffix(".part")
            tmp.write_text(json.dumps(z,indent=2)+"\n")
            tmp.replace(path)
            scores=[v["dev"]["both"] for v in z["results"].values()]
            print(i+1,name,round(result["dev"]["both"],4),round(min(scores),4),
                  round(max(scores),4),round(z["elapsed"],2),flush=True)


if __name__=="__main__":
    main()
