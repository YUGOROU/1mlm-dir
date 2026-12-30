"""Synthetic dialogue training and development. No test runs on import."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import json
import random
import time
from pathlib import Path
from statistics import mean

import torch

from . import language as L
from .episodes import train_batch,challenge
from .memory import Config, make, input_tensors, targets, shifted, token_loss
from .net import counts, schedule, update


def batches(ds,n):
    groups=defaultdict(list)
    for i,e in enumerate(ds):
        groups[len(e.history),len(e.user)].append((i,e))
    for key,g in groups.items():
        for i in range(0,len(g),n):
            yield g[i:i+n]


def encode(batch,grammar,device):
    h,u=input_tensors([e.observable() for e in batch],grammar,device)
    return h,u,targets([e.target for e in batch],grammar,device)


@torch.inference_mode()
def teacher(model,ds,b=32):
    """Greedy exact match via the first difference; not tokenwise rollout scores."""
    model.eval()
    dev=next(model.parameters()).device
    totals=Counter()
    for g in batches(ds,b):
        h,u,y=encode([x[1] for x in g],model.grammar,dev)
        p=model.prob(model.prepare(h,u),shifted(y))
        nll=token_loss(p,y)
        pred=p.argmax(-1)
        totals["n"]+=len(y)
        totals["sum_nll"]+=nll.sum().item()
        totals["units"]+=(y==L.END).sum().item() + ((y!=L.PAD)&(y!=L.END)).sum().item()/4
        totals["clauses"]+=((y!=L.PAD)&(y!=L.END)).sum().item()/4
        totals["ok"]+=((y==pred)|(y==L.PAD)).all(1).sum().item()
        totals["first_clause"]+=(y[:,:4]==pred[:,:4]).all(1).sum().item()
    return dict(n=totals["n"],em=totals["ok"]/totals["n"],
                first=totals["first_clause"]/totals["n"],
                nats_per_clause=totals["sum_nll"]/totals["clauses"],
                nats_per_reply=totals["sum_nll"]/totals["n"])


def dev_suites(seed=6,n=128):
    rng=random.Random(11000+seed)
    return {name:challenge(rng,name,n) for name in
            ["common","multi","cross","ellipsis","now","first","offer","list8"]}


def fit(cfg,seed,steps,b,device="cpu",log=0,suites=None,proxy=False,mid=None,stream_seed=None,lr=None):
    seed_data=stream_seed if stream_seed is not None else 215000+seed
    rng=random.Random(seed_data)
    torch.manual_seed(seed)
    model=make(cfg).to(device)
    peak=lr if lr is not None else (.003 if proxy else .0018)
    opt=torch.optim.AdamW(model.parameters(),lr=peak,betas=(.9,.98),weight_decay=.03)
    warm=min(160,steps//10)
    curve=[]
    t0=time.perf_counter()
    npos,ntargets,nclauses=0,0,0
    nl,words=0.,0
    for i in range(steps):
        model.train()
        batch=train_batch(rng,b,proxy=proxy)
        h,u,y=encode(batch,model.grammar,device)
        nll=model.nll(h,u,y)
        n=y.ne(L.PAD).sum()
        loss=nll.sum()/n
        update(model,opt,loss,schedule(i,steps,warm,peak))
        nl+=nll.detach().sum().item()
        words+=n.item()
        ntargets+=n.item()
        nclauses+=(n.item()-b)//4
        npos+=b*(y.size(1)+(4*h.size(1)+4*u.size(1)+2 if cfg.kind.startswith("flat") else 0))
        if (log and (i+1)%log==0) or i==steps-1:
            row=dict(step=i+1,train_nll_token=nl/words,elapsed=time.perf_counter()-t0)
            if suites:
                row["dev"]={k:teacher(model,ds) for k,ds in suites.items()}
            if log:
                print(cfg.kind,seed,i+1,round(row["train_nll_token"],4),
                      int(row["elapsed"]),{k:round(v["em"],3) for k,v in row.get("dev",{}).items()},flush=True)
            curve.append(row)
            if mid:
                mid(model,row)
            nl,words=0.,0
    info=dict(cfg=cfg.to_dict(),seed=seed,stream_seed=seed_data,device=device,torch=torch.__version__,
              steps=steps,batch=b,peak=peak,warmup=warm,proxy=proxy,params=counts(model),
              decoder_positions=npos,targets=ntargets,reply_clauses=nclauses,
              train_seconds=time.perf_counter()-t0,curve=curve)
    return model.eval(),info


def load(path,device="cpu"):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    m=make(Config(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    return m.to(device).eval()


def save(path,model):
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(cfg=model.cfg.to_dict(),state=model.state_dict()),path)


def name(cfg,seed):
    return f"{cfg.kind}-{cfg.size}-{cfg.grammar}-r{cfg.loops}-s{seed}"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("results/dialogue"))
    p.add_argument("--work",type=Path,default=Path("work/dialogue"))
    p.add_argument("--kind",nargs="+",default=["scan"])
    p.add_argument("--grammar",nargs="+",default=["ASRV-ASRV"])
    p.add_argument("--size",default="full")
    p.add_argument("--steps",type=int,default=2400)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--seeds",type=int,nargs="+",default=[31])
    p.add_argument("--log",type=int,default=400)
    p.add_argument("--dev",type=int,default=96)
    p.add_argument("--lr",type=float,default=None)
    p.add_argument("--loops",type=int,default=1)
    p.add_argument("--device",default="cpu")
    p.add_argument("--dropout",type=float,default=.025)
    p.add_argument("--proxy",action="store_true")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    suites=dev_suites(n=a.dev) if a.dev else None
    for seed in a.seeds:
        for g in a.grammar:
            for k in a.kind:
                cfg=Config(k,g,a.size,a.loops,a.dropout)
                run=name(cfg,seed)
                print(run,flush=True)
                model,stats=fit(cfg,seed,a.steps,a.batch,a.device,log=a.log,suites=suites,
                                proxy=a.proxy,lr=a.lr)
                print(stats["params"],flush=True)
                (a.out/f"{run}.json").write_text(json.dumps(stats,indent=2)+"\n")
                save(a.work/f"{run}.pt",model)


if __name__=="__main__":
    main()
