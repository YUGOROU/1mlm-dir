"""A one-step REINFORCE experiment with paired uniform-search budgets."""
from __future__ import annotations
import argparse
import itertools
import json
import math
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch

from .experiment import Config,fit,teacher
from .episodes import challenge
from .language import ORDERS

ACTIONS = [f"{u}-{a}" for u,a in itertools.product(ORDERS,repeat=2)]


def features():
    x=[]
    for action in ACTIONS:
        u,a=action.split("-")
        row=[int(v[i]==c) for v in (u,a) for i in range(4) for c in "ASRV"]
        row += [int(u.index(c)==a.index(c)) for c in "ASRV"]
        x.append(row)
    return torch.tensor(x,dtype=torch.float64)


def search_suites(seed,n=48):
    rng=random.Random(seed)
    return {key:challenge(rng,key,n//2 if key in ("now","first") else n)
            for key in ("common","cross","multi","ellipsis","now","first")}


def quality(metrics):
    return mean(1.5*v["em"]-v["nats_per_clause"] for v in metrics.values())


def trial(code,net_seed,data_seed,suites,steps,batch,device):
    # Reinitialise all model and optimizer state on every draw, duplicates too.
    cfg=Config("scan",grammar=code,size="micro")
    m,info=fit(cfg,net_seed,steps,batch,device,proxy=True,stream_seed=data_seed)
    ev={k:teacher(m,v) for k,v in suites.items()}
    return dict(code=code,score=quality(ev),metrics=ev,params=info["params"]["total"],
                positions=info["decoder_positions"],targets=info["targets"],seconds=info["train_seconds"])


def explore(rep,steps,batch,rounds,group,device,out):
    net_seed,data_seed,val_seed=31000+rep,41000+rep,51000+rep
    ds=search_suites(val_seed)
    gen=torch.Generator().manual_seed(61000+rep)
    x=features()
    theta=torch.nn.Parameter(.01*torch.randn(x.shape[1],dtype=x.dtype,generator=gen))
    opt=torch.optim.Adam([theta],lr=.18)
    report=dict(rep=rep,net_seed=net_seed,data_seed=data_seed,val_seed=val_seed,steps=steps,
                batch=batch,rounds=rounds,group=group,device=device,torch=torch.__version__,
                trajectory=[],init=theta.detach().tolist())
    f=out/f"rep-{rep:02d}.json"
    for i in range(rounds):
        log_probs=(x@theta).log_softmax(0)
        p=log_probs.exp()
        entropy=-(p*log_probs).sum()
        detail=dict(round=i,policy_entropy=float(entropy.detach()))
        for who,q in (("reinforce",p.detach()),("uniform",torch.full_like(p,1/len(p)))):
            ids=torch.multinomial(q,group,replacement=True,generator=gen)
            details=[]
            for idx in ids:
                z=trial(ACTIONS[int(idx)],net_seed,data_seed,ds,steps,batch,device)
                details.append(z)
                print(rep,i,who,z["code"],round(z["score"],3),round(z["seconds"],1),flush=True)
            detail[who]=details
            if who=="reinforce":
                rewards=torch.tensor([z["score"] for z in details],dtype=x.dtype)
                adv=(rewards-rewards.mean())/rewards.std(unbiased=False).clamp_min(.02)
                loss=-(log_probs[ids]*adv).mean()-.03*entropy
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        detail["theta"]=theta.detach().tolist()
        report["trajectory"].append(detail)
        temp=f.with_suffix(".tmp")
        temp.write_text(json.dumps(report,indent=1)+"\n")
        temp.replace(f)
    tests=[z for e in report["trajectory"] for k in ("reinforce","uniform") for z in e[k]]
    assert len(set((z["positions"],z["targets"],z["params"]) for z in tests))==1
    return report


def winners(report):
    return {k:max((z for g in report["trajectory"] for z in g[k]),key=lambda z:z["score"])
            for k in ("reinforce","uniform")}


def confirm(out,reps,device):
    # Independent initializations and scoring, common to all chosen designs.
    reports=[json.loads((out/f"rep-{rep:02d}.json").read_text()) for rep in reps]
    best=[{k:v["code"] for k,v in winners(z).items()} for z in reports]
    assert all(len(z["trajectory"])==z["rounds"] for z in reports)
    chosen=list(dict.fromkeys(["ASRV-ASRV"]+[c for b in best for c in b.values()]+
                              random.Random(83077).sample(ACTIONS,6)))
    test=dict(winners=best,chosen=chosen,trials=[])
    for rep in range(3):
        suites=search_suites(84000+rep,96)
        for code in chosen:
            it=trial(code,82000+rep,83000+rep,suites,reports[0]["steps"],
                     reports[0]["batch"],device)
            test["trials"].append(dict(rep=rep,**it))
            print("confirmation",rep,code,round(it["score"],4),flush=True)
            (out/"confirm.json").write_text(json.dumps(test,indent=1)+"\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=224)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--rounds",type=int,default=6)
    p.add_argument("--group",type=int,default=6)
    p.add_argument("--reps",type=int,nargs="+",default=list(range(6)))
    p.add_argument("--out",type=Path,default=Path("results/search"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--confirm",action="store_true")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.confirm:
        confirm(a.out,a.reps,a.device)
    else:
        for rep in a.reps:
            explore(rep,a.steps,a.batch,a.rounds,a.group,a.device,a.out)


if __name__=="__main__":
    main()
