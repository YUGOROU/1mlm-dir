"""Compare search algorithms by replaying an independently trained finite grid.

The only feedback a controller receives is reward(spec) from seed 121 dev.
Held conditions and the second seed are looked up after the choices freeze.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from .comparison_code import SCHEMES,SIZES,Scheme,HAND

NAMES=[Scheme(spec).name for spec in SCHEMES]
TRIALS=("uniform","unique","greedy","reinforce","joint")
BUDGET=(24,48)
GROUP=6
RATE=.55
ENTROPY=.005


def probs(logits):
    p=np.exp(logits-np.max(logits))
    return p/p.sum()


def gradient(logits,picks,rewards):
    """Leave-one-out REINFORCE gradient plus entropy derivative."""
    p=probs(logits)
    value=rewards-rewards.mean()
    score=np.eye(len(p))[picks]-p
    grad=(score*value[:,None]).sum(axis=0)/(len(value)-1)
    d_ent=-p*(np.log(p)-p@np.log(p))
    return grad+ENTROPY*d_ent


def run(reward,method,rep,budget=max(BUDGET)):
    """Query only observed choices. Each possible draw counts towards budget."""
    rng=np.random.default_rng(1509000+rep)
    draws=rng.random(budget)
    keys=[]
    values=[]
    winner=[]
    best=None
    high=-np.inf

    def take(i):
        nonlocal best,high
        v=reward(int(i))
        keys.append(int(i))
        values.append(float(v))
        if v>high:
            best=int(i)
            high=v
        winner.append(best)
        return v

    if method=="uniform":
        for x in draws:
            take(x*len(NAMES))
    elif method=="unique":
        unseen=list(range(len(NAMES)))
        for x in draws:
            take(unseen.pop(int(x*len(unseen))))
    elif method=="greedy":
        take(draws[0]*len(NAMES))
        for x in draws[1:]:
            rest=[k for k,q in enumerate(SCHEMES) if sum(u!=v for u,v in zip(SCHEMES[best],q))==1]
            take(rest[int(x*len(rest))])
    elif method in ("reinforce","joint"):
        dims=SIZES if method=="reinforce" else (SIZES[0]*SIZES[1],*SIZES[2:])
        assert budget%GROUP==0
        logits=[np.zeros(k) for k in dims]
        m=[np.zeros(k) for k in dims]
        v=[np.zeros(k) for k in dims]
        for iteration,row in enumerate(draws.reshape(-1,GROUP),1):
            # Inverse CDF couples the initial six random choices across policies.
            p=np.array([1.])
            for z in logits:
                p=np.multiply.outer(p,probs(z)).reshape(-1)
            cumul=p.cumsum()
            cumul[-1]=1.
            selected=np.searchsorted(cumul,row,side="right")
            vals=np.array([take(i) for i in selected])
            for k,acts in enumerate(np.unravel_index(selected,dims)):
                g=gradient(logits[k],acts,vals)
                m[k]=.9*m[k]+.1*g
                v[k]=.999*v[k]+.001*g*g
                logits[k]+=RATE*(m[k]/(1-.9**iteration))/(np.sqrt(v[k]/(1-.999**iteration))+1e-8)
    else:
        raise ValueError(method)
    assert len(keys)==len(values)==len(winner)==budget
    return np.array(keys),np.array(values),np.array(winner)


def transfer(dev,chosen):
    """Predeclared: optimum, run 0 independent policy, hand rule, minimum."""
    return dict(top=NAMES[int(np.argmax(dev))],
                policy=NAMES[int(chosen["reinforce"][0,-1])],reference=HAND,
                bottom=NAMES[int(np.argmin(dev))])


def grid(path):
    s=json.loads(path.read_text())
    assert list(s["results"])==s["setup"]["names"]==NAMES
    return s["setup"],s["results"]


def summarize(r,idx):
    z={}
    for tag in ("dev","held","long","both"):
        v=np.array([r[k][tag]["both"] for k in NAMES])
        z[tag]=dict(rate=float(v[idx].mean()),min=float(v[idx].min()),max=float(v[idx].max()))
    return z


def analyse(a):
    setup,r=grid(a.source)
    vals=np.array([r[k]["dev"]["reward"] for k in NAMES])
    obs={}
    arrays={}
    for name in TRIALS:
        visits,rewards,leaders=map(np.stack,zip(*(run(vals.__getitem__,name,j) for j in range(a.reps))))
        arrays.update({name+"_index":visits,name+"_rewards":rewards,name+"_leader":leaders})
        obs[name]=leaders
    selected=transfer(vals,obs)
    z=dict(conditions={k:v for k,v in setup.items() if k!="names"},
           languages=len(NAMES),trials=a.reps,budgets=BUDGET,group=GROUP,
           lr=RATE,entropy=ENTROPY,selected=selected,
           landscape={},reports={},exemplars={})
    common={"fit":r}
    if a.test:
        t,s=grid(a.test)
        assert t["seed"]!=setup["seed"]
        for k in ("mode","lr","n","steps","batch"):
            assert setup[k]==t[k]
        common["transfer"]=s
    for label,table in common.items():
        z["landscape"][label]=summarize(table,np.arange(len(NAMES)))
        z["exemplars"][label]={k:table[nm] for k,nm in selected.items()}
    for name in TRIALS:
        z["reports"][name]={}
        for budget in BUDGET:
            ids=obs[name][:,budget-1]
            visits=arrays[name+"_index"][:,:budget]
            scores=vals[ids]
            gap=vals.max()-scores
            z["reports"][name][budget]=dict(dev=float(scores.mean()),regret=float(gap.mean()),
                    exact_optimum=float((gap==0).mean()),within_one_pt=float((gap<=.01).mean()),
                    distinct=float(np.mean([len(set(x)) for x in visits])),
                    evaluation={k:summarize(table,ids) for k,table in common.items()},
                    first_trajectory=[NAMES[i] for i in visits[0]],chosen=[NAMES[i] for i in ids])
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/"summary.json").write_text(json.dumps(z,indent=2)+"\n")
    np.savez_compressed(a.out/"search.npz",**arrays)
    print(selected)
    for k,row in z["reports"].items():
        print(k,[round(row[b]["regret"],4) for b in BUDGET])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path("results/compare-proxy/shift-s121.json"))
    p.add_argument("--test",type=Path)
    p.add_argument("--reps",type=int,default=128)
    p.add_argument("--out",type=Path,default=Path("results/compare-search"))
    analyse(p.parse_args())


if __name__=="__main__":
    main()
