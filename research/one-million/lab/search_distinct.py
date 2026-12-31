"""REINFORCE on not-yet-evaluated grammars, with optional control variates.

The reward callback is the only view of the proxy outcomes during search.
The ridge model is fit only to previously observed choices. Its expectation
under the current policy, not the observed rewards of unseen designs, is
computed exactly. The objective is the next draw on the remaining support.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

from . import comparison_rl as R

X=np.column_stack([np.eye(n)[np.array(R.SCHEMES)[:,i]] for i,n in enumerate(R.SIZES)])
EXTRA=("distinct","corrected","ucb")
ALL=("unique","reinforce","joint")+EXTRA


def conditional(w,ids):
    f=X[ids]
    z=f@w
    p=R.probs(z)
    return f,p,z


def gradient(w,ids,j,reward,proxy,beta=R.ENTROPY):
    """j indexes ids. Estimate the gradient of E_p[r] plus entropy."""
    f,p,z=conditional(w,ids)
    delta=f-p@f
    return (reward-proxy[j])*delta[j]+(p*(proxy-beta*z))@delta


def regression(keys,rewards):
    if len(keys)==0:
        return np.zeros(len(X)),np.ones(len(X))
    f=X[keys]
    center=f.mean(0)
    x=f-center
    y=np.array(rewards)-np.mean(rewards)
    inverse=np.linalg.inv(x.T@x+np.eye(f.shape[1]))
    slope=inverse@(x.T@y)
    table=X-center
    pred=table@slope+np.mean(rewards)
    std=np.sqrt(1./len(keys)+np.sum((table@inverse)*table,1))
    return pred,std


def search(reward,method,rep,budget=max(R.BUDGET)):
    if method not in EXTRA:
        return R.run(reward,method,rep,budget)
    assert budget%R.GROUP==0 and budget<=len(X)
    draws=np.random.default_rng(1509000+rep).random(budget)
    keys=[]
    values=[]
    leaders=[]
    available=np.ones(len(X),dtype=bool)
    w,m,v=np.zeros((3,X.shape[1]))
    for iteration,group in enumerate(draws.reshape(-1,R.GROUP),1):
        estimate,_=regression(keys,values) if method=="corrected" else (
            np.full(len(X),np.mean(values) if values else 0.),None)
        batch=[]
        for draw in group:
            ids=np.flatnonzero(available)
            if method=="ucb" and len(keys)>=R.GROUP:
                center,std=regression(keys,values)
                upper=(center+.35*std)[ids]
                top=np.flatnonzero(np.isclose(upper,upper.max(),rtol=0,atol=1.e-12))
                j=top[int(draw*len(top))]
            elif iteration==1:
                j=int(draw*len(ids))
            else:
                _,p,_=conditional(w,ids)
                cdf=p.cumsum()
                cdf[-1]=1.
                j=np.searchsorted(cdf,draw,side="right")
            k=int(ids[j])
            score=float(reward(k))
            if method!="ucb":
                batch.append(gradient(w,ids,j,score,estimate[ids]))
            available[k]=False
            keys.append(k)
            values.append(score)
            leaders.append(keys[int(np.argmax(values))])
        if method!="ucb":
            g=np.mean(batch,axis=0)
            m=.9*m+.1*g
            v=.999*v+.001*g*g
            w+=R.RATE*(m/(1-.9**iteration))/(np.sqrt(v/(1-.999**iteration))+1.e-8)
    return np.asarray(keys),np.asarray(values),np.asarray(leaders)


def paired(x,y,seed=175141):
    d=np.asarray(x)-np.asarray(y)
    rng=np.random.default_rng(seed)
    est=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
    lo,hi=np.quantile(est,[.025,.975])
    return dict(n=len(d),wins=int((d>0).sum()),losses=int((d<0).sum()),
                difference=float(d.mean()),low=float(lo),high=float(hi))


def landscape(t):
    names=np.array(R.NAMES)
    spec=np.array(R.SCHEMES)
    groups={
        "same_order":spec[:,0]==spec[:,1],"positive_first":np.char.startswith(names,"G"),
        "recycle_good":spec[:,3]==1,"recycle_bad":spec[:,4]==1,
        "distinct_roles":spec[:,2]==1}
    # Ordered pairs of identical *roles* and *symbols*, ignoring absolute ID.
    adj=[]
    for s in R.SCHEMES:
        lang=R.Scheme(s)
        u=lang.encode(307,0,3)
        v=lang.encode(307,0,3,True)
        adj.append(bool(set(zip(u,u[1:]))&set(zip(v,v[1:]))))
    groups["shared_bigram"]=np.asarray(adj)
    stats={}
    for key in ("dev","held","long","both"):
        acc=np.asarray([t[name][key]["both"] for name in R.NAMES])
        stats[key]=dict(mean=float(acc.mean()),perfect=int((acc==1).sum()),
                        zero=int((acc==0).sum()),by_factor={})
        for k,mask in groups.items():
            stats[key]["by_factor"][k]=dict(on=float(acc[mask].mean()),off=float(acc[~mask].mean()),
                                            size=int(mask.sum()))
        for i,label in enumerate(("code_order","answer_order","flags")):
            sub={}
            for x in sorted({p.split(".")[i] for p in R.NAMES}):
                mask=[name.split(".")[i]==x for name in R.NAMES]
                sub[x]=float(acc[mask].mean())
            stats[key][label]=sub
    return stats


def compare(a,r,b,s,reps,methods=ALL):
    assert a["seed"]!=b["seed"]
    for k in ("mode","n","lr","steps","batch","parameters","names"):
        assert a[k]==b[k]
    dev=np.array([r[x]["dev"]["reward"] for x in R.NAMES])
    visits={}
    leaders={}
    for name in methods:
        arrays=map(np.stack,zip(*(search(dev.__getitem__,name,j) for j in range(reps))))
        visits[name],_,leaders[name]=arrays
    # Only from this point on are any OOD scores accessed.
    other={k:np.array([s[x][k]["both"] for x in R.NAMES]) for k in ("dev","held","long","both")}
    report=dict(mode=a["mode"],source=a["seed"],test=b["seed"],repetitions=reps,
                parameters=a["parameters"],fit_landscape=landscape(r),
                champion=R.NAMES[dev.argmax()],best_dev=float(dev.max()),
                champion_transfer={k:float(v[dev.argmax()]) for k,v in other.items()},budgets={})
    logs={}
    for cap in R.BUDGET:
        trace={}
        table={}
        for name in methods:
            chosen=leaders[name][:,cap-1]
            rates={k:v[chosen] for k,v in other.items()}
            gap=dev.max()-dev[chosen]
            trace[name]=dict(reward=dev[chosen],**rates)
            table[name]=dict(regret=float(gap.mean()),exact_best=float(np.mean(gap==0)),
                             near_best=float(np.mean(gap<=.01)),distinct=float(np.mean(
                               [len(set(x)) for x in visits[name][:,:cap]])),
                             transfer={k:float(x.mean()) for k,x in rates.items()})
        diffs={f"{k}_minus_{j}":{col:paired(trace[k][col],trace[j][col]) for col in ("reward","held","both")}
               for j in ("unique","reinforce") for k in methods if j in methods and k!=j}
        report["budgets"][cap]=dict(table=table,paired=diffs)
    for k in methods:
        logs[k+"_visited"]=visits[k]
        logs[k+"_winner"]=leaders[k]
    return report,logs


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--grid",type=Path,default=Path("results/compare-proxy"))
    p.add_argument("--out",type=Path,default=Path("results/search-distinct"))
    p.add_argument("--seeds",type=int,nargs=2,default=[141,142])
    p.add_argument("--modes",nargs="+",choices=("shift","pointer"),default=["shift","pointer"])
    p.add_argument("--reps",type=int,default=128)
    p.add_argument("--original",action="store_true",help="Original 121→122 comparison only, without later proposals")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    jobs=([("shift",121,122)] if a.original else
          [(k,i,j) for k in a.modes for i,j in (a.seeds,a.seeds[::-1])])
    for mode,i,j in jobs:
        first=R.grid(a.grid/f"{mode}-s{i}.json")
        second=R.grid(a.grid/f"{mode}-s{j}.json")
        result,arr=compare(*first,*second,a.reps,R.TRIALS if a.original else ALL)
        name=f"{mode}-{i}-{j}"
        (a.out/(name+".json")).write_text(json.dumps(result,indent=2)+"\n")
        np.savez_compressed(a.out/(name+".npz"),**arr)
        print(name,[(k,round(v["regret"],4),round(v["transfer"]["both"],4))
                    for k,v in result["budgets"][48]["table"].items()],flush=True)


if __name__=="__main__":
    main()
