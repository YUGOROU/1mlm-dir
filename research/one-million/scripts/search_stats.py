"""Paired, equal-budget language search. No fitting from reported test metrics."""
from __future__ import annotations
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np


def exchange(diff):
    # A descriptive two-sided sign permutation, conditional on symmetry.
    d=np.asarray(diff,dtype=float)
    signs=np.array(list(product([-1,1],repeat=len(d))),dtype=float)
    p=(np.abs(signs@d)>=abs(d.sum())-1e-10).mean()
    return dict(mean_delta=float(d.mean()),each=d.tolist(),positive=int(sum(d>1e-12)),
                negative=int(sum(d< -1e-12)),two_sided_sign_flip=float(p))


def ranks(x):
    a=np.asarray(x,dtype=float)
    return (a[None,:]<a[:,None]).sum(1)+.5*(a[None,:]==a[:,None]).sum(1)


def correlation(x,y):
    a,b=ranks(x),ranks(y)
    a=a-a.mean()
    b=b-b.mean()
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    if denom<1e-12:
        return None
    return float((a@b)/denom)


def policies(src,winners,chosen):
    algorithms=["reinforce","uniform"]
    rows=[]
    effects={k:[] for k in ("early","last","mean","best")}
    positions=defaultdict(list)
    for i,w in enumerate(winners):
        d=json.loads((src/f"rep-{i:02}.json").read_text())
        traj=d["trajectory"]
        assert len(traj)==6
        row=dict(rep=i,rounds=len(traj),entropy=[r["policy_entropy"] for r in traj])
        draws=[]
        for name in algorithms:
            runs=[[z for z in g[name]] for g in traj]
            gen=[mean(r["score"] for r in items) for items in runs]
            trials=sum(runs,[])
            assert len(trials)==36
            draws+=trials
            winner=max(trials,key=lambda z:z["score"])
            assert w[name]==winner["code"] and winner["code"] in chosen
            s=[r["score"] for r in trials]
            row[name]=dict(early=gen[0],last=gen[-1],mean=mean(s),best=max(s),winner=w[name],
                           distinct=len({x["code"] for x in trials}),generations=gen)
            if name=="uniform":
                for pos in range(4):
                    matched=[x["score"] for x in trials if x["code"].split("-")[1][pos]=="A"]
                    positions[pos].append(dict(n=len(matched),mean=mean(matched) if matched else None))
        assert len(set((z["positions"],z["targets"],z["params"]) for z in draws))==1
        row["positions"]=draws[0]["positions"]
        row["targets"]=draws[0]["targets"]
        row["params"]=draws[0]["params"]
        row["trial_seconds"]=sum(z["seconds"] for z in draws)
        for k in effects:
            effects[k].append(row["reinforce"][k]-row["uniform"][k])
        rows.append(row)
    table={k:{metric:mean(r[k][metric] for r in rows) for metric in (*effects.keys(),"distinct")}
           for k in algorithms}
    position={str(k+1):dict(n=sum(u["n"] for u in v),mean=mean(u["mean"] for u in v if u["n"]))
              for k,v in positions.items()}
    return dict(repetitions=rows,avg=table,paired={k:exchange(v) for k,v in effects.items()},
                act_position_uniform=position)


def compare(values,winners):
    s={k:[values[w[k]] for w in winners] for k in ("reinforce","uniform")}
    return dict(baseline=values["ASRV-ASRV"],reinforce=mean(s["reinforce"]),
                uniform=mean(s["uniform"]),paired=exchange([a-b for a,b in zip(s["reinforce"],s["uniform"])]),
                first=max(values,key=values.get),scores=values)


def collect(root,transfer):
    src=root/"search"
    cf=json.loads((src/"confirm.json").read_text())
    winners=cf["winners"]
    codes=cf["chosen"]
    tests=defaultdict(list)
    for r in cf["trials"]:
        tests[r["code"]].append(r["score"])
    assert all(len(tests[k])==3 for k in codes)
    assert set(codes)==set(tests)
    first={k:mean(tests[k]) for k in codes}
    report=dict(candidates=codes,selected=winners,
                discovery=policies(src,winners,codes),confirmation=compare(first,winners))
    if not transfer:
        return report
    vals=defaultdict(dict)
    by_seed=defaultdict(dict)
    for k in codes:
        agg=defaultdict(list)
        for seed in (551,552):
            d=json.loads((root/"transfer"/f"s{seed}-{k}.json").read_text())
            assert (d["steps"],d["batch"])==(1344,16)
            assert d["cfg"]["grammar"]==k
            by_seed[seed][k]=[d[tag] for tag in ("decoder_positions","targets","params","stream_seed")]
            for i,entry in enumerate(d["curve"]):
                for metric in ("reward","em"):
                    agg[metric+str(entry["step"])].append(entry[metric])
            agg["extra"].append(d["em_extra"])
        for metric,v in agg.items():
            vals[metric][k]=mean(v)
    for key,items in by_seed.items():
        assert all(v==items[codes[0]] for v in items.values())
    report["transfer"]={k:dict(rank_correlation=correlation(list(first.values()),[v[c] for c in codes]),
                               **compare(v,winners)) for k,v in vals.items()}
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--search-only",action="store_true")
    a=p.parse_args()
    stats=collect(a.root,not a.search_only)
    print("avg",stats["discovery"]["avg"],"positions",stats["discovery"]["act_position_uniform"])
    for k,v in stats["discovery"]["paired"].items():
        print(k,round(v["mean_delta"],4),v["positive"],v["two_sided_sign_flip"])
    for k,v in [("confirm",stats["confirmation"]),*stats.get("transfer",{}).items()]:
        print(k,v.get("rank_correlation"),v["first"],*[round(v[h],4) for h in ("baseline","reinforce","uniform")],
              v["paired"]["positive"],v["paired"]["two_sided_sign_flip"])
    name="discovery" if a.search_only else "search_summary"
    (a.root/(name+".json")).write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":
    main()
