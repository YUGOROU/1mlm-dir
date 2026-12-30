"""Paired dialogue bootstrap for score arrays, no stored human text.

The intervals condition on these trained networks and the sampled negative
histories. A separate leave-one-speaker-out sensitivity check drops all pairs
involving each speaker in turn, without writing speaker IDs or dialogues.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def people():
    from lab.corpora import natural,rows,digest
    lut={digest(json.dumps(d,ensure_ascii=False)):i for i,d in enumerate(rows("real","test"))}
    assert len(lut)==196
    matches={}
    for pair,d in natural():
        i=lut.get(digest(json.dumps(d,ensure_ascii=False)))
        if i is not None and i not in matches:
            matches[i]=pair
    assert set(matches)==set(lut.values())
    names=sorted({p for v in matches.values() for p in v})
    assert len(names)==16
    return np.array([[p not in matches[i] for i in range(196)] for p in names],dtype=float)


def ci(z):
    return np.quantile(z,[.025,.975],axis=0).tolist()


def results(a,b,masks=None,seed=10873,samples=5000):
    """Scores of A minus B. Re-use the exact same draws in each difference."""
    for name in ("real_chars","real_dialog","delayed_indices"):
        assert np.array_equal(a[name],b[name]),name
    n=len(np.unique(a["real_dialog"]))
    rng=np.random.default_rng(seed)
    def sum_by_conv(col):
        return np.bincount(a["real_dialog"],weights=col,minlength=n)
    words=sum_by_conv(a["real_chars"])
    num=sum_by_conv(a["real_nll"][:,0]-b["real_nll"][:,0])/math.log(2)
    retrieved=sum_by_conv(a["real_hit"]-b["real_hit"])
    size=sum_by_conv(np.ones_like(a["real_hit"]))
    assert len(size)==n
    def estimate(w):
        return np.stack(((w@num)/(w@words),(w@retrieved)/(w@size)),-1)
    estimates=estimate(np.ones(n))
    weights=rng.multinomial(n,np.full(n,1/n),size=samples)
    lo,hi=ci(estimate(weights))
    fields=("real_delta_bits_per_char","real_delta_retrieval")
    report={k:dict(estimate=float(estimates[j]),interval=[lo[j],hi[j]]) for j,k in enumerate(fields)}
    if masks is not None:
        perturbed=estimate(masks)
        for i,k in enumerate(fields):
            report[k]["omit_each_speaker_range"]=[float(perturbed[:,i].min()),float(perturbed[:,i].max())]
    hits=[x["delayed_hits"][:,1:].all(1) for x in (a,b)]
    both=hits[0].astype(float)-hits[1]
    draws=[]
    for begin in range(0,samples,128):
        ix=rng.integers(0,len(both),size=(min(128,samples-begin),len(both)))
        draws.extend(both[ix].mean(1))
    report["delayed_delta_both"]=dict(n=len(both),estimate=float(both.mean()),interval=ci(draws),
                                    gains=int((both>0).sum()),losses=int((both<0).sum()))
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("results/raw_stats.json"))
    p.add_argument("--extra",action="store_true")
    p.add_argument("--speakers",action="store_true",help="requires local raw corpus")
    a=p.parse_args()
    masks=people() if a.speakers else None
    paths={f"{k}-{part}":a.root/"spoken-eval"/f"{k}-r1-71-{part}.npz"
           for k in ("shift","base","pointer") for part in ("human","post")}
    pairs=[("shift-post","pointer-post"),("shift-post","base-post"),("pointer-post","base-post")]
    pairs+=[(k+"-post",k+"-human") for k in ("base","pointer","shift")]
    if a.extra:
        for tag in ("rename","replay","both","without-gain"):
            paths[tag]=a.root/"retaining-eval"/f"{tag}-r1-71.npz"
            pairs.append((tag,"shift-post"))
    output=dict(seed=10873,draws=5000,direction="first minus second",comparisons={})
    for l,r in pairs:
        with np.load(paths[l]) as u, np.load(paths[r]) as v:
            out=results(u,v,masks)
        print(l,"-",r,*[round(t["estimate"],5) for t in out.values()],flush=True)
        output["comparisons"][l+"_vs_"+r]=out
    a.out.write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()
