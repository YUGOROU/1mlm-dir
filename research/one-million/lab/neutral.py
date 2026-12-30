"""Apply role sharing to a reader without changing its identity circuit."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from . import language as L
from . import sessions as D
from .experiment import load
from .evaluate import data
from .lexedit import support
from .net import counts
from .repair import calibration,change
from .stress import exact_bits


@torch.no_grad()
def install(model,which="fields",freq=None):
    if which=="none":
        return model
    assert which in ("fields","output","both","shared")
    freq=freq or support()
    units=[list(L.S_RANGE),list(range(L.BASE_V,L.OPEN)),list(range(L.OPEN,L.VOCAB))]
    if which=="shared":
        units=[sum(units,[])]
    before=counts(model)["total"]
    mats=[]
    if which in ("fields","both","shared"):
        mats.append(model.read.fields.weight)
    if which in ("output","both","shared"):
        mats.append(model.core.emb.weight)
    for ids in units:
        known=[i for i in ids if freq[i]>0]
        unknown=[i for i in ids if not freq[i]]
        for w in mats:
            w[unknown]=w[known].mean(0)
    assert before==counts(model)["total"]
    return model


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("--seed",type=int,default=861145)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--edits",nargs="+",default=["none","fields","output","both","shared"])
    p.add_argument("--out",type=Path,default=Path("results/neutral"))
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    freq=support()
    story=D.scripts(a.seed,a.n,"novel")
    tests={k:data(a.seed,k,a.n) for k in ("common","cross","novel","quote","list16","ellipsis")}
    for path in a.paths:
        base=load(path)
        seed=int(path.stem.split("-s")[-1])
        if not path.name.startswith("mixed-"):
            change(base,calibration(base,seed),"quiet")
        base.read.gain_by_length=True
        report=dict(path=path.name,n=a.n,seed=a.seed,metrics={})
        arrays={}
        for edit in a.edits:
            model=install(copy.deepcopy(base),edit,freq)
            result,mask=D.structured(model,story)
            arrays["story-"+edit]=mask
            stats={}
            for k,ds in tests.items():
                z=exact_bits(model,ds,32)
                stats[k]=float(z.mean())
                arrays[k+"-"+edit]=z
            report["metrics"][edit]=dict(session=result,tests=stats,params=counts(model))
            print(path.stem,edit,result["all"],stats,flush=True)
            (a.out/(path.stem+".json")).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
        np.savez_compressed(a.out/(path.stem+".npz"),**arrays)


if __name__=="__main__":
    main()
