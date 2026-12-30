"""Transfer a repetition gain to a different task and a later checkpoint.

New fit uses 512 examples and only next-token labels in the private prefix.
The generated, visible tokens never enter the feature matrix. Direct
transfer reads only the saved gains, not a second inference model.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import random

import torch
from . import train_recurrence as R, recurrence, habits as H, language as L
from .joint import Joint
from .train_joint import stack
from .train_days import content_hash
from .net import counts


def calibration(lx,rng,n):
    rows=[]
    for i in range(n):
        kind=rng.choice(H.KINDS)
        doc=H.conversation(rng,kind)
        (src,output),k,_=H.encode(lx,doc,rng.randrange(L.OPEN,L.VOCAB),True)
        assert k==7
        rows.append((src,output[:k]))
    return rows


def collect(m,seed,batches,device):
    """No golden method, class or position given to the calibration model."""
    rng=random.Random(seed)
    sig=hashlib.sha256()
    parts=[]
    for _ in range(batches):
        batch=calibration(m.lexicon,rng,8)
        content_hash(sig,batch)
        parts.append(R.features(m.speech,*stack(batch,device)))
    data={k:torch.cat([z[k] for z in parts]) for k in parts[0]}
    # Suppress unrelated, proposal-specific diagnostics in the common fitter.
    # Neither 'slot' nor 'kind' occurs in the objective.
    data["kind"]=torch.full_like(data["plan"],-1,dtype=torch.long)
    assert len(data["plan"])==7*8*batches and data["plan"].sum()==6*8*batches
    return data,sig.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--initial",type=Path,default=Path("work/habits/habit-note-s109.pt"))
    p.add_argument("--source",type=Path,default=Path("results/recurrence/fit.json"))
    p.add_argument("--work",type=Path,default=Path("work/cross-gain"))
    p.add_argument("--out",type=Path,default=Path("results/cross-gain"))
    p.add_argument("--batches",type=int,default=64)
    p.add_argument("--seed",type=int,default=845319)
    p.add_argument("--reg",type=float,default=.5)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    for folder in (a.out,a.work):
        folder.mkdir(exist_ok=True,parents=True)
    m=Joint.load(a.initial,a.device)
    assert m.habits and not hasattr(m.speech,"recurrence")
    src=json.loads(a.source.read_text())
    data,sig=collect(m,a.seed,a.batches,a.device)
    run=dict(initial=a.initial.name,direct_from=src["initial"],seed=a.seed,
             samples=8*a.batches,signature=sig,torch=torch.__version__,fit={})
    for dim in (1,112):
        other=torch.tensor(src["calibrations"][f"plan-{dim}"]["weight"])
        local,summary=R.fit(data,"plan",dim,a.reg)
        for title,w in (("direct",other),("local",local)):
            key=f"{title}-{dim}"
            m.speech.recurrence=recurrence.Recurrence(w,"plan").to(a.device)
            q=dict(summary) if title=="local" else {}
            q.update(weights=w.tolist(),params=counts(m))
            run["fit"][key]=q
            m.save(a.work/(key+".pt"))
            print(key,round(float(w.norm()),4),flush=True)
    (a.out/"fit.json").write_text(json.dumps(run,indent=2)+"\n")


if __name__=="__main__":
    main()
