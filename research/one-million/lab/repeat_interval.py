"""Check which scalar gains preserve an entire greedy interactive transcript.

At each affected prediction, only the top seen token and top unseen token
can win. Intersect their half-lines over all reached prefixes. A strict
interior gain keeps all decisions and by induction all subsequent inputs
unchanged, in exact arithmetic. No test gain is selected for deployment.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import math
from collections import defaultdict

import torch
from . import eval_days as D, eval_habits as H, recurrence as R
from .joint import Joint


def margins(p,known):
    # Return the value of log-gain for which the two strongest words tie.
    a=p.masked_fill(~known,0).amax(-1).double()
    b=p.masked_fill(known,0).amax(-1).double()
    assert torch.logical_or(a>0,b>0).all()
    return b.log()-a.log()


def region(values,theta):
    left=[k for k,v in values if v]
    right=[k for k,v in values if not v]
    low=max(left,default=-math.inf)
    high=min(right,default=math.inf)
    assert low-1.e-5<=theta<=high+1.e-5
    return dict(n=len(values),copied=len(left),lower=low if math.isfinite(low) else None,
                upper=high if math.isfinite(high) else None,
                zero_strictly_inside=low<0<high)


class Trace:
    def __init__(self):
        self.data=defaultdict(list)
        self.live=None

    def new_batch(self,module,inputs):
        # A cache fill/refresh encodes a whole prompt. A continuation
        # encodes one token. Track EOS even when the decoder is waiting
        # for a different member of the same batch.
        hidden,=inputs
        if hidden.size(1)>1:
            self.live=torch.ones(len(hidden),dtype=torch.bool,device=hidden.device)

    def __call__(self,module,inputs,kw,output):
        p,h,x=inputs
        assert kw["last"] and module.scope=="plan" and module.theta.numel()==1
        b,_,take=R.positions(x)
        self.live &= x[:,-1]!=2
        keep=take[:,-1]&self.live
        if not keep.any():
            return
        # We do not change the decoder, its batches, or what it can observe.
        known=R.seen(x,p.shape[-1],True,kw.get("valid"))[keep,0]
        t=margins(p[keep,0],known)
        winner=output[keep,0].argmax(-1,keepdim=True)
        dup=known.gather(1,winner)[:,0]
        field=x.shape[1]-b[keep,-1]
        for i,d,k in zip(field.tolist(),dup.tolist(),t.tolist()):
            self.data[i].append((k,d))

    def results(self,theta):
        values=sum(self.data.values(),[])
        assert values
        return dict(gain=theta,all=region(values,theta),
                    by_index={i:region(v,theta) for i,v in sorted(self.data.items())})


def run(path,name,device):
    m=Joint.load(path,device)
    tr=Trace()
    gain=m.speech.recurrence
    start=m.speech.core.blocks[0].qkv.register_forward_pre_hook(tr.new_batch)
    hook=gain.register_forward_hook(tr,with_kwargs=True)
    if name=="days":
        m.view,m.focus="reopen","address"
        result,_=D.rollout(m,120,861326,"twice")
        record=dict(seed=861326,n=120,task="twice",
                    successful=round(120*result["metrics"]["all_turns"]))
    else:
        data=H.cases("held",48,845381)
        result,_=H.trial(m,data,"held",None)
        record=dict(seed=845381,n=len(data),task="held",successful=result["counts"]["all"])
    hook.remove()
    start.remove()
    trace=tr.results(float(gain.theta.item()))
    if name=="habits":
        assert result["counts"]["all_plan"]==len(data)
        assert trace["all"]["n"]==len(data)*6*6
    return dict(file=path.name,**record,**trace)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--plans",type=Path,default=Path("work/recurrence/plan-1.pt"))
    p.add_argument("--habits",type=Path,default=Path("work/cross-gain/direct-1.pt"))
    p.add_argument("--out",type=Path,default=Path("results/cross-gain/interval.json"))
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    result={"torch":torch.__version__}
    for name,src in [("habits",a.habits),("days",a.plans)]:
        result[name]=run(src,name,a.device)
        print(name,result[name]["successful"],result[name]["all"],flush=True)
        a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
