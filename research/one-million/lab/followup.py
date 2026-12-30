"""When should a model repeat an earlier idea? Inspect its visible steps."""
import argparse
import json
from pathlib import Path
import random
import torch

from . import days as D, protocol as P, scenes as S
from .eval_days import row
from .eval_joint import aggregate,idea,explain_ok
from .evaluate import seed_for
from .joint import Joint,Session,reply_batch
from .net import counts


@torch.inference_mode()
def run(m,n,seed):
    rng=random.Random(seed_for(seed,"proposal-followup"))
    items=rng.choices(S.IDEAS,k=n)
    valid=[[q.idx for q in S.compatible(t.domain,t.a,t.b)] for t in items]
    opening=[D.opening(rng,t) for t in items]
    requests=[opening]+[[rng.choice(S.REJECT[1:]) for _ in items] for _ in range(2)]
    expand=[rng.choice(S.MORE) for _ in items]
    sessions=[Session() for t in items]
    proposed=[[] for _ in items]
    steps=[[] for _ in items]
    scores=[{} for _ in items]
    for j,us in enumerate(requests):
        ans=reply_batch(m,sessions,us,limit=144)
        follow=reply_batch(m,[Session(s.words.copy(),s.transcript.copy(),s.history.copy(),s.order)
                              for s in sessions],expand,limit=256)
        for i,(y,y2) in enumerate(zip(ans,follow)):
            k=idea(y.text)
            proposed[i].append(k)
            fresh=(len(set(proposed[i]))==j+1 and all(z in valid[i] for z in proposed[i]))
            g=explain_ok(y2.text,k)
            exact=g["steps"] and g["four"]
            code=P.describe(y2.agenda)
            scores[i].update({f"fresh{j}":fresh,f"same{j}":k is not None and code.get("item")==k,
                              f"steps{j}":exact,f"joint{j}":fresh and exact})
            steps[i].append(dict(index=j,chosen=k,suggest=row(us[i],y),branch=row(expand[i],y2)))
    examples=[]
    for i,z in enumerate(scores):
        if i<3 or (not z["joint2"] and len(examples)<8):
            examples.append(dict(i=i,allow=valid[i],scores=z,steps=steps[i]))
    return dict(n=n,metrics=aggregate(scores),scores=scores,examples=examples)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+",type=Path)
    p.add_argument("--n",type=int,default=120)
    p.add_argument("--seed",type=int,default=861326)
    p.add_argument("--out",type=Path,default=Path("results/followup"))
    p.add_argument("--view",choices=P.VIEWS,default="reopen")
    p.add_argument("--focus",choices=P.FOCUS,default="address")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for path in a.paths:
        m=Joint.load(path)
        m.view,m.focus=a.view,a.focus
        result=run(m,a.n,a.seed)
        result.update(model=path.name,params=counts(m),seed=a.seed,view=m.view,focus=m.focus)
        print(path.name,{k:round(v,4) for k,v in result["metrics"].items()},flush=True)
        (a.out/(path.stem+".json")).write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main()
