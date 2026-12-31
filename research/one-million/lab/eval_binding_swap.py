"""Keep the spoken priority fixed. Exchange exactly two attributes.

Positive swap: the selected *name* should change.
Negative swap: the selected name should remain, and the *warning* change.
"""
from __future__ import annotations
import argparse
from itertools import product
import json
from pathlib import Path
import random

import numpy as np

from . import comparing as Q, comparison_code as C, eval_compare as E, compare_views as V
from .evaluate import seed_for
from .joint import Joint
from .net import counts

MODES=("swap_good","swap_bad","four","six","given_four","given_six")
ORDINARY=("fresh","held","triple","both","revise","written","giventhree")


def swaps(mode,n,seed):
    r=random.Random(seed_for(seed,"rotate-fields"))
    rows=[]
    for _ in range(n):
        names=["「"+s+"」" for s in r.sample(E.FRESH,2)]
        # All four cross-products appeared in the training distribution.
        while True:
            g,h,b,c=r.sample(range(len(Q.AXES)),4)
            if not any(C.withheld(*pair) for pair in product((g,h),(b,c))):
                break
        positive={k:r.choice(Q.PRO[k].split("|")) for k in (g,h)}
        negative={k:r.choice(Q.CON[k].split("|")) for k in (b,c)}
        order=r.random()<.5
        def words(t):
            s=(positive[t.good],negative[t.bad])
            return t.name+"なら"+"。でも".join(s if order else s[::-1])+"。"
        goal=r.choice([g,h])
        ask=Q.question(r,goal)
        for changed in (False,True):
            pros=[h,g] if changed and mode=="swap_good" else [g,h]
            cons=[c,b] if changed and mode=="swap_bad" else [b,c]
            terms=tuple(Q.Offer(*a) for a in zip(names,pros,cons))
            chosen=terms[pros.index(goal)]
            rows.append(E.Case(terms,tuple(map(words,terms)),((ask,chosen,Q.CHOOSE),)))
    return rows


def cases(mode,n,seed):
    if mode in ORDINARY:
        return E.cases(mode,n,seed)
    if mode not in MODES:
        raise ValueError(mode)
    if mode.startswith("swap"):
        return swaps(mode,n,seed)
    count=4 if mode.endswith("four") else 6
    r=random.Random(seed_for(seed,"many-choices-"+str(count)))
    data=[]
    for _ in range(n):
        terms=tuple(Q.offers(r,count,E.FRESH,False,True))
        text=[]
        for i,t in enumerate(terms):
            pos=r.choice(Q.PRO[t.good].split("|"))
            neg=r.choice(Q.CON[t.bad].split("|"))
            if r.randrange(2):
                pos,neg=neg,pos
            text.append(t.name+"なら"+pos+"。でも"+neg+"。")
        for term in r.sample(terms,2):
            q=r.choice(Q.PRIORITY[term.good].split("|"))+"。おすすめは？"
            data.append(E.Case(terms,tuple(text),((q,term,Q.CHOOSE),)))
    return data


def main():
    p=argparse.ArgumentParser()
    p.add_argument("models",type=Path,nargs="+")
    p.add_argument("--out",type=Path,default=Path("results/compare-views"))
    p.add_argument("--n",type=int,default=48)
    p.add_argument("--seed",type=int,default=858519)
    p.add_argument("--views",nargs="+",choices=V.MODES)
    p.add_argument("--modes",choices=ORDINARY+MODES,nargs="+",default=ORDINARY+MODES)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for path in a.models:
        m=Joint.load(path,a.device)
        trained=m.compare_view
        for view in (a.views or [trained]):
            m.compare_view=view
            ident=path.stem if view==trained else path.stem+"-read_"+view
            output=dict(model=path.name,trained=trained,view=view,seed=a.seed,parameters=counts(m),tests={})
            arr={}
            for k in a.modes:
                z,b=E.evaluate(m,cases(k,a.n,a.seed),k)
                output["tests"][k]=z
                arr.update({k+"_"+name:v for name,v in b.items()})
                fields=("input_planned","answer_intent","answer_name","answer_mentions","answer_strict","strict")
                print(ident,k,[z["both"].get(i) for i in fields],flush=True)
                (a.out/(ident+".json")).write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n")
                np.savez_compressed(a.out/(ident+".npz"),**arr)


if __name__=="__main__":
    main()
