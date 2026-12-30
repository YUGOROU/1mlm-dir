"""Paired unmarked-entity conversations. No references in free decoding."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import protocol as P
from . import experiences as X
from .evaluate import seed_for
from .joint import Joint,Session,reply_batch,END
from .net import counts

NAMES=("mention","replace","positive","negative","advice","listen","thanks","original","latest")
MODES=("seen","held","nonce","long","foreign","paraphrase")


def suite(lx,seed,mode,n):
    rng=random.Random(seed_for(seed,"name-"+mode))
    return [s for j in range(n) for s in X.counterfactual(lx,rng,j%4,mode)]


def visible_score(script,j,out):
    a=script.acts[j]
    d=script.domain
    key=script.first if a in (P.MENTION,P.ORIGINAL) else script.last if a in (P.REPLACE,P.LATEST) else ""
    alt=script.last if key==script.first else script.first
    ok=not out.error and bool(out.text)
    # For the learned-quote treatment, compare the model-produced payload
    # after dereferencing, keeping raw ID matches as a separate measure.
    code=out.agenda==script.turns[j].code
    if out.agenda and out.agenda[0]==P.NOTE:
        code=out.agenda[:3]==script.turns[j].code[:3] and out.payload==key
    return dict(
        strict=ok and out.text in X.options(d,a,key),
        valid=ok,
        chat=out.mode=="chat",
        contains=bool(key) and ok and key in out.text and alt not in out.text,
        reversed=bool(key) and ok and alt in out.text and key not in out.text,
        code=code,
        raw_code=out.agenda==script.turns[j].code,
        private=bool(out.agenda),
        stop=bool(out.ids) and out.ids[-1]==END,
        chars=len(out.text))


def summarize(scripts,rows):
    # Verify all turns, including post-error positions. A malformed output
    # cannot count for the visible answer even if its plan was correct.
    n=len(rows)
    assert n==len(scripts) and n%2==0 and all(len(y)==7 for y in rows)
    measures=defaultdict(list)
    by=defaultdict(list)
    by_action=defaultdict(list)
    for i,(s,ys) in enumerate(zip(scripts,rows)):
        vals={}
        for j,y in enumerate(ys):
            item=visible_score(s,j,y)
            a=s.acts[j]
            tag=NAMES[a]
            vals[a]=item
            by_action[tag].append(item)
            for k,v in item.items():
                by[k].append(v)
        tests={
            "strict_all":all(w["strict"] for w in vals.values()),
            "correct_both":all(vals[a]["strict"] for a in (P.ORIGINAL,P.LATEST)),
            "name_both":all(vals[a]["contains"] for a in (P.ORIGINAL,P.LATEST)),
            "retell":all(vals[a]["strict"] for a in (P.MENTION,P.REPLACE)),
            "past":vals[P.ORIGINAL]["strict"],"present":vals[P.LATEST]["strict"],
            "past_contains":vals[P.ORIGINAL]["contains"],"present_contains":vals[P.LATEST]["contains"],
            "past_reversed":vals[P.ORIGINAL]["reversed"],"present_reversed":vals[P.LATEST]["reversed"],
            "mood":next(vals[a]["strict"] for a in (P.NEGATIVE,P.POSITIVE) if a in vals),
            "request":next(vals[a]["strict"] for a in (P.TIPS,P.HEAR) if a in vals),
            "code_both":all(vals[a]["code"] for a in (P.ORIGINAL,P.LATEST)),
            "code_before":all(vals[a]["code"] for a in (P.MENTION,P.REPLACE)),
            "valid_all":all(w["valid"] for w in vals.values()),
        }
        for k,v in tests.items():
            measures[k].append(v)
    flags={k:np.asarray(v,dtype=np.uint8).reshape(-1,2) for k,v in measures.items()}
    report=dict(
        pairs=n//2,conversations=n,turns=7*n,
        rates={k:float(z.mean()) for k,z in flags.items()},
        paired={k:float(z.all(1).mean()) for k,z in flags.items()},
        turns_mean={k:float(np.mean(v)) for k,v in by.items()},
        by_action={a:dict(n=len(v),**{k:float(np.mean([w[k] for w in v])) for k in v[0]})
                   for a,v in sorted(by_action.items())})
    return report,flags


def as_example(s,ys):
    return dict(domain=s.domain,initial=s.first,final=s.last,conversation=[
        dict(user=t.user,reply=y.text,error=y.error,generated_prefix=y.agenda,interval=y.interval,expected_action=NAMES[s.acts[j]],
             score=visible_score(s,j,y)) for j,(t,y) in enumerate(zip(s.turns,ys))])


@torch.inference_mode()
def run(m,scripts,past=False):
    # In past=True, keep raw earlier *users only*. This is an ablation,
    # evaluated in a new session for each test turn. No previous replies,
    # correct or otherwise, are exposed.
    sessions=[Session() for _ in scripts]
    rows=[[] for s in scripts]
    for j in range(7):
        if past:
            sessions=[Session(transcript=[part for x in s.turns[:j] for part in
                                          [m.lexicon.encode(x.user),[]]]) for s in scripts]
        answers=reply_batch(m,sessions,[s.turns[j].user for s in scripts],limit=100)
        for r,y in zip(rows,answers):
            r.append(y)
    stat,z=summarize(scripts,rows)
    good=z["strict_all"].reshape(-1)
    ids=list(range(min(8,len(scripts))))+[i for i in np.flatnonzero(good==0)[:2]]
    stat["examples"]=[as_example(scripts[i],rows[i]) for i in sorted(set(ids))]
    return stat,z


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("--modes",nargs="+",default=MODES)
    p.add_argument("--n",type=int,default=96,help="pairs per panel")
    p.add_argument("--seed",type=int,default=838101)
    p.add_argument("--device",default="cpu")
    p.add_argument("--out",type=Path,default=Path("results/open-test"))
    p.add_argument("--user-only",nargs="*",default=["held"])
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for path in a.paths:
        m=Joint.load(path,a.device)
        dest=a.out/path.stem
        info=dict(learned_quotes=hasattr(m.speech,"boundary"),file=path.name,memo=m.memo,agenda=m.agenda,params=counts(m),seed=a.seed,panels={})
        arrays={}
        for past,modes in enumerate((a.modes,a.user_only)):
            for mode in modes:
                key="users-"+mode if past else mode
                scripts=suite(m.lexicon,a.seed,mode,a.n)
                report,z=run(m,scripts,past)
                info["panels"][key]=report
                arrays.update({key+"_"+k:v for k,v in z.items()})
                print(path.stem,key,{k:round(v,4) for k,v in report["paired"].items() if k in
                      ("strict_all","correct_both","name_both","past","present","mood","request","valid_all")},flush=True)
                dest.with_suffix(".json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n")
        np.savez_compressed(dest.with_suffix(".npz"),**arrays)


if __name__=="__main__":
    main()
