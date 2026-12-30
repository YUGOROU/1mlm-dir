"""Common-random-number interventions on the HF v0.2 decoder, @decl only."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch

from .audit import load_model,held_pairs,teacher_probe,read_samples
from .roles import NAMES,Projection,estimate
from m1_japanese_lm.lang.vocabulary import TOKEN_TO_ID as ID,decode_ids
from m1_japanese_lm.data.holdout import HoldoutSplit
from m1_japanese_lm.eval.metrics import score_sequences


@torch.inference_mode()
def sample(model,split,n,seed,batch=128):
    draws=torch.Generator().manual_seed(seed)
    rows=[]
    for start in range(0,n,batch):
        size=min(n-start,batch)
        x=torch.full((size,1),ID["@decl"])
        # Independent Gumbels per candidate, coupled across all interventions.
        # Predraw the full block so end-of-utterance never alters the next seed.
        noise=-torch.empty((32,size,len(ID))).exponential_(generator=draws).log_()
        for g in noise:
            z=model(x)[0][:,-1]
            y=(z+g).argmax(1,keepdim=True)
            x=torch.cat((x,y),1)
            if x.eq(ID["@end"]).any(-1).all():
                break
        rows.extend(decode_ids(row) for row in x.tolist())
    scored=score_sequences(rows)
    samples=scored.pop("samples")
    clean=np.asarray([r["status"]=="valid" and not r["violations"] for r in samples])
    novel=np.zeros(n,bool)
    sem=set()
    by=Counter()
    for i in np.flatnonzero(clean):
        s=samples[i]["tokens"]
        sem.add(tuple(s))
        relations=held_pairs(s,split)
        novel[i]=bool(relations)
        by.update({k[0] for k in relations})
    scored.update(novel_count=int(novel.sum()),novel_rate=float(novel.mean()),unique_clean=len(sem),
                  by_family=dict(by),novel_examples=[samples[i] for i in np.flatnonzero(novel)[:8]],
                  failed_examples=[samples[i] for i in np.flatnonzero(~clean)[:6]])
    return scored,np.column_stack((clean,novel))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--ckpt",type=Path,required=True)
    ap.add_argument("--upstream",type=Path,required=True)
    ap.add_argument("--stream",type=Path,default=Path("work/smoke/train.bin"))
    ap.add_argument("--out",type=Path,default=Path("results/free_roles.json"))
    ap.add_argument("--n",type=int,default=4096)
    ap.add_argument("--rows",type=int,default=10000)
    ap.add_argument("--seed",type=int,default=59018)
    args=ap.parse_args()
    refs=estimate(args.stream)
    net,meta=load_model(args.ckpt)
    models=dict(base=net,topic=Projection(net,refs,only={"pred"}),share=Projection(net,refs),
                min4=Projection(net,refs,4),no_object=Projection(net,refs,only=set(NAMES)-{"object"}))
    root=args.upstream/"data"
    split=HoldoutSplit.load(root/"holdout-v0.2.json")
    held=read_samples(root,"holdout")[:args.rows]
    results=dict(n=args.n,seed=args.seed,rows=len(held),base=meta,models={})
    flags={}
    args.out.parent.mkdir(exist_ok=True,parents=True)
    for key,m in models.items():
        print(key,"starting",flush=True)
        stat,flags[key]=sample(m.eval(),split,args.n,args.seed)
        print(key,stat["clean_rate"],stat["novel_rate"],stat["unique_clean"],flush=True)
        probe=teacher_probe(m,held,split) if held else {}
        count=sum(x.numel() for x in m.parameters())+sum(x.numel() for x in m.buffers())
        results["models"][key]=dict(stats=stat,next_token=probe,params=count)
        args.out.write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")
        if probe:
            print(key,probe.get("new_mixed"),flush=True)
    np.savez_compressed(args.out.with_suffix(".npz"),**flags)


if __name__=="__main__":
    main()
