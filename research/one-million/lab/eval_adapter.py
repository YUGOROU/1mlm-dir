"""Score manually written Japanese and test for damage to other channels."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import episodes as E
from . import language as L
from . import sessions as D
from . import scenes,pairs
from .decode_spoken import generate
from .eval_joint import translated
from .joint import Joint,parser_prompt,END,FREE,talk_prompt,parse_generated
from .net import counts
from .train_joint import pair


def written(path=Path("notes/written.tsv")):
    entries=[x for x in path.read_text().splitlines() if not x.startswith("#")]
    out=[]
    for chunk in "\n".join(entries).strip().split("\n\n"):
        seq,history,book=[],[],{}
        for line in chunk.splitlines():
            act,sub,prop,v,text=line.split("\t")
            sid=L.IT if sub=="IT" else L.ID[sub]
            aid,rid=L.ID[act],L.ID[prop]
            if v.startswith("「"):
                assert text.count(v)==1
                if v not in book.values():
                    book[L.OPEN+len(book)]=v
                vid=next(i for i,s in book.items() if s==v)
            elif v=="-":
                vid=L.NONE
            else:
                vid=L.ID[v]
            row=(aid,sid,rid,vid)
            L.validate(row,book)
            assert aid in L.USER_ACTS and sid in (L.IT,*L.S_RANGE)
            reply=E.answer(history,[row])
            seq.append(D.Turn(act,[row],reply,text))
            history+=[row]+reply
        out.append((seq,book))
    assert len(out)==12 and all(len(t)==7 for t,b in out)
    return out


def checks(lx,seed,n=128):
    r=random.Random(seed)
    positive=[pair(lx,r,1,True)[0] for _ in range(n)]
    casual=[]
    for i in range(n):
        h,t=(scenes.scene_training(r) if i%2 else pairs.social(r))
        casual.append(talk_prompt([lx.encode(s) for s in h]))
    return positive,casual


@torch.inference_mode()
def test_identical(base,m,contexts):
    delta=0.
    for i in range(0,len(contexts),8):
        group=contexts[i:i+8]
        n=max(map(len,group))
        x=torch.tensor([row+[0]*(n-len(row)) for row in group],device=next(m.parameters()).device)
        a,b=base.speech(x),m.speech(x)
        delta=max(delta,float((a-b).abs().max()))
    return delta


def manual_tests(m,ds,additional):
    # Query the parser for each input separately to identify which fields fail.
    texts=[x.text for seq,_ in ds for x in seq]
    expected=[x.u for seq,_ in ds for x in seq]
    books=[]
    encoded=[]
    for seq,_ in ds:
        book={}
        for turn in seq:
            encoded.append(parser_prompt(m.lexicon.encode(turn.text,book)))
            books.append(dict(book))
    examples=[]
    n=Counter()
    a_acts=Counter()
    pred=generate(m.speech,encoded,limit=40)
    for s,q,y,b in zip(texts,expected,pred,books):
        try:
            z=parse_generated(y,"user",b)
        except ValueError:
            z=[]
        tag=("chat" if y==[FREE,END] else "ok" if len(z)==1 else "invalid_or_multi")
        n[tag]+=1
        expected_act=L.LEX[q[0][0]]
        a_acts[expected_act]+=1
        n["exact"]+=int(z==q)
        for j,k in enumerate(["act","topic","prop","value"]):
            n[k]+=int(len(z)==1 and z[0][j]==q[0][j])
        examples.append(dict(user=s,gold=D.labels_for_episode(q,b),parsed=D.labels_for_episode(z,b),
                             status=tag,correct=q==z))
    hard=[]
    pred=generate(m.speech,[parser_prompt(m.lexicon.encode(s,{})) for s in additional],limit=40)
    for s,y in zip(additional,pred):
        hard.append(dict(text=s,free=y==[FREE,END],prediction=y))
    return dict(n=len(texts),counts=n,by_act=a_acts,individual=examples,
                other=len(hard),other_free=sum(x["free"] for x in hard),hard_chat=hard)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("--out",type=Path,default=Path("results/adapter-test"))
    p.add_argument("--base",type=Path,default=Path("work/joint/shared.pt"))
    p.add_argument("--n",type=int,default=64)
    p.add_argument("--seed",type=int,default=838259)
    p.add_argument("--tests",nargs="*",default=["train","unseen","novel"])
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    base=Joint.load(a.base,a.device)
    manual=written()
    other=Path("notes/hard_chat.txt").read_text().strip().splitlines()
    assert len(other)==32
    raw=[x.text for seq,_ in manual for x in seq]+other
    ordinary,casual=checks(base.lexicon,a.seed)
    datasets={"written":manual,**{k:D.scripts(a.seed,a.n,k) for k in a.tests}}
    for path in a.paths:
        m=Joint.load(path,a.device)
        info=dict(file=path.name,base=a.base.name,seed=a.seed,params=counts(m),panels={})
        known=path.with_suffix(".input.sha256")
        if known.exists():
            fingerprints=set(known.read_text().splitlines())
            info["manual_overlap"]=sum(hashlib.sha256(s.encode()).hexdigest() in fingerprints for s in raw)
        protected=dict(voice=test_identical(base,m,ordinary),chat=test_identical(base,m,casual))
        if hasattr(m.speech.core.blocks[0],"adapter"):
            assert protected==dict(voice=0,chat=0)
        info["max_abs_diff"]=protected
        z=manual_tests(m,manual,other)
        info["manual"]=z
        print(path.stem,"single",dict(z["counts"]),"free",z["other_free"],"channel",protected,flush=True)
        arrays={}
        for kind,ds in datasets.items():
            stat,arr=translated(m,ds,check_voice=kind=="written",traces=12 if kind=="written" else 1)
            info["panels"][kind]=stat
            arrays.update({kind+"-"+key:v for key,v in arr.items()})
            print(path.stem,kind,[(k,round(stat["metrics"][k]["rate"],4),stat["metrics"][k]["all"])
                  for k in ("input","decision","surface","strict")],flush=True)
            (a.out/(path.stem+".json")).write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n")
        np.savez_compressed(a.out/(path.stem+".npz"),**arrays)


if __name__=="__main__":
    main()
