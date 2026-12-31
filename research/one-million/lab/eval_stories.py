"""Replay whole, paired, everyday event conversations through reply_batch."""
from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import protocol as P, stories as S
from .joint import Joint, Session, reply_batch
from .evaluate import seed_for
from .net import counts
from .train_habits import fingerprint

FRESH="""夏のオーディションに呼ばれた いつも弾いてるギターの弦が切れた 通学路に新しい信号機が付いた
職場の歓迎会の幹事を頼まれた 雪で新幹線が止まった 一人旅で地元の人に声をかけられた 引き出しの奥から古い写真が出てきた
海岸の掃除で珍しい貝殻を見つけた 新人の歓迎スピーチを任された 買ったばかりの自転車を盗まれた 学生の頃の友人が店を出した
通ってた教室がなくなった 小鳥がベランダに巣を作った 初めて作った焼き物が届いた 違う部署の人が助けてくれた
保育園の行事で司会をすることになった 実家の屋根の修理が終わった 駅前の時計台が取り壊された 楽しみにしていた公演の配役が変わった
教えていた生徒から絵はがきが届いた 旅行の前の日に大雪が降った 町内のマラソン大会の順番が決まった
山登りの途中で動物の親子を見かけた 通勤の途中で昔の先生に会った 庭の木に初めて実がなった
姉が留学することになった 大学の研究室から連絡が来た ずっと準備してきた催しが終わった
予約していた乗り合いの船が欠航した なくしたと思っていた指輪が車の中から出てきた""".split()
assert not set(FRESH)&set(S.EVENTS)
MODES=("written","familiar","new","marked","directive","reword")
FEELINGS=[
    "にやけるくらい嬉しかったなあ。","一気に力が抜けて安心したんだ。","正直、心配でそわそわしてた。",
    "ぽっかり穴が空いたようで寂しかった。","しばらくかっかするほど頭にきた。","まるで予想してなくて、驚いたな。"]


@dataclass
class Case:
    event:str
    sequence:list


def written():
    data=[]
    with Path("notes/story_input.tsv").open() as f:
        for row in csv.DictReader(f,delimiter="\t"):
            first,now=[S.MOODS.index(row[k]) for k in ("before","after")]
            data.append(Case(row["event"],[
                (S.TELL,None,None,row["tell"]),(S.REACT,first,first,row["mood"]),
                (S.HEAR,first,first,row["listen"]),(S.SHIFT,first,now,row["turn"]),
                (S.RECAP,first,now,row["recap"])]))
    return data


def cases(mode,n,seed):
    if mode=="written":
        return written()
    rng=random.Random(seed_for(seed,"stories-"+mode))
    pairs=[]
    for i in range(n):
        event=rng.choice(S.EVENTS if mode=="familiar" else FRESH)
        if mode=="marked":
            event="「"+event+"」"
        f=i%6
        a=(f+1)%6
        b=rng.choice([k for k in range(6) if k not in (a,f)])
        if mode=="directive":
            seq=[(S.TELL,None,None),(S.REACT,f,f),(S.HEAR,f,f)]
        else:
            seq=[(S.TELL,None,None),(S.REACT,f,f),(S.HEAR,f,f),(S.SHIFT,f,a),
                 (S.SUPPORT,f,a),(S.RECAP,f,a)]
        def say(act,mood):
            if mode=="reword":
                return {S.TELL:event+"んだけど聞いてくれる？",
                        S.REACT:FEELINGS[f],S.HEAR:"今のところは相づちだけで平気だよ。",
                        S.SHIFT:"それがね、今じゃ"+FEELINGS[mood or 0],
                        S.SUPPORT:"そんな私にひとこと、声をかけてくれるかな。",
                        S.RECAP:"どういう出来事でどんな気持ちになったんだったか、思い出してみて。"}[act]
            return S.prompt(rng,event,act,mood)
        original=[(act,old,new,say(act,new)) for act,old,new in seq]
        twin=list(original)
        if mode=="directive":
            twin[2]=(S.SUPPORT,f,f,say(S.SUPPORT,f))
        else:
            twin[3]=(S.SHIFT,f,b,say(S.SHIFT,b))
            for j in (4,5):
                act,old,new,text=original[j]
                twin[j]=(act,old,b,text)
        assert sum(x[-1]!=y[-1] for x,y in zip(original,twin))==1
        pairs.extend((Case(event,original),Case(event,twin)))
    return pairs


@torch.inference_mode()
def evaluate(m,docs,mode,known=None):
    history=[Session() for _ in docs]
    logs=[[] for _ in docs]
    bits=[]
    examples=[]
    for j in range(len(docs[0].sequence)):
        outputs=reply_batch(m,history,[doc.sequence[j][-1] for doc in docs],limit=144)
        for doc,trace,o in zip(docs,logs,outputs):
            a,first,now,user=doc.sequence[j]
            code=P.describe(o.agenda)
            expected=S.cut(user,doc.event) if not j else None
            trace.append(dict(user=user,text=o.text,error=o.error,act=S.ACTS[a],first=first,now=now,
                        code=code,payload=o.payload,
                        route=o.mode=="chat",boundary=o.interval==expected,
                        copied=doc.event in o.text,valid=bool(o.text),
                        exposed=(fingerprint(user) in known if known is not None else None),
                        plan=(code.get("action")=="story" and code.get("intent")==a
                              and code.get("first")==first and code.get("now")==now
                              and o.payload==doc.event),
                        strict=o.text in S.reference(doc.event,a,first,now)))
    for i,(doc,trace) in enumerate(zip(docs,logs)):
        score=dict(span=trace[0]["boundary"],no_false=all(s["boundary"] for s in trace[1:]),
                   asked=trace[0]["strict"],mood=trace[1]["strict"],
                   valid=all(s["valid"] for s in trace),route=all(s["route"] for s in trace),
                   strict=all(s["strict"] for s in trace),plan=all(s["plan"] for s in trace),
                   turns=sum(s["strict"] for s in trace),last=trace[-1]["strict"])
        if mode!="directive":
            score.update(listen=trace[2]["strict"],transition=trace[3]["strict"],
                         recall_event=trace[-1]["copied"])
        bits.append(score)
        if i<4 or mode=="written" or (not score["strict"] and len(examples)<8):
            examples.append(dict(i=i,event=doc.event,trace=trace,scores=score))
    arrays={k:np.array([r[k] for r in bits],np.uint8) for k in bits[0]}
    counts0={k:int(v.sum()) for k,v in arrays.items()}
    both={k:int(v.reshape(-1,2).all(1).sum()) for k,v in arrays.items()
          if k!="turns" and mode!="written"}
    seen=sum(bool(t["exposed"]) for trace in logs for t in trace) if known is not None else None
    return dict(n=len(docs),pairs=len(docs)//2 if both else 0,counts=counts0,both=both,
                turns=sum(map(len,logs)),seen=seen,examples=examples),arrays


def main():
    p=argparse.ArgumentParser()
    p.add_argument("models",type=Path,nargs="+")
    p.add_argument("--n",type=int,default=48)
    p.add_argument("--modes",choices=MODES,nargs="+",default=MODES)
    p.add_argument("--out",type=Path,default=Path("results/stories"))
    p.add_argument("--seed",type=int,default=849337)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for path in a.models:
        m=Joint.load(path,a.device)
        file=path.with_suffix(".input.sha256")
        known=set(file.read_text().splitlines()) if file.is_file() else None
        report=dict(model=path.name,parameters=counts(m),seed=a.seed,tests={})
        arrays={}
        for k in a.modes:
            z,b=evaluate(m,cases(k,a.n,a.seed),k,known)
            report["tests"][k]=z
            arrays.update({k+"_"+name:v for name,v in b.items()})
            print(path.name,k,z["counts"],z["both"].get("strict"),flush=True)
            (a.out/(path.stem+".json")).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
            np.savez_compressed(a.out/(path.stem+".npz"),**arrays)


if __name__=="__main__":
    main()
