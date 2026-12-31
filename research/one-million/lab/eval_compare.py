"""Two priorities against the same history, starting from spoken Japanese.

All expected terms, question labels and text checks live here, outside the
generation path. Only the explicitly labelled 'given' controls insert past
gold records. Even these controls do not supply the question or answer code.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random

import numpy as np
import torch

from . import comparing as Q, language as L, protocol as P
from . import compare_views as V
from .joint import Joint, Session, reply_batch
from .evaluate import seed_for
from .net import counts
from .train_habits import fingerprint

FRESH="""草木染め体験 地下鉄で帰宅 マイルを使う 朝の直売所 屋内のフリーマーケット 海浜公園まで散歩
ライブ配信を見る アコースティックギターの練習 往復はがきを送る 自炊の作り置き 青い屋根の食堂
夜のライトアップ 防災館の見学 文化会館の朗読会 沿線のスタンプラリー 朝食ビュッフェ
温室の展示会 レトロな路面電車 日陰でスケッチ 手ぶらキャンプ 木工房のワークショップ
薪窯でピザを焼く 卓球場を使う 友人に借りる 北側の渡り廊下 マイクロバスを利用 雨天用のコース
喫茶店のテイクアウト 旅行券で支払う 城跡で写真撮影 電子チケットを購入する 古民家に宿泊
空きスペースで体操 窓際でプラモデル 竹林を歩く 町中で食べ歩き 県道沿いの店 移動販売車
高原の牧場 シャトルバスに乗る 格安航空券 イベントの当日券 プールサイドのテラス""".split()
assert not set(FRESH)&set(Q.NAMES)
MODES=("marked","plain","fresh","novel","held","heldplain","triple","both","revise","written",
       "given","givenheld","giventhree","givenwritten")
# In each block, queries within a pair use one common prefix and ending.
# A second block revises the priority and then requests a review.
@dataclass
class Case:
    terms:tuple
    descriptions:tuple
    questions:tuple

    def turns(self,given):
        return ([] if given else [(text,x,Q.ADD) for text,x in zip(self.descriptions,self.terms)])+list(self.questions)


def written():
    rows=[]
    with Path("notes/comparisons.tsv").open() as f:
        for row in csv.DictReader(f,delimiter="\t"):
            terms=tuple(Q.Offer(row[f"r{i}"],Q.AXES.index(row[f"g{i}"]),Q.AXES.index(row[f"b{i}"])) for i in (1,2))
            text=(row["first"],row["second"])
            assert all(o.name in s for o,s in zip(terms,text))
            assert terms[0].good!=terms[1].good
            rows.extend(Case(terms,text,((row[k],term,Q.CHOOSE),)) for k,term in zip(("left","right"),terms))
    return rows


def cases(mode,n,seed):
    if mode not in MODES:
        raise ValueError(mode)
    mode={"given":"fresh","givenheld":"held","giventhree":"both","givenwritten":"written"}.get(mode,mode)
    if mode=="written":
        return written()
    # Use paired underlying terms/queries in marked and bare spelling conditions.
    key={"plain":"marked","novel":"fresh","heldplain":"held"}.get(mode,mode)
    r=random.Random(seed_for(seed,"compare-"+key))
    count=3 if key in ("triple","both") else 2
    marked=mode not in ("plain","novel","heldplain")
    held=key in ("held","both")
    names=Q.NAMES if key=="marked" else FRESH
    data=[]
    for j in range(n):
        terms=tuple(Q.offers(r,count,names,held,marked))
        text=[]
        for i,t in enumerate(terms):
            s=Q.describe(r,t,i==0)
            if count==3:
                # Do not assert there are two options in a three-option test.
                s=s.replace("候補が二つあって、","候補があって、").replace("二つの案で","いくつかの案で")
                if i==2:
                    s=s.replace("二つ目は","別の候補は")
            text.append(s)
        left,right=r.sample(terms,2)
        opening=r.choice(Q.PREFACE)
        ending="。"+r.choice(Q.QUESTION if count==2 else ("どれを選ぶ？","おすすめは？","どれにしよう？","どう思う？",""))
        review=r.choice(Q.REVIEW_Q)
        for a,b in ((left,right),(right,left)):
            question=opening+r.choice(Q.PRIORITY[a.good].split("|"))+ending
            query=[(question,a,Q.CHOOSE)]
            if mode=="revise":
                query.extend([(Q.question(r,b.good,True),b,Q.REVISE),(review,b,Q.REVIEW)])
            data.append(Case(terms,tuple(text),tuple(query)))
    return data


def inject(case,lang):
    memory=Session()
    for i,t in enumerate(case.terms):
        slot=L.OPEN+i
        memory.words[slot]=t.name
        memory.transcript.extend(([],P.comparison(lang,slot,t.good,t.bad,Q.ADD)))
    return memory


def grade(o,turn,lang,terms,known=None):
    user,term,act=turn
    code=P.describe(o.agenda,lang)
    add=act==Q.ADD
    expected=Q.cut(user,term.name) if add and not term.name.startswith("「") else None
    name=term.name in o.text and not any(z.name in o.text for z in terms if z.name!=term.name)
    plus=Q.FAVOR[term.good] in o.text
    minus=(Q.CAVEAT[term.bad] in o.text) or (Q.CAUTION[term.bad] in o.text)
    compare=code.get("action")=="comparison"
    intent=compare and code.get("intent")==act
    chosen=compare and o.payload==term.name
    plan=chosen and intent and code.get("good")==term.good and code.get("bad")==term.bad
    return dict(user=user,expect=term.__dict__,act=Q.ACTS[act],text=o.text,error=o.error,
                code=code,payload=o.payload,span=o.interval,boundary=o.interval==expected,
                seen=fingerprint(user) in known if known is not None else None,
                route=o.mode=="chat",valid=bool(o.text),intent=intent,picked=chosen,
                planned=plan,name=name,plus=plus,minus=minus,
                mentions=name and plus and minus,strict=o.text in Q.answers(term,act))


def metrics(log):
    records=[z for z in log if z["act"]==Q.ACTS[Q.ADD]]
    response=log[len(records)]
    row={k:all(t[k] for t in log) for k in ("route","boundary","valid","intent","strict","planned")}
    if records:
        row.update({"input_"+k:all(t[k] for t in records) for k in ("boundary","name","planned","strict")})
    row.update({"answer_"+k:response[k] for k in
                ("boundary","intent","picked","planned","name","plus","minus","mentions","strict")})
    if log[-1]["act"]==Q.ACTS[Q.REVIEW]:
        row.update(revise=log[-2]["strict"],revise_pick=log[-2]["picked"],
                   review=log[-1]["strict"],review_pick=log[-1]["picked"])
    return row


def totals(arrays):
    return dict(n=len(next(iter(arrays.values()))),
                counts={k:int(a.sum()) for k,a in arrays.items()},
                both={k:int(a.reshape(-1,2).all(1).sum()) for k,a in arrays.items()})


@torch.inference_mode()
def evaluate(m,docs,mode,known=None,limit=144):
    given=mode.startswith("given")
    if given and not m.comparison:
        raise ValueError("a comparison language is required for this diagnostic")
    history=[inject(d,m.comparison) if given else Session() for d in docs]
    logs=[[] for d in docs]
    for block in zip(*(d.turns(given) for d in docs),strict=True):
        outputs=reply_batch(m,history,[u for u,_,_ in block],limit=limit)
        for doc,trace,o,turn in zip(docs,logs,outputs,block):
            trace.append(grade(o,turn,m.comparison,doc.terms,known))
    rows=[metrics(log) for log in logs]
    arrays={k:np.array([r[k] for r in rows],np.uint8) for k in rows[0]}
    examples=[]
    for i in range(0,len(logs),2):
        if (mode.endswith("written") or i<4
                or (len(examples)<8 and not (rows[i]["strict"] and rows[i+1]["strict"]))):
            examples.extend(dict(i=j,trace=logs[j],scores=rows[j]) for j in (i,i+1))
    seen=sum(bool(t["seen"]) for trace in logs for t in trace) if known is not None else None
    z=dict(**totals(arrays),given=given,turns=sum(map(len,logs)),seen=seen,examples=examples)
    if mode.endswith("written"):
        for k,j in (("quoted",0),("unquoted",1)):
            z[k]=totals({name:r[j*16:(j+1)*16] for name,r in arrays.items()})
    return z,arrays


def main():
    p=argparse.ArgumentParser()
    p.add_argument("models",type=Path,nargs="+")
    p.add_argument("--n",type=int,default=48)
    p.add_argument("--modes",choices=MODES,nargs="+",default=MODES)
    p.add_argument("--view",choices=V.MODES,help="intervene on read scope without changing weights")
    p.add_argument("--out",type=Path,default=Path("results/compare-test"))
    p.add_argument("--seed",type=int,default=858217)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for path in a.models:
        m=Joint.load(path,a.device)
        if a.view:
            m.compare_view=a.view
        file=path.with_suffix(".input.sha256")
        known=set(file.read_text().splitlines()) if file.is_file() else None
        report=dict(model=path.name,parameters=counts(m),language=m.comparison,view=m.compare_view,seed=a.seed,tests={})
        arrays={}
        for k in a.modes:
            z,b=evaluate(m,cases(k,a.n,a.seed),k,known)
            report["tests"][k]=z
            arrays.update({k+"_"+name:v for name,v in b.items()})
            fields=("input_boundary","input_planned","answer_picked","answer_planned",
                    "answer_name","answer_strict","strict")
            print(path.name,k,[z["counts"].get(i) for i in fields],z["both"]["answer_strict"],flush=True)
            (a.out/(path.stem+".json")).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
            np.savez_compressed(a.out/(path.stem+".npz"),**arrays)


if __name__=="__main__":
    main()
