"""Longer conversations about a day off. Data construction only.

A turn's visible strings are exactly the same for both training treatments.
The coded condition learns an additional emitted prefix. Only the prompts
and the model's own responses enter *free-running* tests.
"""
from __future__ import annotations
from dataclasses import dataclass
import random

from . import protocol as P
from . import scenes as S
from .joint import END,talk_prompt

SUMMARIZE=["一日のプランを順番に説明して。","ここまでの案を理由も入れてまとめて。",
           "この三つをまとめて教えて。","最後に、休日の計画をまとめてほしい。"]
NEW_SUMMARY=["決まったことを理由もそえて振り返ろう。","それぞれなぜ選んだかも含めて、今日の流れを教えて。"]
ACTIONS=("start","half","initial","reject","change","detail","flow","summary","proposal")


@dataclass
class Exchange:
    user:str
    code:list
    text:str


def condition(rng,d,bit,value,z=None):
    options=S.CONDITION[d][bit][value].split("|")
    return options[rng.randrange(5) if z is None else z]


def statements(rng,d,a,b,split="train"):
    u,v=rng.randrange(5),rng.randrange(5)
    if u==v==4:
        u=rng.randrange(4)
    if split=="pair":
        u=v=4
    if split=="unseen":
        u=v=5
    return [condition(rng,d,0,a,u),condition(rng,d,1,b,v)]


def opening(rng,item,split="train"):
    d,a,b=item.domain,item.a,item.b
    features=statements(rng,d,a,b,split)
    rng.shuffle(features)
    return rng.choice(S.OPENINGS[d])+features[0]+"。"+features[1]+"。"+rng.choice(S.QUESTIONS)


def question(rng,user,d,a,b,j):
    return Exchange(user,P.frame(d,a,b,None,(P.ASK0,P.ASK1)[j]),rng.choice(S.FOLLOW[d][j]))


def suggest(rng,user,item):
    code=P.frame(item.domain,item.a,item.b,item.idx,P.SUGGEST)
    return Exchange(user,code,S.suggest(rng,item))


def detail(rng,item):
    code=P.frame(item.domain,item.a,item.b,item.idx,P.DETAIL)
    return Exchange(rng.choice(S.MORE),code,S.explain(rng,item))


def revision(rng,item,mode):
    d,a,b=item.domain,item.a,item.b
    if mode=="reject":
        denial=rng.choice(S.REJECT[1:]+[item.name+"以外がいいな。"])
        return denial,rng.choice([u for u in S.compatible(d,a,b) if u!=item])
    bit=rng.randrange(2)
    a,b=(1-a,b) if bit==0 else (a,1-b)
    u=condition(rng,d,bit,(a,b)[bit])
    q=rng.choice(["やっぱり","ごめん、やっぱり","気が変わった。"])+u+"。"
    return q,rng.choice(S.compatible(d,a,b))


def simple(rng,kind):
    item=rng.choice(S.IDEAS)
    d,a,b=item.domain,item.a,item.b
    prior=[]
    if kind in ("start","half") or (kind!="initial" and rng.random()<.56):
        facts=statements(rng,d,a,b)
        j=rng.randrange(2)
        prior.append(question(rng,rng.choice(S.OPENINGS[d]),d,None,None,j))
        if kind=="start":
            return prior
        prior.append(question(rng,facts[j]+rng.choice(["","。"]),d,
                              a if j==0 else None,b if j==1 else None,1-j))
        if kind=="half":
            return prior
        next_text=facts[1-j]+"。"+rng.choice(S.QUESTIONS)
    else:
        next_text=opening(rng,item)
    prior.append(suggest(rng,next_text,item))
    if kind in ("initial","multi"):
        return prior
    if kind in ("detail","flow"):
        if kind=="flow":
            revise=rng.choice(["change","reject"])
            user,item=revision(rng,item,revise)
            prior.append(suggest(rng,user,item))
        prior.append(detail(rng,item))
    elif kind in ("reject","change"):
        user,item=revision(rng,item,kind)
        prior.append(suggest(rng,user,item))
    else:
        raise ValueError(kind)
    return prior


def held(items):
    return sum(i.idx for i in items)%3==2


def candidates(rng,unseen=False):
    while True:
        items=[rng.choice(S.IDEAS[i:i+12]) for i in (0,12,24)]
        if held(items)==unseen:
            return items


def combine(rng,items):
    assert [i.domain for i in items]==[0,1,2]
    x,y,z=items
    begins=(rng.choice(["午前中は","最初は","まずは"]),
            rng.choice(["お昼は","昼ごはんは","ランチは"]),
            rng.choice(["最後は","飲み物は","食後は"]))
    ends=(rng.choice(["を楽しもう。","がよさそうだね。","にしよう。"]),
          rng.choice(["を食べよう。","にしよう。","がおすすめだよ。"]),
          rng.choice(["でひと息つこう。","にしよう。","がいいね。"]))
    return "".join(l+i.name+r+i.reason+rng.choice(["よ。","からね。","と思うよ。"])
                   for l,i,r in zip(begins,(x,y,z),ends))


def day(rng,kind="summary",unseen=False,split="train",sequence=None,items=None):
    items=items or candidates(rng,unseen)
    order=list(sequence) if sequence is not None else rng.sample(range(3),3)
    prior=[]
    for i in order:
        prior.append(suggest(rng,opening(rng,items[i],split),items[i]))
    if kind=="proposal":
        return prior[:rng.choice([1,2,3])]
    user=rng.choice(SUMMARIZE)
    prior.append(Exchange(user,P.plan([i.idx for i in items]),combine(rng,items)))
    return prior


def build(rng,kind):
    return day(rng,kind) if kind in ("summary","proposal") else simple(rng,kind)


def transcript(lx,history,agenda):
    visible=[]
    for z in history:
        if agenda:
            visible.extend([[],z.code])
        else:
            visible.extend([lx.encode(z.user),lx.encode(z.text)])
    return visible


def example(lx,document,agenda,context=320):
    turns=transcript(lx,document[:-1],agenda)
    z=document[-1]
    ctx=talk_prompt(turns+[lx.encode(z.user)],context)
    target=(z.code if agenda else [])+lx.encode(z.text)+[END]
    return ctx,target
