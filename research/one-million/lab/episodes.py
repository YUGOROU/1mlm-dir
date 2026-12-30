"""Synthetic plans with explicit commitments, tentative mentions, repairs and questions.

The oracle in this file is used for DATA and SCORING ONLY.
Neither the model, tokenizer nor surface renderer imports it.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from functools import lru_cache
import random

from . import language as L


@dataclass
class Episode:
    history: list[L.CLAUSE]
    user: list[L.CLAUSE]
    target: list[L.CLAUSE]

    def observable(self):
        return self.history,self.user

    def key(self):
        return tuple(self.history),tuple(self.user)


def held(s,r):
    return s in L.S_RANGE and r in L.R_RANGE and ((s-L.BASE_S) + 3*(r-L.BASE_R))%8==0


@lru_cache(None)
def keys(distribution):
    subs = range(L.BASE_S,L.BASE_R-8) if distribution!="novel" else range(L.BASE_R-8,L.BASE_R)
    return tuple((s,r) for s in subs for r in L.R_RANGE
                 if distribution=="novel" or held(s,r)==(distribution=="cross"))


def resolve(history, s):
    if s==L.IT:
        return next(row[1] for row in reversed(history) if row[1] in L.S_RANGE)
    return s


def state(history,s,r):
    return [v if a==L.SET else L.BLANK for a,x,y,v in history
            if a in (L.SET,L.CLEAR) and (x,y)==(s,r)]


def answer(history, user):
    """Label generator. Current multi-clause prompts use distinct keys."""
    result = []
    for act,sub,r,val in user:
        s = resolve(history,sub)
        changes = state(history,s,r)
        cur = changes[-1] if changes else L.NONE
        exists = cur not in (L.NONE,L.BLANK)
        if act in (L.ASK, L.CHECK, L.FIRST):
            if act==L.FIRST:
                x = next((z for z in changes if z != L.BLANK), L.NONE)
                a = L.WAS if x!=L.NONE else L.UNKNOWN
            elif not exists:
                a, x = (L.UNKNOWN if cur==L.NONE else L.BLANKED), L.NONE
            else:
                x = cur
                a = L.VALUE if act==L.ASK else (L.YES if val==cur else L.FIX)
        elif act==L.OFFER:
            if exists and cur!=val:
                result.append((L.REMIND,s,r,cur))
                a,x = L.MAYACK,val
            else:
                a,x = L.ACCEPT,val
        elif act==L.SET:
            a = L.HEARD if not exists else (L.ALREADY if cur==val else L.CHANGE)
            x = val
        elif act==L.CLEAR:
            a,x = L.DROP,L.NONE
        elif act==L.MAY:
            a,x = L.MAYACK,val
        elif act==L.CHAT:
            a,x = L.LOOK,L.NONE
        elif act==L.GREET:
            a,x = L.HELLO,L.NONE
        elif act==L.WORRY:
            a,x = L.CHEER,L.NONE
        elif act==L.JOY:
            a,x = L.SHARE,L.NONE
        elif act==L.THANK:
            a,x = L.WELCOME,L.NONE
        else:
            raise ValueError(act)
        result.append((a,s,r,x))
    return result


def value(rng, r, distribution):
    # Quotes have arbitrary addresses. The upper half never occurs in training.
    if distribution=="quote":
        return L.OPEN+rng.randrange(32,64)
    if distribution=="novel":
        return L.BASE_V+(r-L.BASE_R)*24+rng.randrange(20,24)
    if rng.random()<.12:
        return L.OPEN+rng.randrange(32)
    return L.BASE_V+(r-L.BASE_R)*24+rng.randrange(20)


def other_val(rng,r,distribution,old):
    x=value(rng,r,distribution)
    while x==old:
        x=value(rng,r,distribution)
    return x


@lru_cache(None)
def similar(distribution, sub, prop):
    return (tuple((s,r) for s,r in keys(distribution) if s==sub and r!=prop),
            tuple((s,r) for s,r in keys(distribution) if s!=sub and r==prop))


def round_pair(rng, s, r, distribution, act=None, val=None, echo=True):
    if act is None:
        act = rng.choice([L.SET]*11+[L.MAY]*5+[L.CLEAR]*2+[L.OFFER]*2)
    if val is None:
        val = L.NONE if act==L.CLEAR else value(rng,r,distribution)
    # Assistant replies are visible and may mention a candidate too.
    if echo and (act==L.CLEAR or rng.random()<.60):
        reply = (L.HEARD if act==L.SET else L.DROP if act==L.CLEAR else L.MAYACK,s,r,val)
    elif rng.random()<.5:
        reply=(L.HOW,s,L.NONE,L.NONE)
    else:
        avail=similar("train" if distribution not in ("cross","novel") else distribution,s,r)[0]
        reply = (L.ASKBACK,*rng.choice(avail),L.NONE) if avail else (L.HOW,s,L.NONE,L.NONE)
    return [(act,s,r,val),reply]


def sample(rng, rounds, questions=1, mode="train", intent=None, social=True):
    """Distribution names change only the draw, not the encoding.

    Each episode draws keys first, *then* mentions and independent distractors.
    No position, slot, length or special token indicates a correct history row.
    """
    dist = mode if mode in ("cross","novel","quote") else "train"
    pool = keys(dist)
    asked = rng.sample(pool, questions)
    if mode=="zero" and rounds:
        raise ValueError("zero context")
    if questions==1 and intent is None and social and mode=="train" and rng.random()<.09:
        intent = rng.choice([L.GREET,L.THANK,L.WORRY,L.JOY,L.CHAT])
    # Mix relevant repetitions, overwrites and tentative distractors.
    candidates=[]
    if questions and rounds:
        for s,r in asked:
            n=rng.choice([0,1,1,2,2,3,4])
            for _ in range(n):
                candidates.append((s,r))
    while len(candidates)<rounds:
        s,r=rng.choice(asked)
        same_s,same_r=similar(dist,s,r)
        opts=rng.choice([same_s,same_r,pool])
        candidates.append(rng.choice(opts or pool))
    rng.shuffle(candidates)
    history=[]
    for s,r in candidates[:rounds]:
        history += round_pair(rng,s,r,dist)
    user=[]
    for s,r in asked:
        a=intent if intent is not None else rng.choice(
            [L.ASK]*8+[L.CHECK]*7+[L.FIRST]*4+[L.SET]*4+[L.MAY,L.CLEAR]+
            ([L.OFFER]*3 if questions==1 else []))
        pronoun=(mode=="ellipsis" or (mode=="train" and rng.random()<.1)) and questions==1 and history
        if pronoun and a in (L.ASK,L.CHECK,L.FIRST,L.OFFER):
            s=resolve(history,L.IT)
            poss=[(e,f) for e,f in pool if e==s]
            if rng.random()<.65:
                r=history[-2][2]
            elif poss:
                r=rng.choice(poss)[1]
            sub=L.IT
        else:
            sub=s
        if a in L.NOARG:
            user.append((a,L.NONE,L.NONE,L.NONE))
            continue
        if a in L.SUBJONLY:
            user.append((a,s,L.NONE,L.NONE))
            continue
        if a in L.NOVALUE:
            val=L.NONE
        else:
            past=state(history,s,r)
            if past and past[-1]!=L.BLANK and rng.random()<.42:
                val=past[-1]
            elif len(past)>1 and past[0]!=L.BLANK and rng.random()<.30:
                val=past[0]
            else:
                val=value(rng,r,dist)
        user.append((a,sub,r,val))
    y=answer(history,user)
    # Openers deliberately have multiple acceptable continuations. No content
    # words or slot values appear in the user's GREET.
    if intent==L.GREET:
        y.append((L.TOPIC,rng.choice(list(range(L.BASE_S,L.BASE_R-8))),L.NONE,L.NONE))
    return Episode(history,user,y)


def counter_pair(rng, rounds=12, mode="train", kind="now"):
    """Intervene on just one asserted literal, never its echo. Identical prompts.

    A decoy MAY follows both updates. In 'inert' only the decoy changes.
    """
    if rounds<4:
        raise ValueError("need four rounds")
    pool=keys(mode)
    s,r=rng.choice(pool)
    choices=[(u,v) for u,v in pool if (s,r)!=(u,v) and (u==s or v==r)]
    history=[]
    for _ in range(rounds):
        history += round_pair(rng,*rng.choice(choices),mode)
    t0,t1,t2=sorted(rng.sample(range(rounds),3))
    vals=[]
    while len(vals)<4:
        a=value(rng,r,mode)
        if a not in vals:
            vals.append(a)
    for i,t in enumerate((t0,t1,t2)):
        history[2*t:2*t+2]=[(L.SET if i<2 else L.MAY,s,r,vals[i]),(L.HOW,s,L.NONE,L.NONE)]
    q=[(L.FIRST if kind=="first" else L.ASK,s,r,L.NONE)]
    alt=list(history)
    j=2*dict(first=t0,now=t1,inert=t2)[kind]
    alt[j]=(history[j][0],s,r,vals[3])
    return (Episode(history,q,answer(history,q)),Episode(alt,q,answer(alt,q)))


def challenge(rng, name, n):
    if name in ("now","first","inert"):
        return [x for _ in range(n) for x in counter_pair(rng,kind=name)]
    if name=="distant":
        result=[]
        for _ in range(n):
            p,q=counter_pair(rng,rounds=4,kind="now")
            s,r=p.user[0][1:3]
            families=[z for z in keys("train") if z!=(s,r) and (z[0]==s or z[1]==r)]
            tail=[z for _ in range(60) for z in round_pair(rng,*rng.choice(families),"train")]
            for item in (p,q):
                item.history.extend(tail)
                result.append(item)
        return result
    specs={
        "common":(10,1,"train",None),"cross":(10,1,"cross",None),
        "novel":(10,1,"novel",None),"quote":(10,1,"quote",None),
        "ellipsis":(10,1,"ellipsis",L.ASK),"offer":(10,1,"train",L.OFFER),
        "multi":(12,3,"train",None),"list8":(16,8,"train",None),
        "list16":(36,16,"train",None),"long_context":(64,1,"train",None),
        "list_cross":(16,8,"cross",None),"opener":(0,1,"train",L.GREET),
    }
    args=specs[name]
    return [sample(rng,*args,social=False) for _ in range(n)]


def train_batch(rng,b,proxy=False):
    m=rng.choice([1,1,1,2,2,3] if proxy else [1,1,1,1,2,2,3,4])
    rounds=rng.choice([4,6] if proxy else [4,6,8,10,12,14])
    if not proxy and m==1 and rng.random()<.1:
        rounds=0
    return [sample(rng,rounds,m,social=not proxy) for _ in range(b)]
