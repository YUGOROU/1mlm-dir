from types import SimpleNamespace
from dataclasses import replace
import random

import pytest

from lab import comparison_code as C, comparing as Q, eval_compare as E
from lab import joint as J, protocol as P, language as L, train_compare as T


def miniature():
    return SimpleNamespace(lx=J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)]))


def test_schedule_preserves_visible_data_and_label_budget():
    hashes=set()
    sizes=set()
    for s in (C.HAND,"GRB.GRB.101","RGB.GBR.101","RBG.BRG.000"):
        d=T.Source(miniature(),23,s)
        n=expected=padded=0
        for k in T.SPECIAL:
            rows,pointers=d.batch(k,17)
            n+=sum(len(x)+len(y) for x,y in rows)
            expected+=sum(len(y) for x,y in rows)
            padded+=max(len(x)+len(y) for x,y in rows)*len(rows)
            if k=="routing":
                assert all(x[1]==J.PARSE and y==[J.FREE,J.END] for x,y in rows)
            else:
                assert all(P.read_comparison(y[:7],s)["intent"]==Q.ACTS.index(k) for x,y in rows)
            assert all(b is None or 0<=b[0]<b[1]<=len(txt) for txt,b in pointers)
        hashes.add((d.examples.hexdigest(),d.targets.hexdigest()))
        sizes.add((n,expected,padded))
    assert len(hashes)==len(sizes)==1


def test_all_language_roundtrips_and_no_training_held():
    r=random.Random(874)
    lx=miniature().lx
    for spec in C.SCHEMES:
        lang=C.Scheme(spec).name
        for act in Q.ACTS:
            doc=Q.training(r,act)
            assert not any(C.withheld(z.offer.good,z.offer.bad) for z in doc)
            (x,y),ptr=Q.encode(lx,doc,[300,310],lang)
            code,b=P.split(y[:-1],True,True,True,lang)
            last=doc[-1]
            bits=P.read_comparison(code,lang)
            assert Q.ACTS[bits["intent"]]==act and (bits["good"],bits["bad"])==(last.offer.good,last.offer.bad)
            book={300+i*10:z.offer.name for i,z in enumerate(doc[:2]) if z.intent==Q.ADD}
            assert lx.decode(b,book)==last.response
            assert ptr[0]==last.user
            assert y[-1]==J.END and x[-1]==J.BOT
    with pytest.raises(ValueError):
        P.comparison(C.HAND,L.OPEN-1,2,4,0)


def test_preserved_priority_swaps_and_control_inputs():
    for k in E.MODES:
        docs=E.cases(k,19,18)
        assert len(docs)==(32 if k.endswith("written") else 38)
        assert docs==E.cases(k,19,18)
        for a,b in zip(docs[::2],docs[1::2]):
            assert (a.terms,a.descriptions)==(b.terms,b.descriptions)
            assert a.questions[0][0]!=b.questions[0][0]
            assert a.questions[0][1].good!=b.questions[0][1].good
            assert E.inject(a,C.HAND)==E.inject(b,C.HAND)
            assert len(a.turns(True))==len(a.questions)
            assert len(a.turns(False))==len(a.questions)+len(a.terms)
            if k=="revise":
                assert a.questions[-1][0]==b.questions[-1][0]
                assert a.questions[2][1]==a.questions[1][1]==b.questions[0][1]
            if not k.endswith("written"):
                assert len(a.terms)==(3 if k in ("triple","both","giventhree") else 2)
                for t in a.terms:
                    assert C.withheld(t.good,t.bad)==(k in ("held","heldplain","both","givenheld","giventhree"))
                    assert (t.name.strip("「」") in Q.NAMES)==(k in ("marked","plain"))
                    assert t.name.startswith("「")== (k not in ("plain","novel","heldplain"))
            for c in (a,b):
                trace=[]
                for u,t,act in c.turns(False):
                    span=Q.cut(u,t.name) if act==Q.ADD and not t.name.startswith("「") else None
                    o=J.Output(mode="chat",text=Q.answers(t,act)[0],payload=t.name,interval=span,
                               agenda=P.comparison(C.HAND,L.OPEN+c.terms.index(t),t.good,t.bad,act))
                    z=E.grade(o,(u,t,act),C.HAND,c.terms)
                    trace.append(z)
                    assert z["mentions"]
                    wrong=replace(o,text=Q.answers(t,act)[0]+"ほか")
                    f=E.grade(wrong,(u,t,act),C.HAND,c.terms)
                    assert f["planned"] and not f["strict"]
                assert all(E.metrics(trace).values())


def test_aligned_controls_and_unchanged_names():
    for left,right in (("marked","plain"),("fresh","novel"),("held","heldplain")):
        for a,b in zip(E.cases(left,12,4),E.cases(right,12,4)):
            assert all(x.replace("「","").replace("」","")==y for x,y in zip(a.descriptions,b.descriptions))
            assert a.questions[0][0]==b.questions[0][0]
    for a,b in (("given","fresh"),("givenwritten","written"),("givenheld","held"),("giventhree","both")):
        assert E.cases(a,16,4)==E.cases(b,16,4)
