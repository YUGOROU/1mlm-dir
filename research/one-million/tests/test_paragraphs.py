import random

import pytest
import torch

from lab import paragraphs as C, joint as J, protocol as P, language as L
from lab import train_paragraphs as T
from lab.memory import Config, make
from lab.decode_spoken import generate


def simple():
    return J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)])


def test_identical_targets_and_page_starts():
    rng=random.Random(1)
    for n in (1,2):
        for _ in range(7):
            doc=T.make(simple(),rng,n)
            long=T.format_example(*doc,"stream")
            short=T.format_example(*doc,"local")
            assert len(long)==1 and len(short)==n+1
            assert long[0][1]==sum((y for c,y in short),[])
            assert long[0][0]==short[0][0]
            plan=doc[1][:7]
            assert len(P.outline_items(plan))==n
            assert P.describe(plan)["items"]==P.outline_items(plan)
            assert short[-1][0][-2]==L.NONE
            assert short[1][0][-3]==plan[2]
            ids,text=C.split(simple(),{},long[0][1][:-1])
            assert ids==plan and len(text.splitlines())==n
            assert text.count("。")==6*n
    with pytest.raises(ValueError):
        T.make(simple(),rng,3)
    with pytest.raises(ValueError):
        P.outline_items([P.SEP,33,L.NONE,P.ITEM,L.NONE,P.SUMMARY,P.SEP])


def test_causal_cursor_end_and_overrun(monkeypatch):
    a,b=P.outline([1,12,25]),P.outline([2])
    calls=[]
    def fake(net,prompts,**kw):
        calls.append(prompts)
        assert kw["pause"]==P.NEXT
        if len(calls)==1:
            return [[710,L.END],[715,P.NEXT]]
        return [[719,L.END]]
    monkeypatch.setattr(C,"generate",fake)
    seq=[a+[P.EXPAND],b+[P.EXPAND],[681,L.END]]
    C.continuation(None,seq,limit=30)
    assert calls[0][0]==P.page_prompt(a[2:5],0)
    assert calls[0][1]==P.page_prompt(b[2:5],0)
    assert calls[1][0][-3:-1]==[L.NONE,L.NONE]  # A bad request is still served.
    assert seq[0][8:]==[710,L.END]  # No compulsory completion of unseen pages.
    assert seq[1][8:]==[715,P.NEXT,719,L.END]
    assert seq[2]==[681,L.END]
    with pytest.raises(ValueError):
        C.split(simple(),{},a+[P.EXPAND,710,P.NEXT])


def test_no_syntax_forcing_and_pause(tmp_path):
    torch.manual_seed(71)
    m=J.Joint(J.JapaneseLM(),make(Config(size="small")),simple())
    m.layout="local"
    m.save(tmp_path/"p.pt")
    model=J.Joint.load(tmp_path/"p.pt")
    assert model.layout=="local"
    contexts=[J.talk_prompt([[715,841]]),J.talk_prompt([[711]])]
    full=generate(model.speech,contexts,limit=6)
    k=full[0][0]
    paused=generate(model.speech,contexts,limit=6,pause=k)
    assert paused[0]==[k]
    assert paused[1]==full[1][:len(paused[1])]
    assert generate(model.speech,contexts,limit=6,pause=k,pause_position=7)==full

def test_long_scoring_and_order():
    from lab.eval_paragraphs import grade
    from lab import scenes as S
    by_id=[T.explanation(random.Random(899+x.idx),x) for x in S.IDEAS]
    for k,t in enumerate(by_id):
        y=J.Output(agenda=P.outline([k]),text=t,ids=[700,L.END])
        assert grade(y,[k])["forms"], (k,t)
    y=J.Output(agenda=P.outline([1,23,27]),text="\n".join(by_id[k] for k in (1,23,27)),ids=[700,L.END])
    assert grade(y,[1,23,27])["joint"]
    assert not grade(y,[1,27,23])["exact"]
    y.text=y.text.replace(S.IDEAS[1].steps[-1],"できあがりだよ")
    assert grade(y,[1,23,27])["plan"] and not grade(y,[1,23,27])["exact"]
    y.ids=[700]
    assert not grade(y,[1,23,27])["stopped"]

