import hashlib
import random
from types import SimpleNamespace

import pytest
import torch

from lab import experiences as X
from lab import joint as J
from lab import protocol as P
from lab import days
from lab import eval_open as E
from lab import train_open as T
from lab.memory import make,Config
from lab.net import counts


def dummy():
    return J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)])


def test_names_and_only_one_user_changed():
    lx=dummy()
    for d in range(4):
        t=set(X.pool(d,True))
        assert len(t)==48 and not t.intersection(X.pool(d,False))
    rng=random.Random(628)
    for mode in E.MODES:
        rows=E.suite(lx,1213,mode,8)
        assert len(rows)==16
        for a,b in zip(rows[::2],rows[1::2]):
            assert a.first==b.first and a.last!=b.last and a.acts==b.acts
            assert [j for j,(z,w) in enumerate(zip(a.turns,b.turns)) if z.user!=w.user]==[1]
            assert [j for j,(z,w) in enumerate(zip(a.turns,b.turns)) if z.text!=w.text]==[1,a.acts.index(P.LATEST)]
            for j,t in enumerate(a.turns):
                assert "「" not in t.user and "『" not in t.user
                assert P.split(t.code+[612],True)==(t.code,[612])
                d,act,payload=P.read_note(t.code)
                assert (d,act)==(a.domain,a.acts[j])
                assert P.note(d,act,payload)==t.code
                if payload:
                    assert lx.decode(payload) in t.text
    for _ in range(200):
        for t in X.training(lx,rng,rng.choice(T.NEW)):
            d,_,word=P.read_note(t.code)
            assert lx.decode(word) not in X.pool(d,True)


def test_paired_score_independent_of_code():
    lx=dummy()
    scripts=E.suite(lx,112,"held",4)
    exact=[[J.Output("chat",[],ids=[99,J.END],text=t.text) for t in s.turns] for s in scripts]
    report,z=E.summarize(scripts,exact)
    assert report["paired"]["correct_both"]==report["paired"]["strict_all"]==1
    assert report["paired"]["code_both"]==0
    j=scripts[0].acts.index(P.LATEST)
    exact[0][j].text=exact[1][j].text
    exact[0][j].agenda=scripts[0].turns[j].code
    report,z=E.summarize(scripts,exact)
    assert report["paired"]["correct_both"]==.75
    assert z["correct_both"].shape==(4,2)


def test_note_integrity_and_history(monkeypatch,tmp_path):
    for ids in ([P.NOTE],[P.NOTE,8,12,P.SEP],[P.NOTE,8,14,988,P.SEP],[P.NOTE,8,12,1,P.SEP]):
        with pytest.raises(ValueError):
            P.split(ids,True)
    lx=dummy()
    m=J.Joint(J.JapaneseLM(),make(Config(size="small")),lx)
    m.memo=True
    m.agenda=True
    m.context=320
    m.save(tmp_path/"m.pt")
    m=J.Joint.load(tmp_path/"m.pt")
    assert m.memo and m.agenda and m.context==320 and counts(m)["total"]==996443
    word=lx.encode("青空公園")
    text=lx.encode("まちがい。")
    prefix=P.note(0,P.MENTION,word)
    def fire(net,ctx,**kw):
        return [[J.FREE,J.END] if z[1]==J.PARSE else prefix+text+[J.END] for z in ctx]
    monkeypatch.setattr(J,"generate",fire)
    sess=J.Session()
    y=J.reply_batch(m,[sess],["訂正してね。"])[0]
    assert y.text=="まちがい。" and y.agenda==prefix and sess.transcript==[[],prefix]


def test_training_matched_and_loss():
    lx=dummy()
    net=J.JapaneseLM().eval()
    for k in T.NEW+("router","summary"):
        trial=[]
        for memo in (False,True):
            s=hashlib.sha256()
            egs,skips=T.batch(SimpleNamespace(lx=lx),random.Random(64),memo,k,3,s)
            v,txt,h,_,_=T.loss(net,egs,skips,"cpu")
            assert v.isfinite() and len(h)==sum(skips)
            trial.append((s.hexdigest(),[y[i:] for (_,y),i in zip(egs,skips)],len(txt)))
        assert trial[0]==trial[1]
