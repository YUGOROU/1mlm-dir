from __future__ import annotations
import random

import pytest
import torch

from lab import joint as J
from lab import language as L
from lab import episodes as E
from lab import scenes,pairs
from lab.decode_spoken import Cache
from lab.memory import Config,make
from lab.net import counts
from lab.train_joint import stack


def dummy():
    extra=["今日は","今日","です","。","の集"]
    extra.extend(chr(0x3400+i) for i in range(J.V-J.BASE-len(extra)))
    return J.Lexicon(extra)


def test_lex():
    x=dummy()
    book={}
    for s in ("","今日は雪です。","花見の集合場所は「雪だるま」だね。","☕️？🙂\t\n","あ「雪だるま」","「」"):
        ids=x.encode(s,book)
        assert all(0<=k<J.V for k in ids)
        assert x.canonical(ids,book)==s
    assert len(book)==1 and book[L.OPEN]=="「雪だるま」"
    assert L.ID["集合場所"] in x.encode("花見の集合場所")
    assert x.encode("「雪だるま」",book)==[L.OPEN]
    a=" ".join("「あ"+str(i)+"」" for i in range(100))
    assert x.decode(x.encode(a,book),book)==a
    assert len(book)==64
    with pytest.raises(ValueError):
        x.decode([L.OPEN])
    with pytest.raises(ValueError):
        x.decode([J.FREE],book)
    with pytest.raises(ValueError):
        x.canonical([J.BYTE+v for v in "花見".encode()],book)


def test_scene_and_parallel_pairs():
    rng=random.Random(161)
    x=dummy()
    for i in range(200):
        for rev in (False,True):
            t,seq,book=pairs.plan_pair(rng,1+i%3,rev)
            assert x.decode(x.encode(t,book),book)==t
            code=L.Grammar().encode(seq,rev)
            assert J.parse_generated(code,"agent" if rev else "user",book)==seq
            for a,s,r,v in seq:
                assert s==L.IT or not E.held(s,r)
                assert v<L.OPEN+32
        for kind in ["single","multi","detail","reject","change"]:
            hist,t,meta=scenes.scenario(rng,kind)
            assert len(hist)%2==1
            assert meta["ids"]!=[4,4]
            assert meta["item"] in meta["ok"]
            assert meta["previous"] not in meta["ok"]
            item=scenes.IDEAS[meta["item"]]
            if kind=="detail":
                assert all(s in t for s in item.steps)
            else:
                assert item.name in t and item.reason in t


def test_mask_and_incremental():
    torch.manual_seed(128)
    m=J.JapaneseLM().eval()
    batch=[([1,J.PARSE,68,42,J.SEP],[8,68,93,291,2]),
           ([1,J.CHAT,3,936,2,4],[781,2])]
    x,y,score=stack(batch,"cpu")
    assert score.sum()==7 and score[0].nonzero()[0].item()==4
    cost=m(x,y,score)
    prob=m(x)
    assert torch.allclose(cost,-prob.gather(2,y[:,:,None]).squeeze(2)[score].log(),atol=1.e-5)
    assert torch.allclose(prob.sum(-1),torch.ones_like(x,dtype=torch.float),atol=1.e-5)
    cost.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    c=Cache(m)
    c.advance(torch.tensor([[0,1,J.PARSE,68,42],[1,J.CHAT,3,936,2]]))
    got=c.advance(torch.tensor([[J.SEP],[4]]))
    assert torch.allclose(got[0],prob[0,4],atol=1.e-6)
    assert torch.allclose(got[1],prob[1,5],atol=1.e-6)


def test_save_and_reject_unbound(tmp_path,monkeypatch):
    torch.manual_seed(451)
    m=J.Joint(J.JapaneseLM(),make(Config(size="small")),dummy())
    assert counts(m)["total"]==996443
    path=tmp_path/"demo.pt"
    m.save(path)
    v=J.Joint.load(path)
    assert all(torch.equal(v.state_dict()[k],q) for k,q in m.state_dict().items())
    sess=J.Session()
    monkeypatch.setattr(J,"generate",lambda *args,**kw:[[L.SET,L.BASE_S,L.BASE_R,L.OPEN,L.END]])
    ans=J.reply_batch(v,[sess],["花見は明日だよ。"])[0]
    assert ans.error=="parse/unbound quote"
    assert not ans.text and not sess.history
    assert len(sess.transcript)==2


def test_prior_use_and_overflow_of_titles():
    x=dummy()
    x.allow_titles=True
    book={}
    k=next(iter(J.TITLE_IDS))
    assert x.encode(L.LEX[k],book)==[k]
    assert x.encode("『余興の相談』",book)==[k+1]
    assert x.encode(L.LEX[k+1],book)!=[k+1]
    texts=["『余興の相談』の集合場所は「花瓶橋」です。",L.LEX[k+1],"『余興の相談』だね。"]
    texts+=[f"『はじめての打合せ{i}』の持ち物は「箱{i}」" for i in range(68)]
    encodings=[x.encode(t,book) for t in texts]
    assert [x.canonical(z,book) for z in encodings]==texts
    assert len(book)==72
    assert x.encode("『余興の相談』",book)==[k+1]
