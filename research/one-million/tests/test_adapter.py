import random

import torch
import pytest

from lab import joint as J
from lab import language as L
from lab import repair
from lab import eval_adapter as A
from lab import episodes as E
from lab.train_adapter import Stream
from lab.lexedit import share
from lab.memory import Config,make,input_tensors
from lab.net import counts
from lab.decode_spoken import Cache


def fixture():
    lx=J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)])
    return J.Joint(J.JapaneseLM(),make(Config(size="small")),lx).eval()


def test_compact_projection_exact_and_budget(tmp_path):
    m=fixture()
    share(m.speech,"subject",{L.BASE_S:55,L.BASE_V:90})
    repair.change(m.records,{L.SET:(10,.31),L.MAY:(14,.002)},"quiet")
    assert counts(m)["total"]==999865
    r=random.Random(138)
    ds=[E.sample(r,12,2).observable() for _ in range(12)]
    h,u=input_tensors(ds,m.records.grammar)
    h[0,0,0]=L.WAS
    before=m.records.prepare(h,u)
    J.compact_history(m)
    after=m.records.prepare(h,u)
    assert all(torch.equal(x,y) for x,y in zip(before,after))
    assert counts(m)["total"]==997305
    m.requires_grad_(False)
    J.add_adapters(m.speech)
    assert counts(m)["learned"]==2688 and counts(m)["total"]==999993
    m.save(tmp_path/"test.pt")
    other=J.Joint.load(tmp_path/"test.pt")
    assert counts(other)["total"]==999993
    assert all(torch.equal(x,y) for x,y in zip(before,other.records.prepare(h,u)))


def test_adapter_selective_and_cached():
    torch.manual_seed(255)
    m=fixture()
    x=torch.tensor([[1,k,222,888,J.SEP,56] for k in [J.CHAT,J.VOICE,J.PARSE]])
    speech=m.speech.eval()
    before=speech(x)
    J.add_adapters(speech)
    assert torch.equal(before,speech(x))
    with torch.no_grad():
        for layer in speech.core.blocks:
            layer.adapter.up.weight.normal_(std=.04)
    current=speech(x)
    assert torch.equal(before[:2],current[:2])
    assert not torch.equal(before[2],current[2])
    c=Cache(speech)
    c.advance(x[:,:-1])
    last=c.advance(x[:,-1:])
    assert torch.allclose(current[:,-1],last,atol=1e-6)


def test_frozen_handwritten_and_matched_objectives():
    m=fixture()
    ds=A.written()
    assert len(ds)==12 and all(len(x)==7 for x,b in ds)
    streams=[Stream(m,9263,["知らない"],v) for v in (True,False)]
    for _ in range(16):
        (i,p),(j,q)=[s.sample(9) for s in streams]
        assert i==j
        assert [t for c,t in p]==[t for c,t in q]
        if i==0:
            assert p==q
    assert streams[0].values.hexdigest()==streams[1].values.hexdigest()
    assert streams[0].text.hexdigest()!=streams[1].text.hexdigest()
