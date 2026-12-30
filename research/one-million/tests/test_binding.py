import random
import hashlib
from types import SimpleNamespace
import torch
import pytest

from lab import protocol as P, language as L, joint as J, binding, experiences as X
from lab import train_open as O, train_binding as B
from lab.lexedit import construct
from lab.net import counts
from lab.memory import make,Config


def dummy():
    return J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)])


def test_span_roundtrip_edge_and_outside_vocabulary():
    lx=dummy()
    book={}
    for name in ["星の手紙","🍎","き","a b","お弁当セット","雪\u3099"]:
        for text in (name,name+"っていうんだ","今度は"+name,"名前は"+name+"だよ"):
            lo,hi=B.cut(text,name)
            assert B.encode_label((lo,hi))==[lo+2,hi+1]
            t=binding.splice(lx,text,(lo,hi),book)
            assert lx.decode(t,book)==text
            assert sum(L.OPEN<=i<L.VOCAB for i in t)==1
            assert len(binding.indices(lx,text))==len(text)+3
    assert len(book)==6
    for s in [(-1,3),(2,1),(1,1),(0,4)]:
        with pytest.raises(ValueError):
            binding.splice(lx,"abc",s,book)
    with pytest.raises(ValueError):
        binding.splice(lx,"zzz",(0,3),{j:str(j) for j in range(L.OPEN,L.VOCAB)})


def test_profile_independent_of_padding_and_visible_context():
    net=J.JapaneseLM().eval()
    binding.attach(net)
    lx=dummy()
    short="非常に長い名前"
    z=binding.logits(net,lx,[short,"".join([short]*3)])
    torch.testing.assert_close(z[0,:,:len(short)+3],binding.logits(net,lx,[short])[0],atol=1e-5,rtol=1.e-4)
    assert z[0,:,len(short)+3:].isneginf().all()
    loss,_=B.span_loss(net,lx,[(short,(1,len(short))),("別の文",None)],"cpu")
    loss.backward()
    assert net.boundary.weight.grad.abs().sum()>0 and net.core.emb.weight.grad.abs().sum()>0


def test_same_japanese_changed_code_stream():
    lx=dummy()
    data=SimpleNamespace(lx=lx)
    a,b=hashlib.sha256(),hashlib.sha256()
    x,y=random.Random(925),random.Random(925)
    other=random.Random(319)
    for _ in range(7):
        for k in O.NEW:
            O.batch(data,x,True,k,12,a)
            egs,skips,ptr=B.batch(data,y,k,12,b,other)
            assert a.hexdigest()==b.hexdigest()
            for (ctx,seq),skip,(raw,span) in zip(egs,skips,ptr):
                d,act,word=P.read_note(seq[:skip])
                assert (span is not None)==(k=="start")
                if act in (P.MENTION,P.REPLACE,P.LATEST,P.ORIGINAL):
                    assert len(word)==1 and word[0] in ctx and word[0] in seq[skip:]


def test_integrated_budget_and_proper_lookup(tmp_path,monkeypatch):
    m=J.Joint(J.JapaneseLM(),make(Config(size="small")),dummy())
    binding.attach(m.speech)
    J.add_adapters(m.speech)
    freq={k:1 for k in list(L.S_RANGE)[:36]+list(L.V_RANGE)[:120]}
    m.speech.lexical=J.LexicalSharing(construct(freq,"subject"))
    ref=m.speech.lexical.table(m.speech.core.emb.weight).clone()
    binding.compact(m.speech.lexical)
    after=m.speech.lexical.table(m.speech.core.emb.weight)
    torch.testing.assert_close(after,ref,atol=0,rtol=0)
    m.records.read.register_buffer("history_delta",torch.zeros(len(L.ACTS),8))
    m.memo=True
    m.agenda=True
    m.view="latest"
    assert counts(m)["total"]==999926
    m.save(tmp_path/"m.pt")
    model=J.Joint.load(tmp_path/"m.pt")
    assert model.view=="latest" and counts(model)==counts(m)
    monkeypatch.setattr(binding,"choose",lambda *args:[(1,3)])
    code=P.note(0,P.MENTION,[L.OPEN])
    def emit(net,ctx,**kw):
        return [[J.FREE,J.END] if z[1]==J.PARSE else code+[L.OPEN,J.END] for z in ctx]
    monkeypatch.setattr(J,"generate",emit)
    ses=J.Session()
    y=J.reply_batch(model,[ses],["朝星月に行くね"])[0]
    assert y.text=="星月" and y.payload=="星月" and ses.transcript==[[],code]
