import hashlib
import random
from types import SimpleNamespace
from collections import Counter
import torch
from lab import joint as J,paragraphs as C,protocol as P,train_outline as U
from lab import train_paragraphs as T,days as D
from lab.memory import make,Config


def lex():
    return J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)])


def test_information_split_is_causal():
    a=J.talk_prompt([[],P.frame(0,0,1,4,P.SUGGEST),[620,621]])
    b=J.talk_prompt([[],P.frame(0,0,1,4,P.SUGGEST),[622,621]])
    c=J.talk_prompt([[],P.frame(1,0,1,16,P.SUGGEST),[620,621]])
    views=[C.contexts(w,[J.SEP,33]) for w in (a,b,c)]
    assert views[0][0]==views[1][0]!=views[2][0]
    assert views[0][1]==views[2][1]!=views[1][1]
    assert views[0][1]==J.talk_prompt([[620,621]])+[J.SEP,33]
    assert views[0][0]==J.talk_prompt([[],P.frame(0,0,1,4,P.SUGGEST),[]])+[J.SEP,33]


def test_identical_labels_and_no_three_detailed_teachers():
    lx=lex()
    for key in ("summary","one","two"):
        d=[]
        for mode in U.MODES:
            sig=hashlib.sha256()
            egs,_=U.batch(SimpleNamespace(lx=lx),U.streams(4),key,13,mode,"abc",sig)
            d.append((sig.hexdigest(),sum((y for c,y in egs),[])))
        assert d[0]==d[1] and d[0][0]==d[2][0]
        assert Counter(d[1][1])==Counter(d[2][1])
        assert d[0][1].count(P.EXPAND)==(0 if key=="summary" else 13)
        assert d[0][1].count(P.NEXT)==(13 if key=="two" else 0)


def test_emits_every_token_and_stops_on_failure(monkeypatch):
    x=J.talk_prompt([[620,621]])
    body=P.plan([7,19,31])
    seen=[]
    def generate(net,prompts,limit,temperature,seed,**kw):
        seen.append((prompts,limit))
        if not kw and limit==2:
            return [body[:2],body[:2],[622,623],[J.END],body[:2]]
        if not kw and limit==5:
            return [body[2:],body[2:],[P.ITEM+7,J.END]]
        if not kw and limit==1:
            return [[P.EXPAND],[710]]
        if kw:
            assert kw["pause"]==P.NEXT
            return [[734,J.END]]
        return [[784,J.END] for t in prompts]
    monkeypatch.setattr(C,"generate",generate)
    o=C.respond(None,[x]*5,40,0.,90,None,"split",generate)
    assert o==[body+[P.EXPAND,734,J.END],body+[710,784,J.END],
               [622,623,784,J.END],[J.END],body[:2]+[P.ITEM+7,J.END]]
    assert all(p[-2:]==body[:2] for p in seen[1][0]+seen[2][0])
    assert 620 not in seen[1][0][0] and 620 in seen[2][0][0]


def test_ordinary_turn_is_unchanged(tmp_path):
    torch.manual_seed(9)
    m=J.Joint(J.JapaneseLM(),make(Config(size="small")),lex())
    m.layout="split"
    m.save(tmp_path/"m.pt")
    n=J.Joint.load(tmp_path/"m.pt")
    assert n.layout=="split"
    queries=[J.talk_prompt([[710,711]]),J.voice_prompt([42,46,47])]
    original=C.respond(n.speech,queries,10,0.,9,None,"local")
    assert all(z[:2]!=[J.SEP,33] for z in original)
    assert C.respond(n.speech,queries,10,0.,9,None,"split")==original

