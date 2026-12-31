import random
from types import SimpleNamespace
import pytest

from lab import joint as J, protocol as P, stories as S, eval_stories as E
from lab import comparison_code as C, language as L


def test_all_raw_fields_roundtrip():
    for slot in (L.OPEN,L.VOCAB-1):
        for f in (None,*range(6)):
            for now in (None,*range(6)):
                for a in range(7):
                    v=P.story(slot,f,now,a)
                    assert P.describe(v)==dict(action="story",register=slot,first=f,now=now,intent=a)
                    assert P.split(v+[71],True,True,True)==(v,[71])
                    with pytest.raises(ValueError):
                        P.split(v+[71],True,True)
        for spec in C.SCHEMES:
            c=C.Scheme(spec)
            for a in (0,1,2,3):
                v=P.comparison(c.name,slot,2,3,a)
                assert P.describe(v,c.name)==dict(action="comparison",register=slot,good=2,bad=3,intent=a)
                assert P.split(v+[1],comparison=c.name)==(v,[1])
                with pytest.raises(ValueError):
                    P.split(v+[1])
    for args in [(291,-35,0,0),(291,6,3,0),(355,1,2,0),(18,0,0,0),(291,1,2,7)]:
        with pytest.raises(ValueError):
            P.story(*args)


def test_story_labels_and_support():
    lx=J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)])
    r=random.Random(91)
    for i in range(700):
        kind=S.ACTS[i%7]
        e,d=S.conversation(r,kind)
        assert S.ACTS[d[-1].intent]==kind
        for z in d:
            if z.first is not None:
                assert not S.held(z.first,z.now)
            assert z.response in S.reference(e,z.intent,z.first,z.now)
        (src,t),ptr=S.encode(lx,(e,d),315)
        assert src[-1]==J.BOT and 315 in src and t[-1]==J.END
        assert P.describe(t[:7])["register"]==315
        assert lx.decode(t[7:-1],{315:e})==d[-1].response
        assert (ptr[1] is not None)==(kind=="tell")


def test_human_style_panel_and_paired_inputs():
    assert len(E.written())==20
    for x in E.written():
        assert x.sequence[0][-1].count(x.event)==1 and x.event not in S.EVENTS
    for k in E.MODES[1:]:
        cases=E.cases(k,21,785)
        for a,b in zip(cases[::2],cases[1::2]):
            assert a.event==b.event
            assert sum(x[-1]!=y[-1] for x,y in zip(a.sequence,b.sequence))==1
            if k!="directive":
                assert S.held(*a.sequence[-1][1:3]) and not S.held(*b.sequence[-1][1:3])
                assert a.sequence[-1][-1]==b.sequence[-1][-1]


def test_visible_conversation_not_scored_from_codes(monkeypatch):
    ds=E.cases("new",6,43)
    def fake(m,h,us,limit):
        replies=[]
        for d,s in zip(ds,h):
            j=len(s.history)
            a,f,b,u=d.sequence[j]
            s.history.append(1)
            text=S.reference(d.event,a,f,b)[0]
            replies.append(J.Output(text=text,mode="chat"))
        return replies
    monkeypatch.setattr(E,"reply_batch",fake)
    scores,_=E.evaluate(SimpleNamespace(),ds,"new")
    assert scores["both"]["strict"]==6
    assert scores["counts"]["plan"]==0
