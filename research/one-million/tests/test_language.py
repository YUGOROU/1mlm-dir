import random
import pytest
from lab import language as L
from lab.episodes import answer,counter_pair,sample,held,challenge,train_batch


def test_roundtrip():
    rng=random.Random(380)
    for name in ("common","cross","novel","quote","ellipsis","offer","opener","multi","list8","list_cross"):
        for ex in challenge(rng,name,5):
            for p in L.ORDERS:
                g=L.Grammar(user=p,reply=p[::-1])
                for z,out in ((ex.history,False),(ex.user,False),(ex.target,True)):
                    assert g.parse(g.encode(z,out),out)==z
    for bad in ([L.SET,L.NONE,L.NONE,L.NONE,L.END],[L.END,L.END],[L.BEG]):
        with pytest.raises(ValueError):
            L.Grammar().parse(bad,False)


def test_cross():
    rng=random.Random(711)
    for _ in range(250):
        for e in train_batch(rng,12):
            for _,s,r,v in e.history+e.user+e.target:
                assert not held(s,r)
                if s in L.S_RANGE:
                    assert s < L.BASE_R-8
                if v in L.V_RANGE:
                    assert (v<L.OPEN and (v-L.BASE_V)%24<20) or L.OPEN<=v<L.OPEN+32
    for ex in challenge(rng,"cross",128):
        for _,s,r,v in ex.user:
            assert held(s,r)


def test_counter():
    rng=random.Random(61)
    for mode in ("now","inert","first"):
        for _ in range(100):
            a,b=counter_pair(rng,kind=mode)
            assert a.user==b.user
            assert sum(row!=alt for row,alt in zip(a.history,b.history))==1
            assert (a.target==b.target)==(mode=="inert")


def test_semantics():
    i=L.ID
    s,r,v,w=map(i.__getitem__,("散歩","集合場所","駅前","広場"))
    h=[(L.SET,s,r,v),(L.MAY,s,r,w)]
    assert answer(h,[(L.CHECK,s,r,w)])==[(L.FIX,s,r,v)]
    h.append((L.CLEAR,s,r,L.NONE))
    assert answer(h,[(L.ASK,s,r,L.NONE)])==[(L.BLANKED,s,r,L.NONE)]
    h.append((L.SET,s,r,w))
    assert answer(h,[(L.ASK,L.IT,r,L.NONE)])==[(L.VALUE,s,r,w)]
    assert answer(h,[(L.FIRST,s,r,L.NONE)])==[(L.WAS,s,r,v)]
    assert L.text(answer(h,[(L.OFFER,s,r,v)]))=="散歩の集合場所は広場で決めてたよ。散歩の集合場所は駅前が候補だね。"
