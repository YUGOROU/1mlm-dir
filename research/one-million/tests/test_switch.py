import random

from lab import protocol as P, joint as J, language as L, train_switch as T


def test_two_turn_visibility():
    a=P.note(0,P.MENTION,[L.OPEN])
    b=P.note(2,P.MENTION,[L.OPEN+1])
    c=P.frame(1,0,1,17,P.SUGGEST)
    z=[[],a,[901],[932],[],c,[],b]
    assert P.first_view(z,"switch")==[[901],[932],[],c,[],b]
    assert P.read_again(z,a[:2],"switch")==[[],a,[901],[932],[],c]
    assert P.read_again(z,c[:2],"switch")==z
    assert P.read_again(z,[812,910],"switch")==z
    assert P.read_again(z,[P.NOTE,9],"switch")==[[901],[932],[],c]
    assert z[1]==a


def test_equivalent_labels():
    lx=J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)])
    rng=random.Random(19)
    for key in T.KEYS:
        for _ in range(120):
            doc=T.stories(lx,rng,key)
            rec,bounds=T.encode_story(lx,doc,rng.sample(range(L.OPEN,L.VOCAB),4))
            assert len({P.describe(z.code)["domain"] for z in doc})==(1 if key=="single" else 2)
            normal=T.layout(rec,"all")
            split=T.layout(rec,"switch")
            seq=normal[0][1]
            assert sum([y for _,y in split],[])==seq
            if len(split)==2:
                assert len(split[0][1])==2
                assert split[1][0][-2:]==split[0][1]
            if bounds[1] is not None:
                i,j=bounds[1]
                assert bounds[0][i:j]==lx.decode(doc[-1].code[3:-1])

def test_keep_and_reopen_without_interpreting_utterances():
    a=P.frame(1,1,0,19,P.SUGGEST)
    b=P.frame(1,1,0,20,P.SUGGEST)
    c=P.frame(2,0,1,27,P.SUGGEST)
    hist=[[],a,[],c,[],b]
    assert P.history_view(hist,"reopen")==[[],c,[],b]
    assert P.after_header(hist,a[:2],"reopen","all")==[[],a,[],b]
    assert P.after_header(hist,[P.SEP,33],"reopen","address")==[[],c,[],b]
    assert P.after_header(hist,[P.SEP,33],"summary","all")==[[],c,[],b]
    assert P.after_header(hist,b[:2],"latest","address")==[[],b]
    assert P.after_header(hist,c[:2],"reopen","switch")==[[],c]
    assert P.after_header(hist,b[:2],"summary","address")==[[],a,[],b]
    assert hist==[[],a,[],c,[],b]
