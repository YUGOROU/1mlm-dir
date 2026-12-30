from copy import deepcopy
import random

import torch

from lab import language as L, protocol as P, joint as J
from lab.decode_spoken import generate
from lab.interleave import siblings


def test_causal_rank_and_visible_message_preservation():
    a=P.note(0,P.MENTION,[612])
    b=P.note(1,P.REPLACE,[618])
    c=P.note(0,P.LATEST,[612])
    d=P.frame(0,0,0,2,P.SUGGEST)
    raw=[[101],[22]]
    turns=[[],a,[],b,[],c]+raw+[[],d]
    before=deepcopy(turns)
    assert P.read_again(turns,a[:2],"address")==[[],a,[],c]+raw
    assert P.read_again(turns,a[:2],"recent")==[[],c]+raw+[[],d]
    assert P.read_again(turns,d[:2],"address")==raw+[[],d]
    assert P.read_again(turns,[P.NOTE,P.NOTE_DOMAIN+3],"recent")==raw
    assert P.read_again(turns,[P.SEP,33],"address")==turns
    assert P.read_again(turns,[100,200],"address")==turns
    assert turns==before


def test_kv_restarts_keep_first_two_sampled_symbols():
    torch.manual_seed(144)
    m=J.JapaneseLM().eval()
    orig=[[L.BEG,J.CHAT,700,801,702,707,703],[L.BEG,J.CHAT,701,701],[L.BEG,J.CHAT,703]]
    alt=[[L.BEG,J.CHAT,805],[L.BEG,J.CHAT,801,802,803,804,805,806],[L.BEG,J.CHAT,613]]
    prefix=generate(m,orig,batch=2,limit=2)
    assert all(len(z)==2 and J.END not in z for z in prefix)
    fired=[]
    def rebuild(i,row):
        assert prefix[i]==row
        fired.append(i)
        return alt[i]
    full=generate(m,orig,batch=2,limit=7,read_again=rebuild)
    assert fired==[0,1,2]
    rest=generate(m,[a+p for a,p in zip(alt,prefix)],batch=2,limit=5)
    assert full==[p+x for p,x in zip(prefix,rest)]


def test_interleaved_siblings_not_given_answers():
    r=random.Random(51)
    lx=J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)])
    for k in (2,4):
        for _ in range(6):
            a,b=siblings(lx,r,k,"held")
            assert len(a)==len(b)==6*k
            assert len(set(s.domain for _,_,s in a))==k
            assert sum(x.turns[j].user!=y.turns[j].user for (_,j,x),(_,_,y) in zip(a,b))==1
            assert sum(x.turns[j].text!=y.turns[j].text for (_,j,x),(_,_,y) in zip(a,b))==2
