import copy
import math
import random
from collections import Counter
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from lab import language as L
from lab.episodes import sample,answer,challenge
from lab.memory import Config,make
from lab.experiment import encode, teacher
from lab.evaluate import evaluate,decode,parse_output
from lab.stress import variant, gaps
from lab.edit import install
from lab.spoken import SpokenLM
from lab.eval_spoken import delayed_term,score
from lab.search import features,ACTIONS


def test_vocab_matrix():
    assert len(ACTIONS)==576==len(set(ACTIONS))
    assert torch.unique(features(),dim=0).shape[0]==len(ACTIONS)


def test_gap():
    short,long=gaps(5190,18,2),gaps(5190,18,100)
    for a,b in zip(short,long):
        assert a.target==b.target==answer(b.history,b.user)
        assert a.history==b.history[:len(a.history)]
        assert len(b.history)==208


def test_install():
    rng=random.Random(713)
    ds=challenge(rng,"now",2)
    m=make(Config(size="micro")).eval()
    h,u,y=encode(ds,m.grammar,"cpu")
    assert torch.equal(m.prepare(h,u)[0],variant(m,"scale1.0").prepare(h,u)[0])
    with torch.no_grad():
        s=variant(m,"trim0.03")
        s.read.scores.linear.bias.copy_(torch.tensor([-50.,50.,0.,.1]))
        _,w,*_=s.prepare(h,u)
        assert w[:,:,0].sum().item()==0
        assert (w[:,:,1,-1]==1.).all()
        assert torch.isfinite(w).all()
        assert torch.isfinite(s.nll(h,u,y)).all()


def test_score():
    m=SpokenLM("shift").eval()
    ds=[([3,4],[5,6,2]),([3,2],[8,2]),([1,3,6,5],[5,4,2])]
    stats=score(m,ds)
    for v,(x,y) in zip(stats,ds):
        q=0.
        for sym in y:
            q-=math.log(m(torch.tensor([x]),last=True)[0,0,sym].item())
            x=x+[sym]
        assert abs(q-v)<1.e-4


def test_delayed():
    d=[[0,"映画に行きたい。"],[1,"いいね。"],[0,"紅茶を買った。"],[1,"おいしそう。"],
       [0,"どこに行こう？"],[1,"近所はどう？"],[0,"さっきの話、覚えてる？"],[1,"紅茶の話だね。"]]
    assert delayed_term(d)=="紅茶"
    d[-2][1]="さっきの紅茶は？"
    assert delayed_term(d) is None
