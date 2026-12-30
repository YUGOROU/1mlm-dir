import random

import numpy as np
import torch

from lab import episodes as E
from lab.memory import Config,make
from lab.reverse import features,optimize
from lab.heads import inspect,matched
from lab.evaluate import data


def test_rotation_small_or_many_clauses():
    torch.manual_seed(97)
    m=make(Config(kind="scan",size="micro",grammar="VARS-SAVR")).eval()
    rng=random.Random(12)
    for _ in range(5):
        ds=E.train_batch(rng,8)
        p,d=features(m,ds,True)
        assert len(p)==sum(len(e.target)*4+1 for e in ds)
        assert d.shape[0]==len(p)
        assert not hasattr(m.read,"reverse")
    for first in [False,True]:
        ds=matched(data(1212,"now",6),first)
        v=inspect(m,ds)
        got=v["final_prob_first" if first else "final_prob_now"]
        torch.testing.assert_close(got,v["correct_prob"])


def test_convex_optimum_and_inert_actions():
    p=np.array([.9,.1,.25,.1])
    d=np.array([[-.8,0.,0.],[.8,0.,0.],[0.,.75,0.],[0.,0.,0.]])
    w,report=optimize(p,d,0.)
    assert np.allclose(w,[.5,1.,0.])
    assert report["nll_after"]<report["nll_before"]
    w,_=optimize(p,d,50.)
    assert np.allclose(w,[0.,0.,0.])
