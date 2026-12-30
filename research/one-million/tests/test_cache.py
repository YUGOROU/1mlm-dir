import math
import random

import torch
import pytest

from lab import language as L
from lab.episodes import sample
from lab.experiment import encode
from lab.flat_cache import FlatCache
from lab.memory import Config,DialogueLM,make,shifted
from lab.joint import JapaneseLM
from lab.raw_joint import UsingSpeech
from lab.eval_spoken import score


@pytest.mark.parametrize("kind",["flat","flatcopy"])
def test_flat_inference_equal(kind):
    torch.manual_seed(991)
    rng=random.Random(512)
    for n,t in [(0,1),(7,3)]:
        model=make(Config(kind=kind,size="small",loops=2)).eval()
        ds=[sample(rng,n,t) for _ in range(3)]
        h,u,y=encode(ds,model.grammar,"cpu")
        state=model.prepare(h,u)
        c=FlatCache(model,state)
        x=shifted(y)
        full=model.prob(state,x)
        for j in range(x.size(1)):
            p=c.advance(x[:,j:j+1])
            assert torch.allclose(p,full[:,j],atol=1.e-6,rtol=1.e-5)
        free=model.generate(h,u,limit=17)
        assert torch.equal(free,DialogueLM.generate(model,h,u,limit=17))


def test_raw_joint_matches_direct():
    torch.manual_seed(621)
    m=JapaneseLM().eval()
    speech=UsingSpeech(m)
    pairs=[([1,357,3,611,2,4],[615,672,2]),([1,357,3,21,2,4],[582,2])]
    got=score(speech,pairs)
    for i,(ctx,tail) in enumerate(pairs):
        loss=0.
        for v in tail:
            loss-=math.log(m(torch.tensor([ctx]),last=True)[0,0,v].item())
            ctx=ctx+[v]
        assert abs(loss-got[i])<1e-5
