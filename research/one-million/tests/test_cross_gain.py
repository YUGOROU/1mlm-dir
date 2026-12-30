"""The fit may see the teacher prefix. It cannot see Japanese replies."""
import random
from types import SimpleNamespace
import torch
from lab import joint as J, protocol as P, cross_gain as G


def test_calibration_prefix_has_no_gold_body():
    lx=J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)])
    egs=G.calibration(lx,random.Random(79857),40)
    for c,y in egs:
        assert c[-1]==J.BOT and len(y)==7
        P.read_habit(y)
    m=SimpleNamespace(speech=J.JapaneseLM().eval(),lexicon=lx)
    data,h=G.collect(m,194,2,"cpu")
    assert len(h)==64 and data['hit'].shape==(112,)
    assert data['plan'].sum()==96
    assert (data['kind']==-1).all()
    assert torch.isfinite(data["x"]).all()
