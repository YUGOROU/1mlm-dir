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


def test_intersected_intervals_and_zero_probabilities():
    from lab.repeat_interval import margins,region
    p=torch.tensor([[.3,.1,.6],[.1,.5,.4],[1.,0.,0.]])
    mask=torch.tensor([[True,True,False],[False,True,False],[True,False,False]])
    bounds=margins(p,mask)
    assert bounds[2].isneginf()
    vals=list(zip(bounds.tolist(),[False,True,True]))
    interval=region(vals,0.)
    assert interval["zero_strictly_inside"]
    for theta in (interval["lower"]+.001,interval["upper"]-.001):
        assert (p.log()+theta*mask).argmax(-1).tolist()==[2,1,0]
    assert (p.log()+(interval["lower"]-.001)*mask).argmax(-1).tolist()!=[2,1,0]
    assert (p.log()+(interval["upper"]+.001)*mask).argmax(-1).tolist()!=[2,1,0]
