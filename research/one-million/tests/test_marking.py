import torch
import pytest
from lab import episodes as E
from lab import marking as M
from lab import language as L
from lab.memory import Config,make,write_weights,both_directions
from lab.net import counts
from lab.experiment import encode


def test_aligned_directions_and_grad():
    torch.manual_seed(442)
    x=torch.randn(4,2,4,10,requires_grad=True)
    y=both_directions(x)
    assert torch.equal(y[:,:,::2],y[:,:,1::2])
    z,n=write_weights(y,torch.tensor([1,0,1,0],dtype=torch.bool)[:,None])
    assert torch.allclose(n[:,:,::2],n[:,:,1::2])
    assert not torch.allclose(z[:,:,::2],z[:,:,1::2])
    (z.square().sum()+n.sum()).backward()
    assert torch.equal(x.grad[:,:,::2],x.grad[:,:,1::2])
    m=make(Config(kind="twoway",size="full"))
    assert counts(m)["total"]==973380


def test_citation_and_reversibility():
    mask=[i%2 for i in range(M.N)]
    ds=M.feedback(115,32)
    m=make(Config(size="small")).eval()
    for b in ds:
        for e in b:
            rows=[M.unmark(M.mark(z,mask),mask) for z in e.history]
            assert rows==e.history and E.answer(rows,e.user)==e.target
    obs=encode(ds[0],m.grammar,"cpu")
    original=m.read.fields.weight.clone()
    z=m.prepare(*obs[:2])
    M.compile_mask(m,L.MAYACK,mask)
    edited=m.prepare(*obs[:2])
    assert torch.equal(original,m.read.fields.weight)
    assert torch.equal(z[3],edited[3]) and not torch.equal(z[1],edited[1])
    for a,b in zip(M.ACTS,mask):
        got=m.read.fields.weight[a]+m.read.history_delta[a]
        assert torch.allclose(got,original[L.MAYACK if b else a],atol=1e-7)
    M.compile_mask(m,L.HEARD,[0]*M.N)
    assert torch.equal(z[1],m.prepare(*obs[:2])[1])
    with pytest.raises(ValueError):
        M.unmark((1,L.SET,44,92,123),[0]*M.N)
