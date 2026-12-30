import random
import pytest
import torch
from lab.memory import Config, make, input_tensors, targets, write_weights, Codes, shifted
from lab.net import counts
from lab.episodes import sample
from lab.language import VOCAB


def test_equality():
    x=torch.arange(VOCAB).repeat(4,1).T[None]
    m=Codes()
    c=m(x,x)
    assert torch.equal(c[0],torch.eye(VOCAB)[:,:,None].expand(-1,-1,4))
    assert not any(p.requires_grad for p in m.parameters())


def test_scan():
    p=torch.tensor([.5,.25,.80])
    z=torch.logit(p).expand(2,3)
    w,a=write_weights(z,torch.tensor([[True],[False]]))
    assert torch.allclose(w,torch.tensor([[.5,.125,.30],[.075,.05,.8]]))
    assert torch.allclose(a,torch.tensor([.075,.075]))
    assert torch.allclose(w.sum(-1)+a,torch.ones(2))
    z=torch.randn(12,2,4,400)*10
    w,a=write_weights(z,torch.tensor([True,False,False,True])[:,None])
    assert torch.allclose(w.sum(-1)+a,torch.ones_like(a),atol=1e-5)


@pytest.mark.parametrize("kind",["flat","flatcopy","scan","soft","learn","soft_learn","order_learn","nocopy"])
@pytest.mark.parametrize("rounds",[0,4])
def test_causal(kind,rounds):
    rng=random.Random(100)
    d=[sample(rng,rounds,2) for _ in range(4)]
    torch.manual_seed(50)
    m=make(Config(kind=kind,grammar="SRVA-AVRS",size="micro")).eval()
    h,u=input_tensors([e.observable() for e in d],m.grammar)
    y=targets([e.target for e in d],m.grammar)
    x=shifted(y)
    mem=m.prepare(h,u)
    p=m.prob(mem,x)
    assert p.min().item()>=0
    assert torch.allclose(p.sum(-1),torch.ones_like(y,dtype=torch.float),atol=2e-5)
    for i in [0,2,5]:
        assert torch.allclose(p[:,i],m.prob(mem,x[:,:i+1],last=True)[:,0],atol=1e-6)
    m.nll(h,u,y).mean().backward()
    assert all(torch.isfinite(k.grad).all() for k in m.parameters() if k.grad is not None)


def test_budgets():
    for kind in ["flat","flatcopy","scan","soft","learn","soft_learn","order_learn","nocopy"]:
        for n in (1,2):
            m=make(Config(kind=kind,loops=n))
            assert 850000<=counts(m)["total"]<=1_000_000


def test_run_length_gradient_equivalence():
    # Both directions, including the residual probability of no selection.
    torch.manual_seed(10)
    g=torch.randn(4,6,requires_grad=True)
    reps=torch.tensor([1,8,3,1,7,5])
    direction=torch.tensor([True,False,True,False])[:,None]
    z,null=write_weights(g,direction,reps.float())
    expanded,remain=write_weights(torch.repeat_interleave(g,reps,dim=-1),direction)
    mass=torch.stack([a.sum(-1) for a in expanded.split(reps.tolist(),-1)],-1)
    assert torch.allclose(mass,z,atol=1.e-6)
    assert torch.allclose(null,remain,atol=1.e-6)
    probe=torch.randn_like(g)
    a=torch.autograd.grad((probe*z).sum()+null.sum(),g)[0]
    b=torch.autograd.grad((probe*mass).sum()+remain.sum(),g)[0]
    assert torch.allclose(a,b,atol=1.e-6)
