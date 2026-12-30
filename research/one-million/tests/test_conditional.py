import itertools
import numpy as np
import torch
from lab import conditional as C
from lab.memory import Config,make
from lab import sessions as D


def test_episode_survival_and_causal_targets():
    torch.manual_seed(17)
    m=make(Config(size="small")).eval()
    ds,env=C.environment(m,293,4)
    a,b,n=C.passes(m,env)
    assert np.isfinite(n) and a.shape==(16,4) and b.shape==(16,)
    assert C.returns(a,b,n)["success"]==0.
    for source,(steps,_) in zip(zip(*C.sequences(ds)),ds):
        assert len(source)==len(steps) and not source[0].history
        assert source[-1].history==sum([t.u+t.y for t in steps[:-1]],[])
    case=np.array([[True,True],[False,True],[True,True]])
    score=C.returns(case,np.array([1,1,0,1],dtype=bool),0.)
    assert score["prefix"]==4/6 and score["echo"]==.5 and score["success"]==.5


def test_paired_policy_gradient_with_interaction():
    # Integrate all possible auxiliary samples. No stochastic tolerance.
    logits=torch.tensor([.2,-1.,.6],dtype=torch.float64,requires_grad=True)
    p=logits.sigmoid()
    z=torch.tensor(list(itertools.product([0.,1.],repeat=3)),dtype=p.dtype)
    weight=torch.where(z.bool(),p[None],1-p[None]).prod(-1)
    def value(b):
        return .5*b[:,0]+b[:,1]-b[:,0]*b[:,1]*b[:,2]
    exact=torch.autograd.grad(weight@value(z),logits)[0]
    total=torch.zeros_like(p)
    idx=torch.arange(3)
    for u,w in zip(z,weight):
        b=u.expand(6,-1).clone()
        b[::2, :].fill_diagonal_(0)
        b[1::2, :].fill_diagonal_(1)
        total+=C.policy_gradient(b,value(b),p,idx)*w
    torch.testing.assert_close(total,exact)
