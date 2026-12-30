import random
import numpy as np
import pytest
import torch

from lab import trust
from lab import episodes as E
from lab import language as L
from lab import neutral
from lab.net import counts
from lab.memory import make,Config


def test_trust_pairs():
    ds=trust.echo_pairs(5011,32)
    for honest,false in zip(ds[::2],ds[1::2]):
        assert honest.target==E.answer(false.history,false.user)
        assert honest.user==false.user
        diff=[(x,y) for x,y in zip(honest.history,false.history) if x!=y]
        assert len(diff)==1
        a,b=diff[0]
        assert a[:3]==b[:3] and a[0]==L.HEARD and a[-1]!=b[-1]
    batch=trust.random_sessions(5512,48)
    for seq,book in batch:
        assert len(seq)==16
        seen=[]
        for z in seq:
            assert z.y==E.answer(seen,z.u)
            for row in z.u+z.y:
                L.validate(row,book)
            seen+=z.u+z.y


def test_neutral_no_growth():
    model=make(Config(size="small"))
    code=model.read.codes.codes.clone()
    n=counts(model)
    neutral.install(model,"both")
    assert torch.equal(code,model.read.codes.codes)
    assert torch.allclose(model.read.fields.weight[90],model.read.fields.weight[43:83].mean(0))
    assert counts(model)==n


def test_marker_math():
    pytest.importorskip("m1_japanese_lm")
    from lab.marker_recovery import IDS,GROUPS,within,reduced,ID
    torch.manual_seed(1)
    h=torch.randn(8,19,dtype=torch.float64)
    z=torch.randn(8,len(ID),dtype=torch.float64)
    w=torch.randn(len(IDS),19,dtype=torch.float64,requires_grad=True)
    targets=torch.randint(0,len(ID),(8,))
    targets[:3]=torch.tensor(IDS[:3])
    adjusted=within(z,4.)
    for group in GROUPS:
        assert torch.allclose(z[:,group].logsumexp(1),adjusted[:,group].logsumexp(1))
    pooled,smaller=reduced(z,targets)
    true=z.index_copy(1,torch.tensor(IDS),h@w.T)
    small=torch.cat((h@w.T,pooled),1)
    a=torch.nn.functional.cross_entropy(true,targets)
    b=torch.nn.functional.cross_entropy(small,smaller)
    assert torch.allclose(torch.autograd.grad(a,w)[0],torch.autograd.grad(b,w)[0],atol=1e-10)
