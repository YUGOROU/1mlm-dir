import pytest
import torch
from lab.spoken import Codec, VOC, BASE, SpokenLM, SpanHead


def test_utf8():
    c=Codec(''.join(chr(i+39) for i in range(VOC-BASE)))
    for s in ("空港で🍜", "僕はリシリ。", "ABC", "『かな』？", "", "か\u3099"):
        d=[[0,s],[1,"はい"]]
        assert c.decode_dialog(c.encode_dialog(d)) == d
    with pytest.raises((ValueError, UnicodeDecodeError)):
        c.decode_dialog([1,3,5+255,2])


def test_match():
    head=SpanHead(128,"shift")
    x=torch.tensor([[3,7,8,9,2,3,7,8,9,4,3,7,7]])
    z=head.match(x)[0]
    for i in range(x.size(1)):
        for j in range(x.size(1)):
            for n in (1,2,3):
                yes=(i+1>=n and j>=n and torch.equal(x[0,i+1-n:i+1],x[0,j-n:j]))
                assert z[n-1,i,j].item() == int(yes)


@pytest.mark.parametrize("mode",["base","pointer","shift","plastic"])
def test_autoregressive(mode):
    torch.manual_seed(17)
    m = SpokenLM(mode).eval()
    x=torch.randint(0,24,(4,32))
    y=x.roll(-1,1)
    p=m(x)
    assert torch.allclose(p.sum(-1),torch.ones_like(x,dtype=torch.float),atol=1e-5)
    lp=-p.gather(-1,y[:,:,None]).squeeze(-1).log()
    assert torch.allclose(m(x,y),lp,atol=1.e-5)
    assert torch.allclose(p[:,12],m(x[:,:13], last=True)[:,0],atol=1.e-6)
    if mode=="shift":
        assert not m.head.kernel.requires_grad
        assert m.head.kernel.numel()+m.head.bias.numel()==39


@pytest.mark.parametrize("mode",["base","pointer","shift","plastic"])
def test_cache(mode):
    from lab.decode_spoken import Cache
    torch.manual_seed(142)
    m = SpokenLM(mode,loops=2,drop=0.).eval()
    x=torch.tensor([[0,0,0,3,5,5,8],[0,0,3,20,7,9,14],[3,5,8,5,8,9,3]])
    cache=Cache(m)
    add=x
    for _ in range(4):
        p=cache.advance(add)
        for i,off in enumerate([3,2,0]):
            q=m(x[i:i+1,off:],last=True)[0,0]
            assert torch.allclose(q,p[i],atol=1.e-5,rtol=2.e-5)
        add=torch.randint(0,15,(3,1))
        x=torch.cat((x,add),dim=1)
