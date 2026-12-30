"""Explicit, slow reference for WSP repetition scores and cached decoding."""
import random
import torch
from lab import echo as E, spoken as S
from lab.decode_spoken import Cache
from lab.eval_spoken import score


def literal(seq,v):
    if v==S.END:
        return E.STOP
    actors=[j for j,i in enumerate(seq) if i in (3,4)]
    last=actors[-1] if actors else None
    if v<5:
        return 0
    extended=seq+[v]
    for n in reversed(range(1,min(E.MAX_LEN,len(seq))+1)):
        target=extended[-n:]
        if min(target)<5:
            continue
        users=hist=self=0
        for j in range(n-1,len(seq)):
            if seq[j+1-n:j+1]!=target:
                continue
            before=[i for i in actors if i<=j]
            if last is not None and j>last:
                self+=1
            elif before and seq[before[-1]]==seq[last]:
                hist+=1
            else:
                users+=1
        if users+hist+self:
            return (n-1)*4+(4 if self>=2 else 3 if self else 2 if hist else 1)
    return 0


def test_rolling_mask_equals_bruteforce():
    rng=random.Random(7)
    seqs=[[rng.choice([1,2,3,4,5,5,6,7]) for _ in range(24)] for i in range(12)]
    seqs.append([1,3,8,9,2,4,8,9,2,3,9,8,2,4]+[8,9]*5)
    x=torch.tensor(seqs)
    loc=x.ne(0).nonzero(as_tuple=True)
    expected=[[literal(seq[:j+1],v) for v in range(10)] for seq in seqs for j in range(len(seq))]
    got=E.classes(x,loc,10)
    assert torch.equal(got,torch.tensor(expected))
    assert got[-1,8]==24


def test_compressed_cost_is_exact():
    torch.manual_seed(476)
    x=torch.randint(0,15,(8,18))
    loc=x.ne(0).nonzero(as_tuple=True)
    p=torch.randn(len(loc[0]),15,dtype=torch.double).softmax(-1)
    y=torch.randint(0,15,(len(p),))
    cat=E.classes(x,loc,15)
    masses=E.totals(p,cat)
    for d in (1,25):
        theta=torch.randn(d,dtype=torch.double)
        alt=(p.log()+E.expand(theta)[cat]).softmax(-1)
        rows=torch.arange(len(p))
        diff=p[rows,y].log()-alt[rows,y].log()
        torch.testing.assert_close(diff,E.change(masses,cat[rows,y],theta))


def test_cache_matches_dense_cost_and_scoring():
    torch.manual_seed(17)
    m=S.SpokenLM("shift").eval()
    a=E.Calibrated(m,torch.randn(25)).eval()
    row=[1,3,19,15,2,4,20,15,20,15]
    seq=torch.tensor([row+[19]])
    with torch.inference_mode():
        costs=a(seq[:,:-1],seq[:,1:])
        cache=Cache(a)
        z=cache.advance(torch.tensor([[0,0]+row[:6]]))
        for j in range(6,len(row)+1):
            torch.testing.assert_close(-z[0,seq[0,j]].log(),costs[0,j-1],atol=2e-5,rtol=0)
            z=cache.advance(seq[:,j:j+1])
        r=score(a,[(row[:6],row[6:]+[19])])
        assert abs(r[0]-float(costs[0,5:].sum()))<2.e-5

