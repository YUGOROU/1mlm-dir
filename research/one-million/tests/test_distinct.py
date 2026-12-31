import numpy as np
import torch

from lab import search_distinct as D


def test_exact_gradient_on_a_strict_subset_including_entropy():
    rng=np.random.default_rng(14)
    ids=rng.choice(len(D.X),size=29,replace=False)
    w=rng.normal(size=D.X.shape[1])
    f=torch.from_numpy(D.X[ids])
    logits=torch.tensor(w,requires_grad=True)
    prob=(f@logits).softmax(0)
    rewards=torch.randn(len(ids),dtype=torch.double)
    obj=prob@rewards-D.R.ENTROPY*(prob*prob.log()).sum()
    obj.backward()
    for estimate in (np.zeros(len(ids)),rewards.numpy(),rng.normal(size=len(ids))):
        g=np.sum([float(p)*D.gradient(w,ids,j,float(r),estimate)
                  for j,(p,r) in enumerate(zip(prob.detach(),rewards))],0)
        np.testing.assert_allclose(g,logits.grad.numpy(),rtol=1.e-10,atol=1.e-12)
    # A perfect control variate leaves the same gradient at every draw.
    np.testing.assert_allclose(D.gradient(w,ids,0,float(rewards[0]),rewards.numpy()),
                               logits.grad.numpy(),rtol=1.e-10,atol=1.e-12)


def test_no_replacement_and_callback_only():
    for seed in range(4):
        first=None
        for method in ("unique",*D.EXTRA):
            visited=[]
            def score(i):
                assert 0<=i<len(D.X) and i not in visited
                visited.append(i)
                return np.sin(i*1.2)
            keys,val,best=D.search(score,method,seed)
            assert len(set(visited))==len(keys)==48 and np.array_equal(keys,visited)
            for j,k in enumerate(best):
                assert k==keys[np.argmax(val[:j+1])]
            if first is not None:
                np.testing.assert_array_equal(first,keys[:6])
            first=keys[:6]
            shorter=D.search(lambda i:np.sin(i*1.2),method,seed,24)
            np.testing.assert_array_equal(shorter[0],keys[:24])


def test_intercept_and_uncertainty():
    score=np.ones(11)*3.2
    pred,scale=D.regression(list(range(11)),score)
    np.testing.assert_allclose(pred,np.ones(len(pred))*3.2)
    assert np.isfinite(scale).all() and scale.min()>0
    assert D.paired(score,score)["difference"]==0.
