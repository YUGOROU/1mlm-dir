import random

import torch

from lab import episodes as E, language as L
from lab.memory import Config,make,resolve_column,targets,input_tensors
from lab.deixis import implicit,estimate,install


def test_one_permutable_symbol_sparse():
    ds=implicit(125,4)
    m=make(Config(kind="scan",grammar="RAVS-VRSA",size="micro")).eval()
    h,u=input_tensors([z.observable() for z in ds["empty_tail"]],m.grammar)
    _,target=input_tensors([z.observable() for z in ds["explicit"]],m.grammar)
    assert torch.equal(resolve_column(h,u,L.IT),target)
    assert not torch.equal(u,target)
    assert torch.equal(resolve_column(h[:,:0],u,L.IT),u)
    raw=u.clone()
    install(m,L.IT)
    assert torch.equal(m.prepare(h,u)[2][:,:-1],target)
    assert torch.equal(raw,u)


def test_all_alternatives_count_once():
    m=make(Config(size="micro")).eval()
    result=estimate(m,14,steps=20,batch=6)
    rng=random.Random(215014)
    ex=[e for _ in range(20) for e in E.train_batch(rng,6) if len(e.user)==1 and e.history]
    assert result["n"]==len(ex)>0
    k=max(range(L.VOCAB),key=lambda i:result["contexts"][i])
    assert result["contexts"][k]==sum(k in e.user[0] for e in ex)
    # Compare one complete pass through each original input against the
    # vectorized estimator; padding lengths may differ.
    deltas=[]
    with torch.inference_mode():
        for e in ex:
            h,u=input_tensors([e.observable()],m.grammar)
            y=targets([e.target],m.grammar)
            v=resolve_column(h,u,k)
            deltas.append(float(m.nll(h,u,y).sum()-m.nll(h,v,y).sum()))
    assert abs(sum(deltas)-result["log_likelihood_gain"][k])<.001
