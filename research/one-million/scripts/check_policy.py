"""Verify policy gradients over integer-valued synthetic grammars.

Run from the research directory with python -m scripts.check_policy.
No argument, file, network, or model is needed.
"""
from __future__ import annotations

import numpy as np

from lab.search_distinct import X,gradient,regression,search


def check():
    rng=np.random.default_rng(340817)
    w=.3*rng.standard_normal(X.shape[1])
    score=np.cos(np.arange(len(X))*.31)+X@rng.standard_normal(X.shape[1])
    history=rng.choice(len(X),size=34,replace=False)
    ids=np.setdiff1d(np.arange(len(X)),history)
    proxy=regression(history.tolist(),score[history].tolist())[0][ids]
    beta=.005

    def p(x):
        v=X[ids]@x
        y=np.exp(v-v.max())
        return y/y.sum()

    def mean(x):
        q=p(x)
        return q@(score[ids]-beta*np.log(q))

    exact=sum(weight*gradient(w,ids,j,score[i],proxy,beta) for j,(i,weight) in
              enumerate(zip(ids,p(w),strict=True)))
    eye=np.eye(len(w))*1.e-5
    finite=np.array([(mean(w+e)-mean(w-e))/2.e-5 for e in eye])
    error=np.abs(exact-finite).max()
    assert error<1.e-8
    print("Maximum gradient error",float(error))

    for name in ("unique","distinct","corrected","ucb"):
        calls=[]
        def evaluate(i):
            assert i not in calls
            calls.append(i)
            return score[i]
        visits,values,best=search(evaluate,name,6,48)
        assert len(calls)==48 and np.array_equal(calls,visits)
        assert np.array_equal(score[best],np.maximum.accumulate(values))
        print(name,len(set(calls)),"different grammars")


if __name__=="__main__":
    check()
