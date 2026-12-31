import random
import pytest
import torch
from lab import comparison_code as C,comparison_proxy as P


def test_every_language_is_invertible():
    assert len(set(C.SCHEMES))==288
    for spec in C.SCHEMES:
        c=C.Scheme(spec)
        assert c==C.Scheme.parse(c.name)
        for answer in (False,True):
            emitted=set()
            for r in (291,354):
                for g in range(C.ATTRIBUTES):
                    for b in range(C.ATTRIBUTES):
                        t=c.encode(r,g,b,answer)
                        assert c.decode(t,answer)==(r,g,b)
                        emitted.add(tuple(t))
            assert len(emitted)==72
        with pytest.raises(ValueError):
            c.decode([400]*3)
        with pytest.raises(ValueError):
            c.encode(291,0,7)
    with pytest.raises(ValueError):
        C.Scheme.parse("GRB.GRB.999")


def test_designs_preserve_question_and_answer():
    for n in (2,3):
        for held in (False,True):
            rows=P.draws(random.Random(17),4,n,held)
            for k in range(0,8,2):
                assert torch.equal(rows[k,:-1],rows[k+1,:-1])
                assert rows[k,-1,1]!=rows[k+1,-1,1]
                assert all(C.withheld(g,b)==held for r,g,b in rows[k].tolist())
            for spec in C.SCHEMES:
                lang=C.Scheme(spec)
                x,y=P.compile_cases(rows,lang)
                # Before the prediction, exactly the priority changes.
                assert ((x[::2,:-2]!=x[1::2,:-2]).sum(1)==1).all()
                assert torch.equal(x[:,-2:],y[:,:2])
                for row,gold,label in zip(x.tolist(),y.tolist(),rows.tolist()):
                    assert row[-8]==label[-1][1]+10
                    for j in range(n):
                        start=1+j*11+6
                        assert lang.decode(row[start:start+3],False,P.ORIGIN)==tuple(label[j])
                    assert lang.decode(gold,True,P.ORIGIN)==tuple(label[-1])


@torch.inference_mode()
def test_prefix_greedy_equivalence_and_no_oracle():
    rows=P.draws(random.Random(14),12,2,False)
    model=P.Proxy().eval()
    lang=C.Scheme.parse(C.HAND)
    full,y=P.compile_cases(rows,lang)
    x=full[:,:-2]
    for _ in range(3):
        x=torch.cat((x,model(x,last=True)[:,0].argmax(1,keepdim=True)),1)
    greedy=x[:,-3:].eq(y).all(-1)
    assert torch.equal(greedy,model(full)[:,-3:].argmax(-1).eq(y).all(-1))
    for k in (1,2,3):
        torch.testing.assert_close(model(full)[:,-k],model(full[:,:full.size(1)-k+1],last=True)[:,0],
                                   rtol=1e-4,atol=2e-6)
    p=P.evaluate(model,rows,lang,"cpu")
    assert p["both"]==float(greedy.reshape(-1,2).all(-1).double().mean())
    train=P.dataset(42,3,8)
    x,y=P.compile_cases(train,lang)
    assert x.shape[:2]==(3,8)
    assert y.shape==(3,8,3)
    assert not any(C.withheld(g,b) for r,g,b in train.flatten(0,-2).tolist())


def test_controller_only_gets_chosen_scores_and_budget():
    import numpy as np
    from lab import comparison_rl as R
    results={}
    for name in R.TRIALS:
        seen=[]
        def measure(k):
            seen.append(k)
            return float(k%7)-.5*(k%3)
        path,scores,best=R.run(measure,name,7)
        assert len(seen)==48 and np.array_equal(seen,path)
        assert np.array_equal(scores,path%7-.5*(path%3))
        for j,item in enumerate(best):
            assert item==path[np.argmax(scores[:j+1])]
        if name=="unique":
            assert len(set(path))==48
        if name=="greedy":
            for j in range(1,48):
                previous=C.SCHEMES[best[j-1]]
                assert sum(a!=b for a,b in zip(previous,C.SCHEMES[path[j]]))==1
        results[name]=path
    assert np.array_equal(results["uniform"][:6],results["reinforce"][:6])
    assert np.array_equal(results["uniform"][:6],results["joint"][:6])


def test_expected_policy_gradient_matches_autograd():
    import itertools
    import numpy as np
    from lab import comparison_rl as R
    logits=torch.tensor([.3,-.22,.4],dtype=torch.double,requires_grad=True)
    val=torch.tensor([1.2,.19,-.71],dtype=torch.double)
    p=logits.softmax(0)
    obj=p@val-R.ENTROPY*(p*p.log()).sum()
    obj.backward()
    avg=np.zeros(3)
    for a,b in itertools.product(range(3),repeat=2):
        avg+=float((p[a]*p[b]).detach())*R.gradient(logits.detach().numpy(),[a,b],val[[a,b]].numpy())
    np.testing.assert_allclose(avg,logits.grad.numpy(),rtol=1e-11,atol=1e-13)
