import random
import torch

from lab import days as D, scenes as S, protocol as P
from lab.train_revision import alternatives, distractors, LOCAL, balanced_loss
from lab.train_joint import stack


def test_read_mask_is_structural_and_non_destructive():
    x,y,z=[P.frame(d,0,0,k,P.SUGGEST) for d,k in [(0,0),(1,12),(0,1)]]
    a=P.note(1,P.MENTION,[612])
    bad=x[:-1]+[0]
    mix=[[],x,[6],[9],[],a,[],y,[],bad,[],z]
    original=[row[:] for row in mix]
    assert P.history_view(mix,"all")==mix
    assert P.history_view(mix,"last3")==mix
    assert P.history_view(mix,"latest")==mix[2:]
    assert mix==original
    assert P.describe(a)["payload"]==[612]
    # Fixed mask has no test on the current request or proposal ID.
    x2=P.frame(0,0,1,35,P.DETAIL)
    assert P.history_view(mix+[[],x2],"latest")==mix[2:-2]+[[],x2]
    assert P.history_view(mix+[[],x2],"last3")==mix[2:]+[[],x2]


def test_revision_augmentation_excludes_held():
    r=random.Random(49)
    other=random.Random(400)
    for key in LOCAL:
        for _ in range(240):
            d=D.simple(r,key)
            ds=distractors(other,d)
            target=P.parse(d[-1].code)
            assert all(P.parse(t.code)["domain"]!=target["domain"] for t in ds)
            assert all(t.code[-2]!=P.SUMMARY for t in ds+d)
            if len(ds)==2:
                for t in d:
                    k=P.parse(t.code)["item"]
                    if k is not None:
                        assert not D.held([S.IDEAS[P.parse(t.code)["item"]] for t in ds]+[S.IDEAS[k]])
            if key=="reject":
                assert d[-1].code[4] in alternatives(d)
                assert d[-2].code[4] not in alternatives(d)


def test_aux_gradient_rewards_both_acceptable_ids_only_on_item():
    x,y,score=stack([([1,7],[3,6,2,5,7,8,2]),([1,2,5],[4,1,3,4,9,2])],"cpu")
    logits=torch.zeros(*x.shape,10,requires_grad=True)
    loss,ce=balanced_loss(lambda x:logits.softmax(-1),x,y,score,[[7,9],[8,9]],8.)
    assert torch.allclose(loss,ce.mean())
    loss.backward()
    assert (logits.grad[0,5,[7,9]]<0).all()
    assert (logits.grad[0,5,[0,1,2,3,4,5,6,8]]>0).all()
    assert (logits.grad[1,6,[8,9]]<0).all()
    assert (logits.grad[0,0]==0).all()
    assert logits.grad[0,6,8]<0 and logits.grad[0,6,9]>0
