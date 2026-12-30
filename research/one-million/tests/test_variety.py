from types import SimpleNamespace
import torch
from lab import joint as J,train_variety as V,authored as A,protocol as P
from lab.train_joint import stack


def dummy():
    return J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)])


def test_marks_and_same_labels():
    lx=dummy()
    for k in (*V.TASKS,"route"):
        a,b,c=[V.batch(SimpleNamespace(lx=lx),V.streams(501),k,48,m,"小猫の名",set()) for m in V.TREATMENTS]
        assert b==c and a!=b
        assert [y for x,y in a[0]]==[y for x,y in b[0]]
        assert len(a[1])==len(b[1])
        for s,v in b[1]:
            if v:
                assert s[v[0]:v[1]]
        x,y,mask=stack(b[0],"cpu")
        z=(mask.cumsum(1)>=2)&(mask.cumsum(1)<=3)&mask
        loss=z[mask].float()
        if k!="route":
            assert V.weight_loss(loss,mask,k,6)>loss.mean()
        else:
            assert V.weight_loss(loss,mask,k,6)==loss.mean()


def test_no_current_name_in_prior():
    lx=dummy()
    m=SimpleNamespace(memo=True,speech=SimpleNamespace(boundary=True),lexicon=lx)
    docs=A.read_names(lx)
    assert len(A.choices())==36
    for x in docs:
        for j in range(6):
            s=A.teacher_session(m,x,j)
            assert len(s.transcript)==j*2
            assert len(s.words)==min(j,2)
            if j<2:
                assert x.last not in s.words.values()
            for z in s.transcript[1::2]:
                assert P.read_note(z)[0]==x.domain
