import random
import torch

from lab import episodes as E
from lab import language as L
from lab import joint as J
from lab import lexedit,repair,replay
from lab.decode_spoken import Cache
from lab.memory import make,Config
from lab.net import counts


def test_clean_projections():
    active=lexedit.support()
    share=lexedit.construct(active,"role")
    assert (share[:,1]>0).sum()==8+8*4
    for i in range(43,291):
        if i in L.R_RANGE:
            assert not torch.count_nonzero(share[i])
        else:
            assert int(share[i,0]>0)==int(active[i]>0)
            assert int(share[i,1]>0)==int(not active[i])
    x=torch.tensor([[J.BEG,J.PARSE,90,98,122,J.SEP],[J.BEG,J.CHAT,J.USR,90,122,J.END]])
    torch.manual_seed(84)
    m=J.JapaneseLM().eval()
    before=m(x)
    lexedit.share(m,"typed",active)
    after=m(x)
    assert torch.equal(before[1],after[1])
    assert not torch.equal(before[0,-1],after[0,-1])
    c=Cache(m)
    c.advance(x[:,:-1])
    assert torch.allclose(c.advance(x[:,-1:]),after[:,-1],atol=1.e-6)
    table=m.lexical.table(m.core.emb.weight)
    assert torch.equal(table[43],m.core.emb.weight[43])
    assert torch.allclose(table[90],m.core.emb.weight[43:83].mean(0),atol=1.e-6)


def test_replay_targets():
    r=random.Random(32)
    s=random.Random(763)
    seen=set()
    for _ in range(64):
        batch=E.train_batch(r,24)
        for orig in batch:
            edited=replay.diversify(orig,s)
            assert len(edited.history)==len(orig.history)
            assert edited.target==orig.target and edited.user==orig.user
            for row in edited.history:
                L.validate(row)
                seen.add(row[0])
    assert {L.WAS,L.FIX,L.CHECK,L.YES,L.FIRST}<=seen


def test_save_edited(tmp_path):
    torch.manual_seed(153)
    m=make(Config(size="small"))
    obs=repair.calibration(m,15,batches=12)
    assert L.HEARD in obs and L.WAS not in obs
    repair.change(m,obs,"quiet")
    assert (m.read.history_delta[list(obs)]==0).all()
    assert m.read.history_delta[L.WAS].abs().sum()>0
    lex=J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)])
    joint=J.Joint(lexedit.share(J.JapaneseLM(),"role"),m,lex).eval()
    assert counts(joint)["total"]==999865
    ck=tmp_path/"edited.pt"
    joint.save(ck)
    clone=J.Joint.load(ck)
    assert all(torch.equal(t,clone.state_dict()[k]) for k,t in joint.state_dict().items())
    assert counts(clone)==counts(joint)
