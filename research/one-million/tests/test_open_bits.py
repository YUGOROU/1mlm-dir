import random
from pathlib import Path

import numpy as np
import pytest
import torch

from lab import spoken as S, train_bits as T, open_bits as B
from lab.net import counts
from lab.decode_spoken import Cache


def codec():
    # Many ordinary characters are deliberately outside the dictionary.
    return S.Codec("".join(chr(0x3400+i) for i in range(S.VOC-S.BASE)))


def sample():
    c=codec()
    d=[(0,"休日は映画？"),(1,"映画より料理。"),(1,"散歩は？"),(0,"散歩と小説。"),(1,"📙")]
    packed,info=T.pack(c,[d,d[::-1]],n=75,past=24)
    return c,d,packed,info


def test_labels_use_only_visible_history():
    c,d,packed,info=sample()
    x=c.encode_dialog(d[:2])+[S.BOT]
    ctx=T.cues(c,x)
    assert ctx==({"休日","映画","料理"},{"休日","映画"})
    assert T.label(ctx,"映画と音楽？")==7
    assert T.label(ctx,"料理。")==0
    assert T.label(ctx,"映画")==2
    assert T.label(ctx,"うん。")==0
    assert T.label(ctx,"本屋")==4
    assert info["counts"]["turns"]==10
    assert info["counts"]["labels"]==2*sum(len(c.encode(z))+1 for j,z in d)
    assert info["digest"]==sample()[-1]["digest"]
    for mode in B.MODES:
        x,y,rows,starts,group,code=T.collate(packed,mode,"cpu",random.Random(7))
        assert (x[starts]>=S.USER).all() and (x[starts]<=S.BOT).all()
        assert (y[rows]==S.END).sum()==len(code)==10
        assert int(group.max())+1==len(code) and int(group.min())==0
        assert not torch.any(y[rows]<S.END)
        assert starts[0][group].equal(rows[0])
        assert torch.all(starts[1][group]<=rows[1])
    a=next(iter(T.pack(c,[[d[0],(0,"a"*500),d[-1]]],n=40,past=24)[0]))
    assert len(a.turns)==1


def model(mode="human"):
    torch.manual_seed(111)
    return B.TurnModel(S.SpokenLM("shift"),mode).eval()


@pytest.mark.parametrize("mode",B.MODES)
def test_packed_training_and_exact_score(tmp_path:Path,mode):
    c,d,packed,_=sample()
    m=model(mode)
    batch=T.collate(packed,mode,"cpu",random.Random(7))
    x,y,rows,starts,group,code=batch
    loss,action=m.objective(batch)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(w.grad).all() for w in m.parameters() if w.grad is not None)
    assert counts(m)["total"]<1_000_000
    pairs=[]
    for i,z in enumerate(code):
        at=group.eq(i)
        a,b=[int(t[i]) for t in starts]
        pairs.append((x[a,:b+1].tolist(),y[rows][at].tolist()))
    a,l=m.score(pairs)
    assert torch.allclose(a.exp().sum(-1),torch.ones(len(a)),atol=1.e-6)
    if mode in ("latent","constant"):
        expected=-(a+l).logsumexp(-1).sum()
    else:
        expected=-(a+l).gather(1,code[:,None]).sum()
    torch.testing.assert_close(expected/len(group),loss.detach(),rtol=1.e-5,atol=1.e-5)
    if mode=="constant":
        torch.testing.assert_close(l,l[:,0,None].expand_as(l))
    p=tmp_path/"turn.pt"
    m.save(p,c)
    other,other_c=B.TurnModel.load(p)
    assert other_c.chars==c.chars and counts(m)==counts(other)
    for s,t in zip((a,l),other.score(pairs)):
        torch.testing.assert_close(s,t)


@torch.inference_mode()
def test_full_marginal_matches_stepwise_posterior_and_cache():
    m=model()
    c,d,_,_=sample()
    prompt=c.encode_dialog(d[:1])+[S.BOT]
    y=c.encode(d[1][1])+[S.END]
    a,l=m.score([(prompt,y)])
    left=torch.tensor([[S.PAD]*7+prompt])
    cached=Cache(m.speech)
    weights=a
    score=0.
    parts=torch.zeros_like(l)
    for token in y:
        cached.advance(left)
        probs=B.distribution(m,cached,None)
        torch.testing.assert_close(probs.sum(-1),torch.ones_like(a),rtol=1.e-5,atol=1.e-6)
        picked=B.distribution(m,cached,torch.tensor([6]))
        torch.testing.assert_close(picked,probs[:,6:7],rtol=2.e-5,atol=1.e-6)
        part=probs[:,:,token].log()
        parts+=part
        score+=(weights+part).logsumexp(-1)
        weights=(weights+part).log_softmax(-1)
        left=torch.tensor([[token]])
    torch.testing.assert_close(parts,l,rtol=1.e-5,atol=1.e-4)
    torch.testing.assert_close((a+l).logsumexp(-1),score,rtol=1.e-5,atol=1.e-4)


def test_causal_greedy_uses_no_future_reply_or_golden_plan():
    m=model()
    c,d,_,_=sample()
    contexts=[c.encode_dialog(d[:j])+[S.BOT] for j in (1,3)]
    for rule in ("bayes","map","balanced","force"):
        force=[0,1] if rule=="force" else None
        y,z,a=B.generate(m,contexts,rule,force,limit=5)
        p,q,b=B.generate(m,contexts,rule,force,limit=5,batch=1)
        assert (y,z)==(p,q)
        torch.testing.assert_close(a,b,rtol=1.e-5,atol=1.e-5)
        if rule=="force":
            assert z==force
    with pytest.raises(ValueError):
        B.generate(m,contexts,forced=[0,1])
