import random
import torch

from lab import sessions as D
from lab import scenes as S
from lab import language as L
from lab import pairs
from lab import episodes as E
from lab import eval_joint as J
from lab.memory import make,Config


def test_scripts_no_free_answers():
    for label in ["train","cross","novel","quote","gap20","unseen","canonical"]:
        rows=D.scripts(7788,20,label)
        for script,book in rows:
            assert len(script)==(33 if label=="gap20" else 12)
            seen=set()
            history=[]
            for turn in script:
                assert turn.y==E.answer(history,turn.u)
                history+=turn.u+turn.y
                for a,s,r,v in turn.u:
                    if v>=L.OPEN:
                        if v not in seen:
                            assert v==L.OPEN+len(seen)
                            seen.add(v)
                        assert book[v] in turn.text
                if label=="cross":
                    assert all(E.held(s,r) or s==L.IT for a,s,r,v in turn.u)
            normal={t.name:t for t in script}
            assert [u[0] for u in normal["offer"].y]==[L.REMIND,L.MAYACK]
            assert normal["wrong"].y[0][0]==L.FIX
            assert normal["implicit"].y[0][0]==L.VALUE
            assert normal["blank"].y[0][0]==L.BLANKED
            assert normal["first"].y[0][-1]!=normal["implicit"].y[0][-1]
            assert len(normal["joint"].y)==2


def test_score_oracles():
    rng=random.Random(18)
    for _ in range(300):
        z=pairs.acts(rng,3)
        book=pairs.book_for(z)
        s=pairs.natural_voice(rng,z,book)
        assert J.any_voice(s,z,book)
        assert not J.any_voice(s+"。",z,book)
        assert J.ordered(s,J.atoms(z,book))
    for idea in S.IDEAS:
        text=S.suggest(rng,idea)
        assert J.idea(text)==idea.idx
        detail=S.explain(rng,idea)
        assert all(J.explain_ok(detail,idea.idx).values())
        assert not J.explain_ok("",idea.idx)["steps"]
    for k in ["train","pair","unseen"]:
        for d in J.make_context(48,12,k):
            assert set(d["ok"]).isdisjoint(d["changed"])
            assert len(d["ok"])==3 and len(d["changed"])==3
            assert not any(w in d["both"] for w in S.NAMES)


def test_bad_model_not_scored_as_success():
    torch.manual_seed(12)
    model=make(Config(size="micro"))
    q=D.openers(model,3,99)
    assert 0<=q["form"]<=1
    result,arr=D.structured(model,D.scripts(312,2,"train"))
    assert result["all"]==0 and arr.shape==(12,2)
    assert result["rate"]<.2


def test_session_titles():
    for ds,book in D.scripts(861044,64,"titles"):
        for t in ds:
            for a,s,r,v in t.u:
                if s!=L.IT:
                    assert book[s] in t.text
                if v!=L.NONE:
                    assert book[v] in t.text
            assert J.any_voice(L.text(t.y,book),t.y,book)


def test_mixed_step_reporting():
    x=D.summarize([[1,0],[0,1]],[["good","bad"],["bad","good"]])
    assert x["steps"]=={"good":1.,"bad":0.}
    assert x["session"]==0.
