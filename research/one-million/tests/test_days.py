import itertools
import random
import pytest
from lab import days as D
from lab import protocol as P
from lab import scenes as S
from lab import language as L


def test_no_held_joint():
    assert sum(D.held(items) for items in itertools.product(S.IDEAS[:12],S.IDEAS[12:24],S.IDEAS[24:]))==576
    rng=random.Random(123)
    for _ in range(256):
        d=D.day(rng)
        past=[S.IDEAS[P.parse(t.code)["item"]] for t in d[:-1]]
        assert not D.held(past)
        assert {x.domain for x in past}=={0,1,2}
        assert P.parse(d[-1].code)["items"]==sorted(x.idx for x in past)
        assert all(i.name in d[-1].text and i.reason in d[-1].text for i in past)
        assert d[-1].text.count("。")==6


def test_protocol():
    rng=random.Random(801)
    for k in D.ACTIONS:
        for _ in range(60):
            ds=D.build(rng,k)
            for t in ds:
                assert len(t.code)==7 and max(t.code)<L.VOCAB+5
                assert P.split(t.code+[1001])==(t.code,[1001])
                assert P.parse(t.code)
                if t.code[-2]==P.SUGGEST:
                    i=P.parse(t.code)["item"]
                    assert S.IDEAS[i].name in t.text
                    assert i not in (0,-1) or "読書" in t.text
    for code in ([P.SEP],[P.SEP]*7,[P.SEP,1,2,3,4,5,P.SEP]):
        with pytest.raises(ValueError):
            P.split(code)


def test_metric_cannot_use_plan_as_answer():
    from lab.eval_days import summary_metrics,make_pair,targets
    from lab.joint import Output
    r=random.Random(1351)
    for _ in range(64):
        pair=make_pair(r)
        assert pair[0][1]==pair[1][1]
        assert pair[0][0][1:]==pair[1][0][1:]
        assert sum(x!=y for x,y in zip(pair[0][2],pair[1][2]))==1
        ids=pair[0][2]
        true_text=D.combine(r,[S.IDEAS[i] for i in ids])
        ans=Output(text=true_text,agenda=P.plan(ids))
        assert summary_metrics(ans,ids)["exact"]
        assert not summary_metrics(ans,pair[1][2])["exact"]
        ans.text=""
        score=summary_metrics(ans,ids)
        assert score["plan_correct"] and not score["exact"]
        spec,_=targets(r,"revise")
        assert len(spec)==5
        assert spec[0][2]==spec[1][2]
        assert not set(spec[2][2])&set(spec[3][2])
