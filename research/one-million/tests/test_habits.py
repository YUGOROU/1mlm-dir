import csv
import hashlib
import random
from types import SimpleNamespace
from pathlib import Path
import pytest
from lab import habits as H,train_habits as T,protocol as P, joint as J,language as L


def lex():
    return J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)])


def test_hobby_fields_and_optional_syntax():
    for issue in [None,0,1,2,3,4]:
        for act in range(9):
            for item in [None,*range(15)]:
                for slot in [291,354]:
                    code=P.habit(issue,act,item,slot)
                    assert P.describe(code)==dict(action="habit",issue=issue,intent=act,method=item,register=slot)
                    assert P.split(code+[101],True,True)==(code,[101])
                    assert P.history_view([[],code,[],code],"latest")==[[],code,[],code]
                    with pytest.raises(ValueError):
                        P.split(code+[101],True)
    for vals in [(5,2,0,291),(-3,2,0,291),(None,9,0,291),(1,2,15,291),(1,2,0,355)]:
        with pytest.raises(ValueError):
            P.habit(*vals)


def test_learners_see_same_answers():
    lx=lex()
    data=SimpleNamespace(lx=lx)
    r,q=T.streams(23),T.streams(23)
    one,two=hashlib.sha256(),hashlib.sha256()
    for k in (*H.KINDS,"hroute"):
        left,a,p=T.batch(data,r,k,12,True,"abc",one,set())
        right,b,w=T.batch(data,q,k,12,False,"abc",two,set())
        assert p==w and one.hexdigest()==two.hexdigest()
        for ((c,y),f),((s,z),g) in zip(zip(left,a),zip(right,b)):
            assert y[f:]==z[g:]
            assert f==(0 if k=="hroute" else 7) and not g
            if k=="first":
                assert c==s
            if k!="hroute":
                tag=P.read_habit(y[:7])
                assert tag["register"] in c
                assert y[:7] not in [c[-7:]]


def test_data_support():
    rng=random.Random(5123)
    assert all(sum(H.held(topic,i) for i in range(5))==1 for topic in H.TOPICS)
    with Path("notes/habits.tsv").open() as f:
        manual=list(csv.DictReader(f,delimiter="\t"))
    assert len(manual)==20
    assert set(t["topic"] for t in manual).isdisjoint(H.TOPICS)
    assert all(t["intro"].count(t["topic"])==1 for t in manual)
    for _ in range(1000):
        subject,d=H.conversation(rng,rng.choice(H.KINDS))
        for j,z in enumerate(d):
            assert z.text in H.answers(subject,z.intent,z.issue,z.method)
            if z.issue is not None:
                assert not H.held(subject,z.issue)
            if z.intent in (H.ASK,H.OTHER,H.RECAP):
                assert z.method//3==z.issue
                assert H.METHODS[z.method][0] in z.text
            if z.intent==H.OTHER:
                assert z.method!=d[j-1].method
            if z.intent==H.RECAP:
                assert z.method==d[j-1].method
            if z.intent==H.HEAR:
                assert not any(a in z.text for a,r in H.METHODS)


def test_holdout_pairs_and_policy_reversal():
    from lab import eval_habits as E
    for mode in E.MODES[1:]:
        ds=E.cases(mode,15,845011)
        for a,b in zip(ds[::2],ds[1::2]):
            assert a.subject==b.subject and len(a.acts)==len(b.acts)
            assert sum(x!=y for x,y in zip(a.lines,b.lines))==1
            if mode=="held":
                assert H.held(a.subject,a.issues[1]) and not H.held(b.subject,b.issues[1])
            if mode=="intent":
                assert a.acts[-1]==H.HEAR and b.acts[-1]==H.ASK
                assert a.issues==b.issues
            else:
                assert a.issues[-1]!=b.issues[-1] and a.lines[-3:]==b.lines[-3:]
    for issue in range(5):
        m,n=3*issue,3*issue+1
        for s in H.answers("海",H.OTHER,issue,m):
            assert E.identify(s)==m
            assert not E.check(s,H.OTHER,issue,"海",m)[0]
            assert E.check(s,H.OTHER,issue,"海",n)[0]
            assert not E.check(s,H.HEAR,issue,"海",n)[0]
        s=H.answers("海",H.RECAP,issue,m)[1]
        assert E.check(s,H.RECAP,issue,"海",m)[0]
        assert not E.check(s,H.RECAP,issue,"海",n)[0]
        assert not E.check(s,H.RECAP,issue,"山",m)[0]


def test_visible_scores_do_not_trust_hidden_state(monkeypatch):
    from lab import eval_habits as E
    rows=E.cases("shift",3,1090)
    def fake(m,sessions,inputs,limit=None):
        n=len(inputs)
        j=len(sessions[0].history)
        outs=[]
        for d,s in zip(rows,sessions):
            typ=d.acts[j]
            issue=d.issues[j]
            p=None
            if typ in (H.ASK,H.OTHER,H.RECAP):
                p=3*issue+int(typ!=H.ASK)
            s.history.append(j)
            text=H.answers(d.subject,typ,issue,p)[0]
            outs.append(J.Output(text=text,mode="chat",agenda=P.habit(0,0,None,291)))
        return outs
    monkeypatch.setattr(E,"reply_batch",fake)
    a,_=E.trial(SimpleNamespace(context=320),rows,"shift",set())
    assert a["both"]["all"]==3 and a["counts"]["all_plan"]==0

