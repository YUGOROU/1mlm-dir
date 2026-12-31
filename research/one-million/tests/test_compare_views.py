from types import SimpleNamespace
import pytest

from lab import comparison_code as C, compare_views as V, joint as J, protocol as P
from lab import paragraphs as G, train_compare as T


def prompt(offers=3):
    h=[]
    for i in range(offers):
        h.extend(([],P.comparison(C.HAND,291+i,i,i+1,0)))
    return J.talk_prompt(h+[[900,802]],320)


def test_only_allowed_information_changes():
    for n in range(1,5):
        full=prompt(n)
        recent=V.act_prompt(full,"recent")
        current=V.act_prompt(full,"intent")
        assert V.act_prompt(full,"serial")==full
        assert current==J.talk_prompt([[900,802]],320)
        assert sum(x==J.USR for x in recent)==min(3,n+1)
        assert recent[2:]==full[-(len(recent)-2):]
        assert current==V.act_prompt(full,"factor")
        assert full==prompt(n)


def test_supervision_hides_all_other_fields_when_recording():
    for act in range(4):
        y=P.comparison(C.HAND,291,2,4,act)+[800,845,J.END]
        full=prompt()
        for view in V.MODES:
            pieces=V.pieces((full,y),view)
            assert sum((b for _,b in pieces),[])==y
            if view=="factor" and act==0:
                assert len(pieces)==6
                other=P.comparison(C.HAND,309,1,3,act)+[784,J.END]
                assert [c for c,_ in pieces[:-1]]==[c for c,_ in V.pieces((full,other),view)[:-1]]
                for k in range(3):
                    assert pieces[2+k][0]==prompt(0)+y[:3]+[P.SEP]*k
            elif view in ("bridge","point"):
                assert len(pieces)==4 and pieces[-2][0]==full+y[:3]
            elif view!="serial":
                assert len(pieces)==3 and pieces[-1][0]==full+y[:3]


@pytest.mark.parametrize("act",[0,1,2,3])
@pytest.mark.parametrize("layout",["split","none"])
def test_causal_teacher_and_generation_prompts_identical(act,layout):
    full=prompt()
    gold=P.comparison(C.HAND,291,2,4,act)+[800,845,J.END]
    for view in V.MODES[1:]:
        for limit in range(1,13):
            seen=[]
            offset=0
            def decode(net,prompts,limit,**kw):
                nonlocal offset
                assert len(prompts)==1
                current=gold[offset:offset+limit]
                assert len(current)
                offset+=len(current)
                seen.append((prompts[0].copy(),current.copy()))
                return [current]
            out=G.respond(None,[full],limit,0.,75,None,layout,decode=decode,compare=view)
            assert out==[gold[:limit]]
            if limit>=len(gold):
                assert seen==V.pieces((full,gold),view)


def test_no_followup_after_early_eos_or_non_comparison():
    full=prompt()
    for end in (2,3,4,5,6,7):
        target=P.comparison(C.HAND,304,1,3,0)[:end]+[J.END]
        offset=0
        def decode(net,ctx,limit,**kw):
            nonlocal offset
            assert offset<len(target)
            row=target[offset:offset+limit]
            offset+=len(row)
            return [row]
        for view in ("factor","bridge","point","cap"):
            offset=0
            assert G.respond(None,[full],25,0.,19,None,"split",decode,view)==[target]


def test_replay_hashes_match_across_views():
    dummy=SimpleNamespace(lx=J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)]))
    keys=[]
    for view in V.MODES:
        d=T.Source(dummy,131,C.HAND,view)
        y=[]
        for k in T.SPECIAL:
            rows,spans=d.batch(k,14)
            y+=sum((v for _,v in rows),[])
            assert len(spans)==14
        keys.append((d.examples.hexdigest(),d.targets.hexdigest(),tuple(y)))
    assert len(set(keys))==1


def test_same_question_different_attributes():
    from lab import eval_binding_swap as E
    for k in E.MODES:
        docs=E.cases(k,24,209)
        for x,y in zip(docs[::2],docs[1::2]):
            (q,a,_),=x.questions
            (r,b,_),=y.questions
            if k.startswith("swap_"):
                assert q==r and a.good==b.good and a.bad!=b.bad
                assert (a.name==b.name)==(k=="swap_bad")
                for f,g in zip(x.terms,y.terms):
                    assert not C.withheld(f.good,f.bad) and not C.withheld(g.good,g.bad)
                    assert f.name==g.name and (f.good==g.good)==(k=="swap_bad")
                    assert (f.bad==g.bad)==(k=="swap_good")
            else:
                assert x.terms==y.terms and q!=r and len(x.terms)==(4 if k.endswith("four") else 6)
                assert x.descriptions==y.descriptions and a.name!=b.name and a.good!=b.good



def test_trim_preserves_revisions_and_never_inserts_an_answer():
    declared=[P.comparison(C.HAND,P.L.OPEN+i,i,(i+1)%6,0) for i in range(5)]
    prior=P.comparison(C.HAND,P.L.OPEN,0,1,1)
    unrelated=P.story(294,2,3,3)
    def make(rows):
        return J.talk_prompt([[708],[998]]+sum(([[],r] for r in rows),[])+[[693]],320)
    for n in (0,1,2):
        full=make(declared[:n]+[prior,unrelated])
        assert V.trim(full)==V.trim(full,prior)==full
    full=make(declared[:4]+[unrelated,declared[-1],prior])
    assert V.trim(full)==make([declared[3],unrelated,declared[-1],prior])
    assert V.trim(full,prior)==make([declared[0],unrelated,declared[-1],prior])
    assert V.trim(full,P.comparison(C.HAND,340,0,1,1))==V.trim(full)
    partial=J.talk_prompt([[],declared[0],[],declared[1],[],declared[2],[733]],30)
    assert V.trim(partial)==partial
    assert full==make(declared[:4]+[unrelated,declared[-1],prior])
