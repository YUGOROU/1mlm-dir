from types import SimpleNamespace

from lab import train_combined as T,protocol as P,joint as J


def miniature():
    lx=J.Lexicon([chr(0x3400+i) for i in range(J.V-J.BASE)])
    return SimpleNamespace(lx=lx)


def test_emitted_plan_controls_both_reads():
    hist=[[],P.frame(0,1,0,5,P.SUGGEST),[],P.frame(2,1,0,31,P.SUGGEST),
          [],P.frame(0,1,0,6,P.SUGGEST)]
    chosen=P.frame(0,1,0,7,P.SUGGEST)+[772,J.END]
    u=[511,900]
    (x,y),(z,t)=T.record_views(hist,u,chosen)
    assert y+t==chosen
    assert x==J.talk_prompt(hist[2:]+[u],320)
    assert z==J.talk_prompt(hist[:2]+hist[-2:]+[u],320)+y
    assert (x,y,z)==(*T.record_views(hist,u,y+[170,230,117,J.END])[0],
                     T.record_views(hist,u,y+[170,230,117,J.END])[1][0])
    assert u==[511,900]


def test_routes_and_alternative_loss_positions():
    a=T.Source(miniature(),71)
    b=T.Source(miniature(),71)
    for key in (*T.FAMILIES,"route","parse"):
        left,spans=a.batch(key,9)
        assert (left,spans)==b.batch(key,9)
        assert a.history.hexdigest()==b.history.hexdigest()
        assert all(x[0]==J.BEG and y for x,y in left)
        assert all(v is None or 0<=v[0]<v[1]<=len(s) for s,v in spans)
        if key=="route":
            assert all(x[1]==J.PARSE and y==[J.FREE,J.END] for x,y in left)
        if key=="day.reject":
            assert len(left)==18
            for (x,y),(c,gold) in zip(left[::2],left[1::2]):
                assert c[-2:]==y and len(y)==2
                assert P.parse(y+gold[:5])["item"]==gold[2]-P.ITEM
        if key=="habit.other":
            assert all(P.read_habit(y[:7])["method"]==y[4]-100 for c,y in left)
        if key=="long.two":
            assert sum(y[-1]==P.NEXT for _,y in left)==9
            assert sum(y[-1]==P.EXPAND for _,y in left)==9


def test_mixed_views_do_not_learn_three_detailed_items():
    a=T.Source(miniature(),129)
    for key in ("day.summary","long.one","long.two"):
        for _ in range(30):
            examples,_=a.make(key)
            assert len(examples[0][1])==2
            plan=examples[0][1]+examples[1][1]
            n=len(P.outline_items(plan))
            if key=="day.summary":
                assert n==3 and examples[2][1]!=[P.EXPAND]
            else:
                assert n in (1,2) and examples[2][1]==[P.EXPAND]
            assert all(not (k==P.EXPAND and n==3) for c,row in examples for k in row)
