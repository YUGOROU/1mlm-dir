"""Human-style examples written for this experiment, separate from training.

Score short Japanese responses conservatively. Save ALL generated replies
for independent inspection. Do not use natural text pairs as an oracle.
"""
from __future__ import annotations
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch
from . import language as L, protocol as P, experiences as X, scenes as S
from .days import Exchange
from .joint import Joint,Session,reply_batch
from .net import counts
from .eval_open import visible_score
from .eval_joint import idea


def read_names(lx):
    docs=[]
    for i,row in enumerate(Path("notes/new_names.tsv").read_text().splitlines()):
        d,style,one,two,*users=row.split("\t")
        d=int(d)
        acts=[P.MENTION,P.REPLACE,P.POSITIVE if style[0]=="+" else P.NEGATIVE,
              P.HEAR if style[1]=="H" else P.TIPS,P.ORIGINAL,P.LATEST]
        assert len(users)==len(acts) and users[0].count(one)==users[1].count(two)==1
        if i%2:
            users[-2:]=users[-2:][::-1]
            acts[-2:]=acts[-2:][::-1]
        turns=[]
        for a,u in zip(acts,users):
            val=one if a in (P.MENTION,P.ORIGINAL) else two if a in (P.REPLACE,P.LATEST) else ""
            turns.append(Exchange(u,P.note(d,a,lx.encode(val)),X.options(d,a,val)[0]))
        docs.append(X.Script(d,one,two,acts,turns))
    assert len(docs)==32
    return docs


def choices():
    rows=[]
    for line in Path("notes/new_choices.tsv").read_text().splitlines():
        d,a,b,q=line.split("\t")
        rows.append((q,int(d),int(a),int(b)))
    assert len(rows)==36 and set(Counter(v[1:] for v in rows).values())=={3}
    return rows


def teacher_session(m,doc,t):
    """Construct *earlier* notes only, to isolate the current question."""
    sess=Session()
    for a,z in zip(doc.acts,doc.turns[:t]):
        if m.memo:
            code=z.code
            if hasattr(m.speech,"boundary") and code[3:-1]:
                slot=L.OPEN+int(a in (P.REPLACE,P.LATEST))
                if a in (P.MENTION,P.REPLACE):
                    sess.words[slot]=doc.first if a==P.MENTION else doc.last
                assert slot in sess.words
                code=P.note(doc.domain,a,[slot])
            sess.transcript.extend(([],code))
        else:
            sess.transcript.extend((m.lexicon.encode(z.user),m.lexicon.encode(z.text)))
    return sess


def out(u,y):
    return dict(user=u,text=y.text,mode=y.mode,plan=y.agenda,interval=y.interval,error=y.error)


def names(m,docs,isolated):
    sessions=[Session() for d in docs]
    reasons=Counter()
    logs=[[] for d in docs]
    for j in range(6):
        us=[d.turns[j].user for d in docs]
        if isolated:
            sessions=[teacher_session(m,d,j) for d in docs]
        pred=reply_batch(m,sessions,us,limit=128)
        for i,(d,y) in enumerate(zip(docs,pred)):
            act=d.acts[j]
            key=("start","update","affect","request","first" if act==P.ORIGINAL else "current")[min(j,4)]
            z=visible_score(d,j,y)
            answer=y.text
            addr=P.address(y.ids)==(P.NOTE,P.NOTE_DOMAIN+d.domain)
            semantic=addr and len(y.ids)>=3 and y.ids[2]==P.NOTE_ACTION+act
            if j<2:
                value=d.first if j==0 else d.last
                b=us[i].index(value)
                bound=y.interval==(b,b+len(value))
                reasons["span"]+=int(bound)
            else:
                bound=y.interval is None
                reasons["spurious"]+=int(not bound)
            if j>=4:
                # Preserve correct matches when a shorter name is a substring
                # of the longer one; discount anything left after the match.
                good,bad=(d.first,d.last) if act==P.ORIGINAL else (d.last,d.first)
                only=(good in answer and bad not in answer.replace(good,"") and
                      not (bad in answer and good in bad))
                reasons["recall_contains"]+=int(only)
                reasons["recall_addr"]+=int(addr)
            reasons[key]+=int(z["strict"])
            reasons["strict"]+=int(z["strict"])
            reasons["valid"]+=int(z["valid"])
            reasons["free"]+=int(z["chat"])
            reasons["address"]+=int(addr)
            reasons["intent"]+=int(semantic)
            reasons["note"]+=int(z["code"])
            logs[i].append(dict(stage=key,domain=d.domain,expected=act,strict=z["strict"],
                address=addr,selected_intent=semantic,boundary_ok=bound,note=z["code"],**out(us[i],y)))
    for group in logs:
        reasons["recall_both"]+=int(all(k["strict"] for k in group[4:]))
        reasons["all"]+=int(all(k["strict"] for k in group))
    return dict(n=len(docs),turns=6,counts=dict(reasons),traces=logs)


def menu(m,items):
    counts_=Counter()
    logs=[]
    ys=reply_batch(m,[Session() for _ in items],[t[0] for t in items],limit=144)
    for (q,d,a,b),y in zip(items,ys):
        k=idea(y.text)
        z=P.describe(y.agenda)
        conditions=z.get("domain")==d and z.get("a")==a and z.get("b")==b
        ok=k is not None and S.IDEAS[k] in S.compatible(d,a,b)
        matches=ok and S.IDEAS[k].reason in y.text
        case=dict(free=y.mode=="chat",valid=bool(y.text),spurious=y.interval is not None,
                  conditions=conditions,meets=ok,with_reason=matches)
        counts_.update({key:int(v) for key,v in case.items()})
        logs.append(dict(expected=[d,a,b],chosen=k,metrics=case,**out(q,y)))
    return dict(n=len(items),counts=dict(counts_),traces=logs)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("--out",type=Path,default=Path("results/authored"))
    p.add_argument("--input-hashes",type=Path)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for path in a.paths:
        m=Joint.load(path,a.device)
        docs=read_names(m.lexicon)
        items=choices()
        info=dict(model=path.name,view=m.view,focus=m.focus,params=counts(m))
        if a.input_hashes:
            pool=set(a.input_hashes.read_text().splitlines())
            def matches(strings):
                return [s for s in strings if sha256(s.encode("utf-8")).hexdigest() in pool]
            info["matches"]=dict(names=matches(z.user for d in docs for z in d.turns),
                                 choices=matches(u for u,d,b,c in items))
        info["choices"]=menu(m,items)
        print(path.name,"choices",info["choices"]["counts"],flush=True)
        for key in ("live","isolated"):
            info[key]=names(m,docs,key=="isolated")
            print(path.name,key,info[key]["counts"],flush=True)
        (a.out/(path.stem+".json")).write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
