"""A seven-symbol private language. No proposal names or oracle in this file."""
from __future__ import annotations

from . import language as L
from .comparison_code import Scheme

# Local codes reuse the vocabulary in a delimited part of a reply.
SEP=L.VOCAB+3
ASK0,ASK1,SUGGEST,DETAIL,SUMMARY=range(21,26)
D=26
A=29
B=31
ITEM=L.OPEN+16
N_ITEMS=36


def frame(domain,a,b,item,act):
    code=[SEP,domain+D,L.NONE if a is None else a+A,L.NONE if b is None else b+B,
          L.NONE if item is None else ITEM+item,act,SEP]
    parse(code)
    return code


def plan(items):
    code=[SEP,33,*[ITEM+i for i in items],SUMMARY,SEP]
    parse(code)
    return code


def parse(ids):
    if len(ids)!=7 or ids[0]!=SEP or ids[-1]!=SEP:
        raise ValueError("missing agenda delimiter")
    _,d,a,b,i,act,_=ids
    if act==SUMMARY:
        if d!=33 or not all(ITEM<=k<ITEM+N_ITEMS for k in (a,b,i)):
            raise ValueError("invalid list")
        return dict(action="summary",items=[k-ITEM for k in (a,b,i)])
    names={ASK0:"question0",ASK1:"question1",SUGGEST:"suggest",DETAIL:"details"}
    if (act not in names or not D<=d<D+3 or a not in (L.NONE,A,A+1)
            or b not in (L.NONE,B,B+1) or (i!=L.NONE and not ITEM<=i<ITEM+N_ITEMS)):
        raise ValueError("invalid agenda")
    return dict(action=names[act],domain=d-D,a=a-A if a!=L.NONE else None,
                b=b-B if b!=L.NONE else None,item=i-ITEM if i!=L.NONE else None)


def split(ids,memo=False,habits=False,stories=False,comparison=""):
    # Only a syntax check. Both the plan and the surface can be wrong.
    if memo and ids and ids[0]==NOTE:
        end=ids.index(SEP)+1
        read_note(ids[:end])
        return ids[:end],ids[end:]
    if not ids or ids[0]!=SEP:
        return [],ids
    if habits and ids[:2]==[SEP,HABIT]:
        read_habit(ids[:7])
        return ids[:7],ids[7:]
    if stories and ids[:2]==[SEP,STORY]:
        read_story(ids[:7])
        return ids[:7],ids[7:]
    if comparison and ids[:2]==[SEP,COMPARE]:
        read_comparison(ids[:7],comparison)
        return ids[:7],ids[7:]
    parse(ids[:7])
    return ids[:7],ids[7:]


# A distinct channel for model-generated, variable-length text payloads.
# No text boundary detection or word list is consulted at runtime.
NOTE=L.VOCAB+4
NOTE_DOMAIN=8
NOTE_ACTION=12
MENTION,REPLACE,POSITIVE,NEGATIVE,TIPS,HEAR,APPRECIATE,ORIGINAL,LATEST=range(9)


def read_note(ids):
    if not (4<=len(ids)<=76 and ids[0]==NOTE and ids[-1]==SEP):
        raise ValueError("missing note delimiters or invalid length")
    d,a,payload=ids[1]-NOTE_DOMAIN,ids[2]-NOTE_ACTION,ids[3:-1]
    if not (0<=d<4 and 0<=a<=LATEST):
        raise ValueError("invalid note labels")
    if (a in (MENTION,REPLACE,ORIGINAL,LATEST))!=bool(payload):
        raise ValueError("invalid note arity")
    if any(i<L.BASE_S or L.VOCAB<=i<=NOTE for i in payload):
        raise ValueError("nontext note payload")
    return d,a,payload


def note(d,a,payload=()):
    ids=[NOTE,NOTE_DOMAIN+d,NOTE_ACTION+a,*payload,SEP]
    read_note(ids)
    return ids

def describe(ids,comparison=""):
    """For diagnostics only. Expose unexpected but valid channel choices."""
    if not ids:
        return {}
    if ids[0]==NOTE:
        d,a,body=read_note(ids)
        return dict(action="note",domain=d,subaction=a,payload=body)
    if ids[:2]==[SEP,HABIT]:
        return read_habit(ids)
    if ids[:2]==[SEP,STORY]:
        return read_story(ids)
    if ids[:2]==[SEP,COMPARE]:
        if comparison:
            return read_comparison(ids,comparison)
        return dict(action="comparison",symbols=list(ids[2:6]))
    if len(ids)==7 and ids[1]==33 and L.NONE in ids[2:5]:
        return dict(action="outline",items=outline_items(ids))
    return parse(ids)


# Generated controls, in the reserved part of the Japanese response alphabet.
EXPAND,NEXT=34,35
HABIT=36
COMPARE=37
STORY=38


def read_story(ids):
    if len(ids)!=7 or list(ids[:2])!=[SEP,STORY] or ids[-1]!=SEP:
        raise ValueError("invalid story record")
    def state(i):
        if i==L.NONE:
            return None
        if not 40<=i<46:
            raise ValueError("invalid story state")
        return i-40
    _,_,slot,first,now,act,_=ids
    if not (L.OPEN<=slot<L.VOCAB and 52<=act<59):
        raise ValueError("invalid register or story act")
    return dict(action="story",register=slot,first=state(first),now=state(now),intent=act-52)


def story(slot,first,now,act):
    a,b=[L.NONE if i is None else i+40 for i in (first,now)]
    code=[SEP,STORY,slot,a,b,52+act,SEP]
    info=read_story(code)
    if (info["first"],info["now"])!=(first,now):
        raise ValueError("ambiguous story field")
    return code


def read_comparison(ids,language):
    if len(ids)!=7 or list(ids[:2])!=[SEP,COMPARE] or ids[-1]!=SEP:
        raise ValueError("invalid comparison record")
    act=ids[2]-60
    if not 0<=act<4:
        raise ValueError("invalid comparison act")
    slot,good,bad=Scheme.parse(language).decode(ids[3:6],act!=0)
    if not L.OPEN<=slot<L.VOCAB:
        raise ValueError("invalid comparison register")
    return dict(action="comparison",register=slot,good=good,bad=bad,intent=act)


def comparison(language,slot,good,bad,act):
    words=Scheme.parse(language).encode(slot,good,bad,act!=0)
    ids=[SEP,COMPARE,60+act,*words,SEP]
    read_comparison(ids,language)
    return ids


def read_habit(ids):
    """Validate syntax only. Every combination of fields is permitted."""
    if len(ids)!=7 or list(ids[:2])!=[SEP,HABIT] or ids[-1]!=SEP:
        raise ValueError("invalid activity record")
    def unpack(i,start,count,allow_empty):
        if allow_empty and i==L.NONE:
            return None
        if start<=i<start+count:
            return i-start
        raise ValueError("invalid activity field")
    issue,act,item,slot=ids[2:6]
    unpack(slot,L.OPEN,64,False)
    return dict(action="habit",issue=unpack(issue,8,5,True),intent=unpack(act,13,9,False),
                method=unpack(item,100,15,True),register=slot)


def habit(issue,intent,method,register):
    ids=[SEP,HABIT,L.NONE if issue is None else issue+8,intent+13,
         L.NONE if method is None else 100+method,register,SEP]
    decoded=read_habit(ids)
    if (decoded["issue"],decoded["intent"],decoded["method"],decoded["register"])!=(issue,intent,method,register):
        raise ValueError("ambiguous activity field")
    return ids


def outline_items(ids):
    """A short outline may contain one or two unused trailing positions."""
    if len(ids)!=7 or ids[:2]!=[SEP,33] or ids[5:]!=[SUMMARY,SEP]:
        raise ValueError("invalid outline")
    tokens=list(ids[2:5])
    while tokens and tokens[-1]==L.NONE:
        tokens.pop()
    if not tokens or any(not ITEM<=i<ITEM+N_ITEMS for i in tokens):
        raise ValueError("invalid outline argument")
    return [i-ITEM for i in tokens]


def outline(items):
    if not 1<=len(items)<=3:
        raise ValueError("invalid outline length")
    z=[SEP,33,*[ITEM+i for i in items],*([L.NONE]*(3-len(items))),SUMMARY,SEP]
    assert outline_items(z)==list(items)
    return z


def page_prompt(slots,page):
    """Look ahead by one cell in a *generated* sequence. No class labels."""
    here,nxt=(list(slots[page:page+2])+[L.NONE,L.NONE])[:2]
    return [L.BEG,L.VOCAB+2,4,EXPAND,here,nxt,SEP]


VIEWS=("all","last3","latest","summary","reopen")


def history_view(turns,view="all"):
    """Causal read mask on model-written *past* proposal frames.

    A retained turn is never edited. Generic observations, invalid messages,
    questions, summaries, and variable-length notes are not coalesced.
    There is no lookup by the user's utterance, nor any knowledge of items.
    """
    if view in ("all","summary"):
        return turns
    if view=="reopen":
        view="latest"
    if view not in VIEWS or len(turns)%2:
        raise ValueError("expected a supported view and complete turn pairs")
    drop=set()
    seen=set()
    n=0
    for j in range(len(turns)-1,0,-2):
        v=turns[j]
        if turns[j-1] or len(v)!=7 or v[0]!=SEP or v[-2] not in (SUGGEST,DETAIL):
            continue
        try:
            parse(v)
        except ValueError:
            continue
        key=v[1]
        if (view=="last3" and n>=3) or (view=="latest" and key in seen):
            drop.update((j-1,j))
        n+=1
        seen.add(key)
    return [v for j,v in enumerate(turns) if j not in drop]

FOCUS=("all","address","recent","switch")


def address(prefix):
    if len(prefix)<2:
        return None
    c,k=prefix[:2]
    if c==NOTE and NOTE_DOMAIN<=k<NOTE_DOMAIN+4:
        return (c,k)
    if c==SEP and D<=k<D+3:
        return (c,k)
    return None


def first_view(turns,method):
    """A short first read for deciding a note's address. Keep all ordinary
    utterances and all other types of record. Never change the saved list.
    """
    if method!="switch":
        return turns
    if len(turns)%2:
        raise ValueError("expected complete turns")
    notes=[j for j in range(1,len(turns),2) if not turns[j-1] and
           turns[j][:1]==[NOTE] and address(turns[j])]
    remove={i for j in notes[:-1] for i in (j-1,j)}
    return [x for i,x in enumerate(turns) if i not in remove]


def read_again(turns,emitted,method):
    """Select using the model's first two emitted tokens, in causal order.

    Compare with a recency control given the same number of typed records.
    Non-addressed turns always remain. The returned sequences are subsequences
    of the stored transcript. In particular we cannot correct a plan here.
    """
    if method not in FOCUS or len(turns)%2:
        raise ValueError("expected a supported read method and complete turns")
    target=address(emitted)
    if method=="all" or target is None:
        return turns
    if method=="switch" and target[0]!=NOTE:
        return turns
    keys={}
    for j in range(1,len(turns),2):
        if not turns[j-1] and (k:=address(turns[j])) is not None:
            if method=="switch" and k[0]!=NOTE:
                continue
            keys[j]=k
    keep=[j for j,k in keys.items() if k==target]
    if method=="recent" and keep:
        keep=list(keys)[-len(keep):]
    drop={i for j in set(keys)-set(keep) for i in (j-1,j)}
    return [x for i,x in enumerate(turns) if i not in drop]


def after_header(turns,emitted,view,focus):
    """Select only by what the model has already emitted. Never inspect
    the next act, the proposed ID, or even the user's utterance here.
    """
    if view=="reopen" and emitted[:1]==[SEP] and address(emitted):
        return read_again(turns,emitted,"address")
    if view=="summary" and tuple(emitted)==(SEP,33):
        view="latest"
    return read_again(history_view(turns,view),emitted,focus)
