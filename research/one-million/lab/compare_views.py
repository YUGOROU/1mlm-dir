"""Different causal inputs for the act token and for the fields below it.

This runtime handles only token positions and a self-generated type tag.
It contains no word lists, attributes, choice logic, or reference records.
"""
from __future__ import annotations

from . import protocol as P

MODES=("serial","recent","intent","factor","cap","bridge","point")
USER=3
END=2
HEADER=(P.SEP,P.COMPARE)
DESCRIBE=60


def trim(prompt,emitted=()):
    """Keep two declarations, preserving every other past speech act.

    For the surface-only 'point' intervention one slot can be occupied by
    a declaration that contains an already *generated* local ID. No new
    tokens are written or invented. Incomplete/other records are untouched.
    """
    prefix=[USER,END,4,*HEADER,DESCRIBE]
    ids=[j for j in range(2,len(prompt)-10)
         if prompt[j]==USER and list(prompt[j:j+6])==prefix and
         list(prompt[j+9:j+11])==[P.SEP,END]]
    if len(ids)<=2:
        return list(prompt)
    target={w for w in emitted[3:6] if P.L.OPEN<=w<P.L.VOCAB}
    keep=set(ids[-2:])
    if len(target)==1:
        selected=[j for j in ids if target.intersection(prompt[j+6:j+9])]
        if selected and selected[-1] not in keep:
            keep={selected[-1],ids[-1]}
    discard={j+t for j in ids if j not in keep for t in range(11)}
    return [w for j,w in enumerate(prompt) if j not in discard]


def act_prompt(prompt,mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode=="serial":
        return list(prompt)
    if mode in ("cap","bridge","point"):
        return trim(prompt)
    keep=3 if mode=="recent" else 1
    edges=[i for i,x in enumerate(prompt) if x==USER and i>=2]
    if len(edges)<keep:
        return list(prompt)
    return list(prompt[:2])+list(prompt[edges[-keep]:])


def independent(prefix,mode):
    return mode=="factor" and tuple(prefix[:3])==HEADER+(DESCRIBE,)


def field_prompt(prompt,prefix,index):
    """Select one field *position*, never its value or permissible vocabulary."""
    assert 0<=index<3 and tuple(prefix[:3])==HEADER+(DESCRIBE,)
    return act_prompt(prompt,"intent")+list(prefix[:3])+[P.SEP]*index


def pieces(example,mode):
    """The concatenated target fragments must be the exact original labels."""
    c,y=example
    assert tuple(y[:2])==HEADER and len(y)>7
    if mode=="serial":
        return [example]
    part=[(c,y[:2]),(act_prompt(c,mode)+y[:2],y[2:3])]
    n=3
    if independent(y[:3],mode):
        part+=[(field_prompt(c,y[:3],j),y[3+j:4+j]) for j in range(3)]
        n=6
    if mode in ("bridge","point"):
        part.append((c+y[:n],y[n:7]))
        n=7
        c=trim(c,y[:7] if mode=="point" else [])
    part.append((c+y[:n],y[n:]))
    assert sum((b for a,b in part),[])==y
    return part


def finish(net,mode,outputs,prompts,indices,limit,temperature,seed,decode):
    """Resume only the sequences which already emitted the two-token header."""
    assert mode!="serial"
    def more(contexts,n,offset):
        if not contexts:
            return
        ids=list(contexts)
        rows=decode(net,list(contexts.values()),limit=n,seed=seed+offset,
                    temperature=temperature)
        for i,t in zip(ids,rows,strict=True):
            outputs[i].extend(t)
    active=list(indices)
    assert all(tuple(outputs[i])==HEADER for i in active) and limit>=3
    more({i:act_prompt(prompts[i],mode)+outputs[i] for i in active},1,111)
    if mode in ("bridge","point"):
        if limit>3:
            more({i:prompts[i]+outputs[i] for i in active if outputs[i][-1]!=END},min(4,limit-3),116)
        if limit>7:
            more({i:trim(prompts[i],outputs[i] if mode=="point" else [])+outputs[i]
                  for i in active if len(outputs[i])==7 and outputs[i][-1]!=END},limit-7,117)
        return
    for j in range(min(3,limit-3)):
        need={i:field_prompt(prompts[i],outputs[i][:3],j) for i in active
              if len(outputs[i])==j+3 and outputs[i][-1]!=END and independent(outputs[i],mode)}
        more(need,1,112+j)
    for n in (3,6):
        if limit>n:
            more({i:prompts[i]+outputs[i] for i in active if len(outputs[i])==n
                  and outputs[i][-1]!=END and (n==6 or not independent(outputs[i],mode))},
                 limit-n,120+n)
