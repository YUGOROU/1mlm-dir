"""Different causal inputs for the act token and for the fields below it.

This runtime handles only token positions and a self-generated type tag.
It contains no word lists, attributes, choice logic, or reference records.
"""
from __future__ import annotations

from . import protocol as P

MODES=("serial","recent","intent","factor")
USER=3
END=2
HEADER=(P.SEP,P.COMPARE)
DESCRIBE=60


def act_prompt(prompt,mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode=="serial":
        return list(prompt)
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
    for j in range(min(3,limit-3)):
        need={i:field_prompt(prompts[i],outputs[i][:3],j) for i in active
              if len(outputs[i])==j+3 and outputs[i][-1]!=END and independent(outputs[i],mode)}
        more(need,1,112+j)
    for n in (3,6):
        if limit>n:
            more({i:prompts[i]+outputs[i] for i in active if len(outputs[i])==n
                  and outputs[i][-1]!=END and (n==6 or not independent(outputs[i],mode))},
                 limit-n,120+n)
