"""A causal cursor over a small *generated* plan. No vocabulary masks.

A plan does not predetermine the number of paragraphs or the words.
Only an emitted NEXT advances the cursor. A request to advance beyond
the list is still decoded and counted. END is always predicted by the LM.
"""
from __future__ import annotations
from . import protocol as P
from .decode_spoken import generate

LAYOUTS=("none","stream","local")


def continuation(net,sequences,limit,temperature=0.,seed=0,start=0):
    """Resume from an emitted EXPAND or NEXT. In-place on token sequences."""
    pages={i:start for i,x in enumerate(sequences)
           if len(x)>=8 and x[7]==P.EXPAND and x[-1] in (P.EXPAND,P.NEXT) and len(x)<limit}
    while pages:
        active=list(pages)
        prompts=[P.page_prompt(sequences[i][2:5],pages[i]) for i in active]
        more=generate(net,prompts,limit=max(limit-len(sequences[i]) for i in active),
                      temperature=temperature,seed=seed+977+min(pages.values()),pause=P.NEXT)
        for i,part in zip(active,more):
            seq=sequences[i]
            seq.extend(part[:limit-len(seq)])
            if seq[-1]!=P.NEXT or len(seq)>=limit:
                del pages[i]
            else:
                pages[i]+=1
    return sequences


def respond(net,prompts,limit,temperature,seed,read_again,layout,decode=generate):
    if layout not in LAYOUTS:
        raise ValueError("unknown paragraph layout")
    if layout!="local":
        return decode(net,prompts,limit=limit,temperature=temperature,seed=seed,read_again=read_again)
    outputs=decode(net,prompts,limit=limit,temperature=temperature,seed=seed,
                     read_again=read_again,pause=P.EXPAND,pause_position=8)
    return continuation(net,outputs,limit,temperature,seed)


def split(lx,book,seq):
    if len(seq)<9 or seq[7]!=P.EXPAND:
        raise ValueError("missing expansion")
    P.outline_items(seq[:7])
    parts=[[]]
    for word in seq[8:]:
        if word==P.NEXT:
            parts.append([])
        else:
            parts[-1].append(word)
    if any(not part for part in parts):
        raise ValueError("empty paragraph")
    return seq[:7],"\n".join(lx.decode(part,book) for part in parts)
