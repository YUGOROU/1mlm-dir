"""A causal cursor over a small *generated* plan. No vocabulary masks.

A plan does not predetermine the number of paragraphs or the words.
Only an emitted NEXT advances the cursor. A request to advance beyond
the list is still decoded and counted. END is always predicted by the LM.
"""
from __future__ import annotations
from . import protocol as P
from . import compare_views as V
from .decode_spoken import generate

LAYOUTS=("none","stream","local","split")


def contexts(prompt,header):
    """Disjoint evidence for which items to discuss and how much to say.

    Speech turns are already framed by 3 (USR), 2 (END), 4 (BOT). A
    truncated initial USR means that the entire window belongs to that turn.
    Only the two actual emitted header symbols are given to both views.
    """
    cut=next((j for j in range(len(prompt)-1,1,-1) if prompt[j]==3),None)
    if cut is None:
        past,now=prompt[:2],prompt[2:]
    else:
        past,now=prompt[:cut],prompt[cut:]
    return past+[3,2,4]+list(header),prompt[:2]+now+list(header)


def split_response(net,prompts,limit,temperature,seed,read_again,decode,compare="serial",summaries=True):
    """The speech model emits all tokens including the outline and its mode.

    No case elicits two answers for the same token, and no token is forced.
    If 2/5/1 slots end early, the failed or truncated sequence stays as is.
    """
    if limit<=2:
        return decode(net,prompts,limit=limit,temperature=temperature,seed=seed)
    out=decode(net,prompts,limit=2,temperature=temperature,seed=seed)
    active=[i for i,s in enumerate(out) if len(s)==2 and s[-1]!=2]
    full={i:(read_again(i,out[i]) if read_again else prompts[i]) for i in active}
    answering=set()
    if compare!="serial":
        ids=[i for i in active if tuple(out[i])==V.HEADER and full[i][1]==P.SEP-1]
        if ids:
            V.finish(net,compare,out,full,ids,limit,temperature,seed,decode)
            answering=set(ids)
    plans=[i for i in active if summaries and out[i]==[P.SEP,33] and full[i][1]==P.SEP-1]
    views={i:contexts(full[i],out[i]) for i in plans}
    if plans:
        parts=decode(net,[views[i][0] for i in plans],limit=min(5,limit-2),
                     temperature=temperature,seed=seed+1)
        for i,v in zip(plans,parts):
            out[i]+=v
        ready=[i for i in plans if len(out[i])==7 and out[i][-1]!=2 and limit>7]
        if ready:
            size=decode(net,[views[i][1] for i in ready],limit=1,
                        temperature=temperature,seed=seed+2)
            for i,v in zip(ready,size):
                out[i]+=v
    # Ordinary turns keep their full causal prefix, including all emitted
    # tokens. Short summaries keep their first, independently generated word.
    for n in (2,8):
        group=[i for i in active if i not in answering and len(out[i])==n and n<limit and out[i][-1]!=2
               and not (n==8 and out[i][-1]==P.EXPAND)]
        if group:
            parts=decode(net,[full[i]+out[i] for i in group],limit=limit-n,
                         temperature=temperature,seed=seed+n+3)
            for i,v in zip(group,parts):
                out[i]+=v
    return continuation(net,out,limit,temperature,seed) if summaries else out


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


def respond(net,prompts,limit,temperature,seed,read_again,layout,decode=generate,compare="serial"):
    if layout not in LAYOUTS:
        raise ValueError("unknown paragraph layout")
    if compare!="serial" and layout not in ("none","split"):
        raise ValueError("choose 'none' or 'split' to separate comparison fields")
    if layout=="split" or compare!="serial":
        return split_response(net,prompts,limit,temperature,seed,read_again,decode,
                              compare=compare,summaries=layout=="split")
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
