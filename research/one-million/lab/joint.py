"""Self-contained Japanese -> predicted records / free continuation -> Japanese.

This runtime does not import the synthetic training worlds, test sets or
oracle. The semantic subnetwork and the Japanese subnetwork are both charged
in full. No reassignment, search, tool or fallback for bad generations.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass,field
import re
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

from . import language as L
from . import protocol,binding,recurrence,paragraphs
from .memory import Config,make,input_tensors
from .net import Core,counts
from .spoken import SpanHead
from .decode_spoken import generate


PAD,BEG,END,USR,BOT=0,1,2,3,4
PARSE,VOICE,CHAT,SEP,FREE=range(L.VOCAB,L.VOCAB+5)
BYTE=L.VOCAB+5
BASE=BYTE+256
V=1984
QUOTE=re.compile("「[^「」\\r\\n]{1,40}」")


# Optional names for at most eight unused subject identifiers. Quotes
# distinguish the two lexical categories; no fact or value is supplied.
NAMES=re.compile(r"「[^『』「」\r\n]{1,40}」|『[^『』「」\r\n]{1,40}』")
TITLE_IDS=range(L.BASE_R-8,L.BASE_R)


class Lexicon:
    """Greedy surface lexemes, up to 64 literal quotes, then UTF-8 bytes."""
    def __init__(self,extra):
        assert len(extra)==V-BASE
        self.extra=list(extra)
        self.allow_titles=False
        self.words={i:L.LEX[i] for i in range(L.BASE_S,L.OPEN)}
        self.words.update({BASE+i:s for i,s in enumerate(extra)})
        self.ids={s:i for i,s in self.words.items()}
        assert len(self.ids)==len(self.words) and "" not in self.ids
        # Extract fixed terms first so a preceding function word never
        # consumes part of a literal. The remaining units have length <=4.
        self.fixed=self.pattern([L.LEX[i] for i in range(L.BASE_S,L.OPEN)])
        self.others={s:BASE+i for i,s in enumerate(extra)}
        self.sizes={s[0]:set() for s in extra}
        for s in extra:
            self.sizes[s[0]].add(len(s))
        self.sizes={c:tuple(sorted(a,reverse=True)) for c,a in self.sizes.items()}

    @staticmethod
    def pattern(strings):
        return re.compile("|".join(re.escape(k) for k in sorted(strings,key=lambda s:(-len(s),s))))

    def encode(self,txt,book=None):
        out=[]
        def residual(s):
            j=0
            while j<len(s):
                for size in self.sizes.get(s[j],()):
                    z=self.others.get(s[j:j+size])
                    if z is not None:
                        out.append(z)
                        j+=size
                        break
                else:
                    out.extend(BYTE+b for b in s[j].encode("utf-8"))
                    j+=1
        def raw(s):
            start=0
            for m in self.fixed.finditer(s):
                residual(s[start:m.start()])
                code=self.ids[m.group()]
                if self.allow_titles and book is not None and code in TITLE_IDS:
                    if book.setdefault(code,m.group())!=m.group():
                        # A title already occupies this identifier. Preserve
                        # the literal fixed spelling using the character codec.
                        residual(m.group())
                    else:
                        out.append(code)
                else:
                    out.append(code)
                start=m.end()
            residual(s[start:])
        if book is None:
            raw(txt)
        else:
            start=0
            for match in (NAMES if self.allow_titles else QUOTE).finditer(txt):
                raw(txt[start:match.start()])
                s=match.group()
                j=next((k for k,v in book.items() if v==s),None)
                if j is None:
                    candidates=TITLE_IDS if s.startswith("『") else range(L.OPEN,L.VOCAB)
                    j=next((k for k in candidates if k not in book),None)
                    if j is not None:
                        book[j]=s
                if j is None:
                    raw(s)
                else:
                    out.append(j)
                start=match.end()
            raw(txt[start:])
        return out

    def decode(self,seq,book=None):
        buf=bytearray()
        for i in seq:
            if BYTE<=i<BASE:
                buf.append(i-BYTE)
            elif self.allow_titles and i in TITLE_IDS and book and i in book:
                buf.extend(book[i].encode("utf-8"))
            elif i in self.words:
                buf.extend(self.words[i].encode("utf-8"))
            elif book and L.OPEN<=i<L.VOCAB and i in book:
                buf.extend(book[i].encode("utf-8"))
            else:
                raise ValueError(f"nontext or unbound symbol {i}")
        return buf.decode("utf-8")

    def canonical(self,seq,book=None):
        txt=self.decode(seq,book)
        if self.encode(txt,None if book is None else dict(book))!=list(seq):
            raise ValueError("noncanonical spelling")
        return txt


def parser_prompt(ids):
    return [BEG,PARSE]+list(ids)+[SEP]


def voice_prompt(seq):
    return [BEG,VOICE]+list(seq)+[SEP]


def talk_prompt(hist,max_length=176):
    # hist ends with the current user. Never include a gold next answer.
    z=[]
    for i,x in enumerate(hist):
        z += [USR if i%2==0 else BOT]+x+[END]
    return [BEG,CHAT]+z[-max_length:]+[BOT]


class LexicalSharing(nn.Module):
    """An input-only embedding projection. No extra output lookup.

    Columns of roles give a group to contribute to and one to read.
    ID zero means keep the original input row. No content is generated.
    """
    def __init__(self,roles):
        super().__init__()
        assert roles.shape in ((L.OPEN,2),(L.OPEN,),(len(L.S_RANGE),)) and roles.dtype==torch.long
        self.register_buffer("roles",roles)
        self.ngroups=int(roles.abs().max())+1

    def table(self,w):
        if self.roles.ndim==1:
            code=self.roles
            if len(code)==len(L.S_RANGE):
                code=F.pad(code,(L.BASE_S,L.OPEN-L.BASE_R))
            src,dst=code.clamp_min(0),(-code).clamp_min(0)
        else:
            src,dst=self.roles.unbind(1)
        pooled=w.new_zeros((self.ngroups,w.size(1))).index_add(0,src,w[:L.OPEN])
        sizes=w.new_zeros(self.ngroups).index_add(0,src,w.new_ones(src.shape))
        pooled=pooled/sizes.clamp_min(1.)[:,None]
        return torch.where((dst!=0)[:,None],pooled[dst],w[:L.OPEN])

    def forward(self,idx,visible,w):
        # A sample is activated by its *visible* header. Only in the
        # parse and voice channels; free-form continuation is untouched.
        i=visible.ne(PAD).long().argmax(1)
        j=(i+1).clamp_max(visible.size(1)-1)
        ch=visible.gather(1,j[:,None])
        apply=(ch.eq(PARSE)|ch.eq(VOICE)) & (idx<L.OPEN)
        extra=F.embedding(idx.clamp_max(L.OPEN-1),self.table(w))
        return torch.where(apply[...,None],extra,F.embedding(idx,w))


class ParseResidual(nn.Module):
    """A shared rank-two input projection for Q and V. No surface changes."""
    def __init__(self,dim=112,rank=2):
        super().__init__()
        self.down=nn.Linear(dim,rank,bias=False)
        self.up=nn.Linear(rank,dim*2,bias=False)
        nn.init.normal_(self.down.weight,std=.06)
        nn.init.zeros_(self.up.weight)

    def forward(self,x,qkv,visible):
        # Typed interface: the first two non-padding symbols form a known
        # protocol header before any content is read (also in cached use).
        i=visible.ne(PAD).long().argmax(1)
        j=(i+1).clamp_max(visible.size(1)-1)
        active=visible.gather(1,j[:,None]).eq(PARSE)
        delta=self.up(self.down(x))*active[...,None]
        dq,dv=delta.chunk(2,-1)
        q,k,v=qkv.chunk(3,-1)
        return torch.cat((q+dq,k,v+dv),-1)


def add_adapters(speech,rank=2):
    device=next(speech.parameters()).device
    for layer in speech.core.blocks:
        if hasattr(layer,"adapter"):
            raise ValueError("adapter already present")
        layer.adapter=ParseResidual(speech.core.d,rank).to(device)


def compact_history(model):
    """Pack only nonzero-eligible action rows; exact even with local IDs."""
    if not hasattr(model.records.read,"history_delta"):
        return
    read=model.records.read
    w=read.history_delta
    first=L.BASE_S-len(L.ACTS)
    if w.size(0)==len(L.ACTS):
        return
    assert w.size(0)==L.VOCAB
    if torch.count_nonzero(w[:first]) or torch.count_nonzero(w[L.BASE_S:]):
        raise ValueError("not a history-action-only projection")
    read.history_delta=w[first:L.BASE_S].clone()


class JapaneseLM(nn.Module):
    def __init__(self,mode="shift",drop=.045):
        super().__init__()
        self.mode=mode
        self.core=Core(V,112,4,224,4,1,drop)
        self.head=SpanHead(112,mode) if mode!="base" else None

    def forward(self,x,y=None,score=None,last=False):
        """Only the supervised positions need a dense vocabulary softmax."""
        if y is not None and hasattr(self,"recurrence"):
            assert not last
            p=self.forward(x)
            score=y.ne(PAD) if score is None else score
            return -p.gather(2,y[...,None]).squeeze(-1)[score].clamp_min(1.e-30).log()
        inputs=self.lexical(x,x,self.core.emb.weight) if hasattr(self,"lexical") else None
        h=self.core(x,inputs=inputs)
        if y is not None:
            assert not last
            if score is None:
                score=y.ne(PAD)
            ij=score.nonzero(as_tuple=True)
            outs=h[ij]
            labels=y[ij]
            ce=F.cross_entropy(F.linear(outs,self.core.emb.weight).float(),labels,reduction="none")
            if self.head is not None:
                ptr,g=self.head(h,x)
                eq=x[ij[0]]==labels[:,None]
                copy=(ptr[ij]*eq).sum(-1)
                gate=g[ij].squeeze(-1)
                ce=-(gate*copy+(1.-gate)*(-ce).exp()).clamp_min(1.e-30).log()
            return ce
        p=F.linear(h[:,-1:] if last else h,self.core.emb.weight).float().softmax(-1)
        if self.head is None:
            return p
        ptr,g=self.head(h,x,last=last)
        p=((1-g)*p).scatter_add(2,x[:,None,:].expand_as(ptr),g*ptr)
        if hasattr(self,"recurrence"):
            p=self.recurrence(p,h,x,last=last)
        return p


class Joint(nn.Module):
    def __init__(self,speech,records,lexicon):
        super().__init__()
        self.speech=speech
        self.records=records
        self.lexicon=lexicon
        self.agenda=False
        self.memo=False
        self.habits=False
        self.stories=False
        self.comparison=""
        self.compare_view="serial"
        self.context=176
        self.view='all'
        self.focus='all'
        self.layout='none'
        assert counts(self)["total"]<=1_000_000
        assert self.records.grammar.code=="ASRV-ASRV"
        assert V<=2048

    def save(self,dst):
        assert counts(self)["total"]<=1_000_000
        dst=Path(dst)
        dst.parent.mkdir(exist_ok=True,parents=True)
        correction=getattr(getattr(self.speech,"recurrence",None),"scope",None)
        torch.save(dict(view=self.view,focus=self.focus,layout=self.layout,recurrence=correction,agenda=self.agenda,memo=self.memo,habits=self.habits,stories=self.stories,comparison=self.comparison,compare_view=self.compare_view,context=self.context,mode=self.speech.mode,config=self.records.cfg.to_dict(),
                        state=self.state_dict(),extra=self.lexicon.extra,titles=self.lexicon.allow_titles,
                        gain_by_length=self.records.read.gain_by_length),dst)

    @staticmethod
    def load(path,device="cpu"):
        o=torch.load(path,map_location="cpu",weights_only=True)
        m=Joint(JapaneseLM(o["mode"]),make(Config(**o["config"])),Lexicon(o["extra"]))
        m.agenda=o.get("agenda",False)
        m.memo=o.get("memo",False)
        m.habits=o.get("habits",False)
        m.stories=o.get("stories",False)
        m.comparison=o.get("comparison","")
        m.compare_view=o.get("compare_view","serial")
        if m.compare_view not in paragraphs.V.MODES:
            raise ValueError("unknown comparison view")
        if m.comparison:
            protocol.Scheme.parse(m.comparison)
        m.context=o.get("context",176)
        m.view=o.get("view","all")
        m.focus=o.get("focus","all")
        m.layout=o.get("layout","none")
        assert m.layout in paragraphs.LAYOUTS
        assert m.view in protocol.VIEWS and m.focus in protocol.FOCUS
        m.lexicon.allow_titles=o.get("titles",False)
        m.records.read.gain_by_length=o.get("gain_by_length",False)
        if "speech.recurrence.theta" in o["state"]:
            m.speech.recurrence=recurrence.Recurrence(o["state"]["speech.recurrence.theta"],o["recurrence"])
        if "speech.boundary.weight" in o["state"]:
            binding.attach(m.speech)
        if "speech.lexical.roles" in o["state"]:
            m.speech.lexical=LexicalSharing(o["state"]["speech.lexical.roles"])
        if "records.reference" in o["state"]:
            m.records.register_buffer("reference",torch.empty_like(o["state"]["records.reference"]))
        if "records.read.reverse" in o["state"]:
            m.records.read.register_buffer("reverse",torch.empty_like(o["state"]["records.read.reverse"]))
        if "records.read.history_delta" in o["state"]:
            m.records.read.register_buffer("history_delta",torch.empty_like(o["state"]["records.read.history_delta"]))
        if "speech.core.blocks.0.adapter.down.weight" in o["state"]:
            rank=o["state"]["speech.core.blocks.0.adapter.down.weight"].size(0)
            add_adapters(m.speech,rank)
        m.load_state_dict(o["state"],strict=True)
        assert counts(m)["total"]<=1_000_000
        return m.to(device).eval()


@dataclass
class Session:
    words:dict=field(default_factory=dict)
    transcript:list=field(default_factory=list)
    history:list=field(default_factory=list)
    order:tuple=()


@dataclass
class Output:
    mode:str="failed"
    agenda:list=field(default_factory=list)
    interpretation:list=field(default_factory=list)
    decision:list=field(default_factory=list)
    ids:list=field(default_factory=list)
    text:str=""
    error:str=""
    interval:tuple|None=None
    payload:str=""
    prompt_lengths:tuple|None=None
    full_prompt:int=0


def parse_generated(seq,speaker,book):
    out=L.Grammar().parse(seq,speaker=="agent")
    acts=L.USER_ACTS if speaker=="user" else L.REPLY_ACTS
    if not out or not all(z[0] in acts for z in out):
        raise ValueError("wrong speaker or empty record")
    for z in out:
        L.validate(z,book)
    return out


def decide(model,obs,limit=96,batch=32):
    groups=defaultdict(list)
    for j,(h,u) in enumerate(obs):
        groups[(len(h),len(u))].append(j)
    pred=[None]*len(obs)
    for ids in groups.values():
        for a in range(0,len(ids),batch):
            sub=ids[a:a+batch]
            h,u=input_tensors([obs[i] for i in sub],model.grammar,next(model.parameters()).device)
            answers=model.generate(h,u,limit=limit)
            for k,row in zip(sub,answers.tolist()):
                pred[k]=row[:row.index(END)+1] if END in row else row
    return pred


@torch.inference_mode()
def reply_batch(model,sessions,raw,temperature=0.,seed=0,limit=None):
    """Only protocol markers are injected. The model emits the branch and all content."""
    assert len(raw)==len(sessions)
    if limit is None:
        limit=144 if model.layout=="none" else 768
    if not raw:
        return []
    model.eval()
    lx=model.lexicon
    x=[lx.encode(s,session.words) for session,s in zip(sessions,raw)]
    out=[Output() for _ in raw]
    queries=generate(model.speech,[parser_prompt(z) for z in x],limit=40)
    record_ids=[]
    prompts={}
    free=[i for i,y in enumerate(queries) if y==[FREE,END]]
    if hasattr(model.speech,"boundary"):
        spans=binding.choose(model.speech,lx,[raw[i] for i in free])
        for i,interval in zip(free,spans):
            out[i].interval=interval
            if interval is not None:
                try:
                    x[i]=binding.splice(lx,raw[i],interval,sessions[i].words,sessions[i].order)
                except ValueError as err:
                    out[i].error="quote/"+str(err)
    for i,(sess,seq) in enumerate(zip(sessions,queries)):
        if out[i].error:
            continue
        if seq==[FREE,END]:
            out[i].mode="chat"
            view=protocol.history_view(sess.transcript,model.view)
            out[i].full_prompt=5+len(x[i])+sum(len(t)+2 for t in view)
            view=protocol.first_view(view,model.focus)
            prompts[i]=talk_prompt(view+[x[i]],model.context)
            out[i].prompt_lengths=(len(prompts[i]),)*2
            continue
        try:
            out[i].interpretation=parse_generated(seq,"user",sess.words)
            record_ids.append(i)
            out[i].mode="record"
        except ValueError as err:
            out[i].error="parse/"+str(err)
    decisions=decide(model.records,[(sessions[i].history,out[i].interpretation) for i in record_ids])
    for i,seq in zip(record_ids,decisions):
        try:
            out[i].decision=parse_generated(seq,"agent",sessions[i].words)
            prompts[i]=voice_prompt(seq)
        except ValueError as err:
            out[i].error="decision/"+str(err)
    if prompts:
        order=list(prompts)
        def read_again(j,prefix):
            i=order[j]
            if out[i].mode!="chat":
                return prompts[i]
            view=protocol.after_header(sessions[i].transcript,prefix,model.view,model.focus)
            new=talk_prompt(view+[x[i]],model.context)
            out[i].prompt_lengths=(len(prompts[i]),len(new))
            return new
        outputs=paragraphs.respond(model.speech,list(prompts.values()),limit,temperature,seed,
                 read_again if model.focus!="all" or model.view in ("summary","reopen") else None,
                 model.layout,generate,compare=model.compare_view)
        for i,seq in zip(prompts,outputs):
            out[i].ids=seq
            try:
                if not seq or seq[-1]!=END or len(seq)==1:
                    raise ValueError("no end or empty turn")
                surface=seq[:-1]
                if (model.agenda or model.memo) and out[i].mode=="chat":
                    if model.layout!="none" and len(surface)>=8 and surface[7]==protocol.EXPAND:
                        out[i].agenda,out[i].text=paragraphs.split(lx,sessions[i].words,surface)
                        continue
                    out[i].agenda,surface=protocol.split(surface,model.memo,model.habits,
                                                        model.stories,model.comparison)
                    if (out[i].agenda[:2] in ([SEP,protocol.STORY],[SEP,protocol.COMPARE])):
                        index=protocol.describe(out[i].agenda,model.comparison)["register"]
                        out[i].payload=lx.decode([index],sessions[i].words)
                    if out[i].agenda[:2]==[SEP,protocol.HABIT]:
                        index=protocol.read_habit(out[i].agenda)["register"]
                        out[i].payload=lx.decode([index],sessions[i].words)
                    if out[i].agenda and out[i].agenda[0]==protocol.NOTE:
                        out[i].payload=lx.decode(protocol.read_note(out[i].agenda)[-1],sessions[i].words)
                if not surface:
                    raise ValueError("empty surface")
                out[i].text=lx.decode(surface,sessions[i].words)
            except (UnicodeError,ValueError) as err:
                out[i].error="surface/"+str(err)
    for i,(sess,y) in enumerate(zip(sessions,out)):
        # Keep the model's predictions when available. No reference labels,
        # correction or rejection sampling, even if a previous turn was wrong.
        if y.interpretation:
            sess.history+=y.interpretation+y.decision
        if lx.allow_titles:
            for token in y.ids:
                if token in TITLE_IDS:
                    sess.words.setdefault(token,L.LEX[token])
        if y.agenda and y.text:
            # The model's own emitted symbols are the entire representation
            # of this turn pair. No lookup or summary by an external program.
            sess.transcript.extend(([],y.agenda))
        else:
            sess.transcript.extend((x[i],y.ids[:-1] if y.text else []))
    return out
