"""Neural dialogue LMs. No world rules and no answer oracle.

The two API arguments h and u are visible history and user clauses in the
chosen grammar. All networks decode after a *single* reply token. Pointers
are marginalized at training and inference, without supervising addresses.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .language import PAD, BEG, END, IN, HIST, VOCAB, Grammar, BASE_S, ACTS, SPECIALS
from .net import Core, counts, init, rms


@dataclass(frozen=True)
class Config:
    kind: str = "scan"
    grammar: str = "ASRV-ASRV"
    size: str = "full"
    loops: int = 1
    dropout: float = .025
    heads: int = 4

    @property
    def widths(self):
        # Transformer dimension, attention heads, MLP, layers, field embedding,
        # decision layer. Separate sizes for search and transfer.
        return dict(micro=(48,3,96,2,6,20), small=(80,4,160,3,8,32),
                    full=(128,4,272,5,12,48))[self.size]

    def to_dict(self):
        return asdict(self)


def input_tensors(observations, grammar, device="cpu"):
    """Batches are bucketed by observed lengths only. Never takes targets."""
    hist, user = zip(*observations)
    assert len({len(h) for h in hist})==1 and len({len(u) for u in user})==1
    perm = grammar.permutation(False)
    h = torch.tensor(hist, dtype=torch.long).reshape(len(hist),-1,4)[:,:,perm]
    u = torch.tensor(user, dtype=torch.long).reshape(len(user),-1,4)[:,:,perm]
    return h.to(device), u.to(device)


def targets(replies,grammar,device="cpu"):
    enc = [grammar.encode(y,True,False) for y in replies]
    n = max(map(len,enc))
    return torch.tensor([row+[PAD]*(n-len(row)) for row in enc],device=device)


def shifted(y):
    return F.pad(y[:,:-1],(1,0),value=BEG)


def token_loss(p,y):
    return -p.gather(-1,y.unsqueeze(-1)).squeeze(-1).clamp_min(1.e-30).log()*y.ne(PAD)


def write_weights(logits, first, duration=None):
    """Parallel log-domain scan. Returns per-row mass and unclaimed mass.

    logits: B x inputs x channels x history. 'first' flags scan direction.
    A read with no writes has residual probability one.
    """
    z = logits.float()
    # Two independent monotonic directions, no masking by speech act.
    survival = F.logsigmoid(-z)
    if duration is not None:
        # One write followed by d-1 identical writes. No extra rows.
        survival = survival * duration
        write = -torch.expm1(survival)
    else:
        write = z.sigmoid()
    prefix = F.pad(survival[..., :-1].cumsum(-1), (1,0))
    suffix = F.pad(survival[..., 1:].flip(-1).cumsum(-1).flip(-1), (0,1))
    cumulative = torch.where(first, prefix, suffix)
    return write*cumulative.exp(), survival.sum(-1).exp()


def both_directions(z):
    assert z.size(-2)%2==0
    return z.unflatten(-2,(-1,2)).mean(-2).repeat_interleave(2,dim=-2)


class Codes(nn.Module):
    """Fixed identity circuit. No knowledge of words, roles or truth values."""
    def __init__(self, vocab=VOCAB):
        super().__init__()
        r = math.ceil(math.log2(vocab))
        codes = ((torch.arange(vocab)[:,None] >> torch.arange(r)) & 1).float()*2-1
        self.codes = nn.Parameter(codes,requires_grad=False)
        self.offset = nn.Parameter(torch.tensor(float(1-r)),requires_grad=False)

    def forward(self, left, right):
        # B x M x 4 and B x N x 4. Compare corresponding columns.
        q,k = self.codes[left], self.codes[right]
        return F.relu((q[:,:,None]*k[:,None]).sum(-1)+self.offset)


class Read(nn.Module):
    """Record-pair attention. Writes, values and roles have no hard semantic rules."""
    def __init__(self, cfg):
        super().__init__()
        d,_,_,_,f,w = cfg.widths
        self.cfg, self.n = cfg, cfg.heads
        self.fields=nn.Embedding(VOCAB,f)
        self.h=nn.Linear(4*f,w,bias=False)
        self.u=nn.Linear(4*f,w)
        self.with_codes = cfg.kind not in ("learn","soft_learn")
        if self.with_codes:
            self.codes=Codes()
        # Learned mix of independent evidence per field; no AND or key selection.
        self.compare=nn.Linear(8,w,bias=False)
        self.scores=nn.Linear(w,self.n)
        self.gain_by_length=False
        self.repeat=cfg.kind=="repeat"
        if self.repeat:
            self.draw=torch.Generator().manual_seed(178+torch.initial_seed()%1000000)
        self.use_scan=cfg.kind not in ("soft","soft_learn")
        if self.use_scan:
            self.register_buffer("first", (torch.arange(self.n)%2==0)[:,None])
        else:
            self.slope=nn.Parameter(torch.ones(self.n)*.5)
        self.project=nn.Linear(4*f+(w+1)*self.n,d)
        self.norm=rms(d)
        self.apply(init)
        nn.init.normal_(self.compare.weight,std=.28)
        nn.init.normal_(self.fields.weight,std=.2)
        nn.init.normal_(self.h.weight,std=.11)
        nn.init.normal_(self.u.weight,std=.11)
        nn.init.normal_(self.scores.weight,std=.12)
        nn.init.constant_(self.scores.bias,-2.2)

    def forward(self,h,u,disable=()):
        b,t,_=h.shape
        # End of the input is a visible symbol, not a forced decoder stop.
        u=F.pad(u,(0,0,0,1),value=END)
        if t==0:
            h=torch.full((b,1,4),HIST,dtype=torch.long,device=u.device)
        m,hc = u.size(1),h.size(1)
        qe=self.fields(u).flatten(2)
        feature=self.fields(h)
        if hasattr(self,"history_delta"):
            if self.history_delta.size(0)==VOCAB:
                feature=feature+self.history_delta[h]
            else:
                assert self.history_delta.size(0)==len(ACTS)
                j=h-(BASE_S-len(ACTS))
                valid=(j>=0)&(j<len(ACTS))
                feature=feature+valid[...,None]*self.history_delta[j.clamp(0,len(ACTS)-1)]
        ke=feature.flatten(2)
        if self.with_codes and "codes" not in disable:
            matches=self.codes(u,h)
            # Also expose *identity* with the most recent raw clause. This
            # is not a resolved referent. No role or value is selected.
            recent=self.codes(h[:,-1:],h).expand(-1,m,-1,-1)
        else:
            # Trainable, uncalibrated dot products, same number of channels.
            a,c=qe.view(b,m,4,-1),ke.view(b,hc,4,-1)
            matches=(a[:,:,None]*c[:,None]).sum(-1)
            recent=(c[:,-1:]*c).sum(-1)[:,None].expand(-1,m,-1,-1)
        if "recent" in disable:
            recent=torch.zeros_like(recent)
        pair=F.silu(self.h(ke)[:,None]+self.u(qe)[:,:,None]+
                    self.compare(torch.cat((matches,recent),dim=-1)))
        z=self.scores(pair).transpose(-1,-2)
        if self.cfg.kind=="twoway":
            # A detector is shared by two opposite recurrences, even
            # though the decoder remains free to mix their outputs.
            z=both_directions(z)
        if self.use_scan and "scan" not in disable:
            duration=None
            if self.training and self.repeat:
                bank=torch.tensor([1.,1.,1.,1.,2.,4.,16.,64.,256.])
                sample=torch.randint(len(bank),(b,1,1,hc),generator=self.draw)
                duration=bank[sample].to(h.device)
            if self.gain_by_length:
                z=z*max(1.,1.+math.log(hc/28.)/2.5)
            mass,null=write_weights(z,self.first,duration)
        else:
            # A trainable recency alternative, with an explicit null key.
            if not self.use_scan:
                ranks=torch.arange(1,hc+1,device=h.device,dtype=z.dtype)
                age=torch.where((torch.arange(self.n,device=h.device)%2==0)[:,None],
                                ranks,ranks.flip(0))
                z=z-self.slope[:,None]*age.log()
            weight=F.pad(z,(0,1)).float().softmax(-1)
            mass,null=weight[...,:-1],weight[...,-1]
        summary=torch.cat((qe,(mass@pair).flatten(2),null),dim=-1)
        state=self.norm(self.project(summary))
        if hasattr(self,"reverse"):
            # Optional fitted pointer-only correction. The decoder state
            # remains frozen. Each query may use the other scan direction.
            assert self.use_scan and "scan" not in disable and not self.repeat
            other,_=write_weights(z,~self.first)
            col=self.cfg.grammar.split("-")[0].index("A")
            j=u[:,:,col]-(BASE_S-len(ACTS))
            alpha=self.reverse[j.clamp(0,len(ACTS)-1)]*((j>=0)&(j<len(ACTS)))
            mass=mass.lerp(other,alpha[:,:,None,None])
        return state,mass,u,h


class DialogueLM(nn.Module):
    """Common inference contract. Does not accept gold lengths or world state."""
    def __init__(self,cfg):
        super().__init__()
        self.cfg=cfg
        self.grammar=Grammar.from_code(cfg.grammar)
        self.disabled=()

    def nll(self,h,u,y):
        return token_loss(self.prob(self.prepare(h,u),shifted(y)),y)

    @torch.inference_mode()
    def generate(self,h,u,limit=96,temperature=0.,generator=None):
        self.eval()
        memory=self.prepare(h,u)
        x=torch.full((h.size(0),1),BEG,dtype=torch.long,device=u.device)
        done=torch.zeros(len(h),dtype=torch.bool,device=u.device)
        for _ in range(limit):
            p=self.prob(memory,x,last=True)[:,0]
            if temperature>0:
                p=F.softmax(p.clamp_min(1e-35).log()/temperature,dim=-1)
                nxt=torch.multinomial(p,1,generator=generator)[:,0]
            else:
                nxt=p.argmax(-1)
            x=torch.cat((x,nxt.masked_fill(done,PAD)[:,None]),dim=-1)
            done |= nxt.eq(END)
            if done.all():
                break
        return x[:,1:]


def resolve_column(h,u,symbol):
    """Optional sparse reference by the same column of visible messages.

    A chosen symbol may *stand for* the last non-special token in its
    column. There is no key search, salience score or fact update here.
    Return a view without changing the stored input or doing anything if
    the conversation has no prior content in that column.
    """
    if h.size(1)==0:
        return u
    j=torch.arange(h.size(1),device=h.device)+1
    last=((h>=len(SPECIALS))*j[None,:,None]).amax(1,keepdim=True)
    earlier=h.gather(1,(last-1).clamp_min(0))
    return torch.where((u==symbol)&(last!=0),earlier,u)


class RecordLM(DialogueLM):
    def __init__(self,cfg):
        super().__init__(cfg)
        d,heads,ff,layers,_,w = cfg.widths
        self.core=Core(VOCAB,d,heads,ff,layers,cfg.loops,cfg.dropout)
        self.read=Read(cfg)
        self.phase=nn.Embedding(4,d)
        self.q=nn.Linear(d,w,bias=False)
        self.k=nn.Linear(d,w,bias=False)
        self.add=nn.Linear(d,d,bias=False)
        self.mix=nn.Linear(d,1+4*(cfg.heads+2))
        # Three relative clause-order weights: earlier, aligned, later.
        self.fixed=cfg.kind!="order_learn"
        self.position=nn.Parameter(torch.tensor([0.,6.,0.]) if self.fixed else
                                   torch.zeros(3),requires_grad=not self.fixed)
        for m in (self.phase,self.q,self.k,self.add,self.mix):
            init(m)
        nn.init.normal_(self.add.weight,std=.004)
        assert counts(self)["total"]<=1_000_000

    def prepare(self,h,u):
        if hasattr(self,"reference"):
            u=resolve_column(h,u,self.reference)
        return self.read(h,u,self.disabled)

    def prob(self,memory,x,last=False):
        r,mass,u,h=memory
        idx=torch.arange(x.shape[1],device=x.device)
        phase=self.phase(idx%4)
        q=self.q(F.normalize(phase+self.core.emb(x),dim=-1)*math.sqrt(self.core.d))
        scores=(q@self.k(r).transpose(1,2))/math.sqrt(q.shape[-1])
        if "order" not in self.disabled:
            rel=torch.arange(r.size(1),device=x.device)[None,:]-(idx//4)[:,None]
            scores=scores+self.position[rel.sign()+1]
        align=scores.float().softmax(-1)
        z=self.core(x,phase+self.add(align@r))
        if last:
            z,align=z[:,-1:],align[:,-1:]
        plain=F.linear(z,self.core.emb.weight).float().softmax(-1)
        if "pointer" in self.disabled or self.cfg.kind=="nocopy":
            return plain
        # Choice of a lexical token OR a channel and a field. All sums are
        # over latent addresses; no label or oracle pointer is ever supplied.
        b,t,_=z.shape
        mix=self.mix(z).float().softmax(-1)[:,:,1:].view(b,t,-1,4)
        direct=align[:,:,:,None]*mix[:,:,0:1,:]
        recent=mix[:,:,1:2,:]
        w=(align@mass.flatten(2)).reshape(b,t,self.cfg.heads,h.size(1))
        old=w.transpose(2,3)@mix[:,:,2:,:]
        if "recent" in self.disabled:
            recent=recent*0.
        # The residual from null pointers is assigned to the LM distribution.
        ids=torch.cat((u,h[:,-1:],h),dim=1).flatten(1)
        weight=torch.cat((direct,recent,old),dim=2).flatten(2)
        p=(1-weight.sum(-1,keepdim=True)).clamp_min(0.)*plain
        return p.scatter_add(2,ids[:,None,:].expand_as(weight),weight)


class FlatLM(DialogueLM):
    """Strong token-level reference with the same lexical/phase alphabet."""
    def __init__(self,cfg):
        super().__init__(cfg)
        d,heads,ff,layers,_,w=cfg.widths
        self.core=Core(VOCAB,d,heads,ff+(16 if cfg.size=="full" else 0),
                       layers,cfg.loops,cfg.dropout)
        self.phase=nn.Embedding(5,d)
        self.source=nn.Embedding(3,d)
        init(self.phase)
        init(self.source)
        self.copy=cfg.kind=="flatcopy"
        if self.copy:
            self.qk=nn.Linear(d,w*2,bias=False)
            self.mix=nn.Linear(d,1)
            init(self.qk)
            init(self.mix)
        assert counts(self)["total"]<=1_000_000

    def generate(self,h,u,limit=96,temperature=0.,generator=None):
        from .flat_cache import generate
        return generate(self,h,u,limit,temperature,generator)

    def prepare(self,h,u):
        hist=F.pad(h.flatten(1),(1,0),value=HIST)
        user=F.pad(u.flatten(1),(1,0),value=IN)
        return torch.cat((hist,user),dim=1),hist.size(1)

    def prob(self,memory,x,last=False):
        src,split=memory
        seq=torch.cat((src,x),dim=1)
        s=src.size(1)
        ids=torch.arange(seq.size(1),device=x.device)
        segment=(ids>=split).long()+(ids>=s).long()
        phase=torch.where(ids<split,(ids-1)%4,(ids-s)%4)
        phase[:1]=4
        phase[split]=4
        z=self.core(seq,self.phase(phase)+self.source(segment))
        out=z[:,-1:] if last else z[:,s:]
        p=F.linear(out,self.core.emb.weight).float().softmax(-1)
        if not self.copy or "pointer" in self.disabled:
            return p
        q,k=self.qk(z).chunk(2,-1)
        q=q[:,-1:] if last else q[:,s:]
        scores=q@k[:,:s].transpose(1,2)/math.sqrt(q.size(-1))
        copy=scores.float().softmax(-1)
        gate=self.mix(out).float().sigmoid()
        return ((1-gate)*p).scatter_add(2,src[:,None,:].expand_as(copy),gate*copy)


def make(cfg):
    if cfg.kind in ("flat","flatcopy"):
        return FlatLM(cfg)
    if cfg.kind not in ("scan","soft","learn","soft_learn","order_learn","nocopy","repeat","twoway"):
        raise ValueError(cfg.kind)
    return RecordLM(cfg)
