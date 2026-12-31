"""One model-generated 3-bit symbol per utterance, ordinary Japanese after it.

P(y|history) = sum_c P(c|history) product_t P(y_t|history,y_<t,c).
The Transformer trunk receives raw dialogue only. Thus all eight alternatives
can be evaluated with ONE causal trunk and no extra Japanese vocabulary.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .net import counts,init
from .spoken import SpokenLM,Codec,VOC,END,PAD
from .decode_spoken import Cache

CODES=8
MODES=("constant","shuffle","human","latent")


class TurnModel(nn.Module):
    def __init__(self,source,mode,rank=80):
        super().__init__()
        if mode not in MODES or source.mode!="shift":
            raise ValueError(mode)
        self.mode=mode
        self.rank=rank
        self.speech=source
        d=source.core.d
        self.prior=nn.Linear(d,CODES)
        self.code=nn.Embedding(CODES,2*rank)
        self.low=nn.Linear(d,2*rank,bias=False)
        self.high=nn.Linear(rank,d,bias=False)
        self.register_buffer("freq",torch.ones(CODES)/CODES)
        self.prior.apply(init)
        nn.init.normal_(self.code.weight,std=.5)
        nn.init.normal_(self.low.weight,std=.6/d**.5)
        nn.init.normal_(self.high.weight,std=.1/rank**.5)
        assert counts(self)["total"]<=1_000_000

    @property
    def device(self):
        return self.low.weight.device

    def save(self,path,codec):
        torch.save(dict(state=self.state_dict(),chars=codec.chars,mode=self.mode,rank=self.rank,
                        loops=self.speech.core.loops),path)

    @staticmethod
    def load(path,device="cpu"):
        s=torch.load(path,weights_only=True,map_location="cpu")
        m=TurnModel(SpokenLM("shift",s["loops"]),s["mode"],s["rank"])
        m.load_state_dict(s["state"],strict=True)
        return m.eval().to(device),Codec(s["chars"])

    def states(self,h,code=None):
        """Rows x choices x width. Optional one choice per target row."""
        low=self.low(h)[:,None,:]
        if code is None:
            labels=self.code.weight[None]
            if self.mode=="constant":
                labels=labels[:,:1].expand(1,CODES,-1)
        else:
            labels=self.code(code)[:,None,:]
        g,v=(low+labels).chunk(2,-1)
        return h[:,None,:]+self.high(F.silu(g)*v)

    def conditions(self,h,copy,labels,code=None):
        """Log probability of one observed token per row for each choice."""
        state=self.states(h,code)
        w=self.speech.core.emb.weight
        gate=self.speech.head.mix(state).float().sigmoid().squeeze(-1)
        logits=F.linear(state,w).float()
        n,k=gate.shape
        ids=labels[:,None].expand(n,k)
        prob=(-F.cross_entropy(logits.reshape(n*k,VOC),ids.flatten(),reduction="none")).exp().view(n,k)
        return ((1.-gate)*prob+gate*copy[:,None]).clamp_min(1.e-30).log()

    def components(self,x,y,rows,starts,group,code=None):
        """Per-turn log prior and answer likelihood. rows = (batch,time).

        The act classifier reads each speaker position exactly once. Group
        assignments are only used to sum log likelihoods, never as a feature.
        """
        z=self.speech.core(x)
        prior=F.log_softmax(self.prior(z[starts]).float(),dim=-1)
        hidden=z[rows]
        labels=y[rows]
        ptr,_=self.speech.head(z,x)
        eq=x[rows[0]].eq(labels[:,None])
        cp=(ptr[rows]*eq).sum(-1)
        by_token=self.conditions(hidden,cp,labels,None if code is None else code[group])
        grouped=by_token.new_zeros((len(prior),by_token.size(1)))
        grouped.index_add_(0,group,by_token)
        return prior,grouped

    def objective(self,batch):
        x,y,rows,starts,group,target=batch
        code=target if self.mode!="latent" else None
        prior,cond=self.components(x,y,rows,starts,group,code)
        if self.mode=="latent":
            total=-(prior+cond).logsumexp(1)
            action=prior.new_zeros(len(prior))
        elif self.mode=="constant":
            assert not code.any()
            total=-cond[:,0]
            action=prior.new_zeros(len(prior))
        else:
            action=-prior.gather(1,code[:,None]).squeeze(1)
            total=action-cond[:,0]
        return total.sum()/len(group),action.sum().detach()

    @torch.inference_mode()
    def score(self,pairs,batch=10):
        """Score responses *without* ground-truth strategy labels."""
        prior=torch.empty(len(pairs),CODES,device=self.device)
        conditional=torch.empty_like(prior)
        ids=sorted(range(len(pairs)),key=lambda i:len(pairs[i][0])+len(pairs[i][1]))
        for j in range(0,len(ids),batch):
            sub=ids[j:j+batch]
            seqs=[pairs[i][0]+pairs[i][1] for i in sub]
            size=max(map(len,seqs))
            x=torch.tensor([s+[PAD]*(size-len(s)) for s in seqs],device=self.device)
            begins=torch.tensor([len(pairs[i][0])-1 for i in sub],device=self.device)
            pos=torch.arange(size-1,device=self.device)[None]
            mask=(pos>=begins[:,None]) & x[:,1:].ne(PAD)
            rows=mask.nonzero(as_tuple=True)
            starts=(torch.arange(len(sub),device=self.device),begins)
            a,b=self.components(x[:,:-1],x[:,1:],rows,starts,rows[0])
            prior[sub],conditional[sub]=a,b
        return prior,conditional


def inference_prior(m,last):
    return F.log_softmax(m.prior(last).float(),dim=-1)


def distribution(m,cache,selected):
    """Get the exact pointer mass and tie it to each conditional vocabulary.

    The copy distribution depends only on the trunk. A code conditions the
    binary copy gate and the novel distribution. No lexical filtering.
    """
    x,h=cache.x,cache.hidden
    n=x.shape[1]
    last=h[:,-1]
    state=m.states(last,selected)
    p=F.linear(state,m.speech.core.emb.weight).float().softmax(-1)
    head=m.speech.head
    q,k=head.qk(h).chunk(2,-1)
    scores=(q[:,-1:]@k.transpose(1,2))/8.
    width=min(3,n)
    valid=torch.arange(n,device=x.device)[None,:]>=cache.left[:,None]
    eq=x[:,-width:,None].eq(x[:,None,:]) & valid[:,-width:,None] & valid[:,None,:]
    feats=F.conv2d(F.pad(eq.float()[:,None],(3,0,3-width,0)),head.kernel,head.bias).relu()
    scores=scores+(head.gains(last)[:,:,None,None]*feats).sum(1)
    ptr=scores.masked_fill(~valid[:,None,:],-torch.inf).float().softmax(-1)
    g=head.mix(state).float().sigmoid()
    return ((1-g)*p).scatter_add(2,x[:,None,:].expand(-1,state.size(1),-1),g*ptr)


@torch.inference_mode()
def generate(m,contexts,rule="map",forced=None,batch=16,limit=80,temperature=0.,seed=239292):
    """MAP plan, Bayes predictive distribution, or class-frequency correction.

    'forced' is solely for an intervention that does not score likelihood.
    Completed rows are discarded at their first END. No retries.
    """
    if rule not in ("map","bayes","balanced","force"):
        raise ValueError(rule)
    if (forced is not None)!=(rule=="force"):
        raise ValueError("force needs one intervention per prompt")
    if forced is not None and len(forced)!=len(contexts):
        raise ValueError("intervention count")
    gen=torch.Generator(device=m.device).manual_seed(seed)
    outputs=[]
    chosen=[]
    prob=[]
    m.eval()
    for j in range(0,len(contexts),batch):
        part=contexts[j:j+batch]
        width=max(len(p) for p in part)
        x=torch.tensor([[PAD]*(width-len(p))+p for p in part],device=m.device)
        cache=Cache(m.speech)
        done=torch.zeros(len(part),dtype=torch.bool,device=m.device)
        generated=[]
        for i in range(limit):
            cache.advance(x,hidden_only=True)
            if i==0:
                loga=inference_prior(m,cache.hidden[:,-1])
                prob.append(loga)
                if rule=="bayes":
                    code=None
                    weights=loga
                elif rule=="force":
                    code=torch.as_tensor(forced[j:j+batch],device=m.device,dtype=torch.long)
                else:
                    rank=loga if rule=="map" else loga-m.freq.clamp_min(1.e-8).log()
                    code=rank.argmax(-1)
                if m.mode=="constant" and code is not None:
                    code=code*0
                chosen.extend((code if code is not None else loga.argmax(1)).tolist())
            dist=distribution(m,cache,code)
            p=(dist*weights.exp()[:,:,None]).sum(1) if code is None else dist[:,0]
            if temperature:
                pp=(p.clamp_min(1.e-35).log()/temperature).softmax(-1)
                nxt=torch.multinomial(pp,1,generator=gen).squeeze(1)
            else:
                nxt=p.argmax(-1)
            if code is None:
                token=dist.gather(2,nxt[:,None,None].expand(-1,CODES,-1)).squeeze(-1)
                weights=(weights+token.clamp_min(1.e-30).log()).log_softmax(-1)
            generated.append(nxt)
            done|=nxt.eq(END)
            if done.all():
                break
            x=nxt[:,None]
        for row in torch.stack(generated,1).tolist():
            outputs.append(row[:row.index(END)+1] if END in row else row)
    return outputs,chosen,torch.cat(prob).cpu()
