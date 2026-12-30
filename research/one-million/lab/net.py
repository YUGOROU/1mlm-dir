"""Small decoder backbone. Self contained. Counts fixed coefficients too."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
from torch.nn import functional as F


def counts(model):
    learned = sum(x.numel() for x in model.parameters() if x.requires_grad)
    frozen = sum(x.numel() for x in model.parameters() if not x.requires_grad)
    buffers = sum(x.numel() for x in model.buffers())
    return dict(learned=learned, frozen=frozen, buffers=buffers,
                total=learned+frozen+buffers)


def init(m):
    if isinstance(m, (nn.Linear, nn.Embedding)):
        nn.init.normal_(m.weight, std=0.02)
        if getattr(m, "bias", None) is not None:
            nn.init.zeros_(m.bias)


def rms(d):
    return nn.RMSNorm(d, eps=1.e-5)


class Block(nn.Module):
    def __init__(self, d, heads, ff, drop):
        super().__init__()
        self.heads = heads
        self.norm1 = rms(d)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = rms(d)
        self.up = nn.Linear(d, 2*ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, h, rope, mask=None, visible=None):
        b, t, d = h.shape
        x = self.norm1(h)
        projected = self.qkv(x)
        if hasattr(self, "adapter"):
            projected = self.adapter(x, projected, visible)
        q, k, v = projected.reshape(b,t,3,self.heads,-1).permute(2,0,3,1,4).unbind()
        if rope is not None:
            c, s = rope
            def rotate(x):
                a, b = x.chunk(2, dim=-1)
                return torch.cat((a*c - b*s, a*s + b*c), dim=-1)
            q, k = rotate(q), rotate(k)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        h = h + self.drop(self.proj(z.transpose(1,2).reshape(b,t,d)))
        gate, value = self.up(self.norm2(h)).chunk(2, -1)
        return h + self.drop(self.down(F.silu(gate) * value))


class Core(nn.Module):
    def __init__(self, vocab, d=128, heads=4, ff=256, layers=4, loops=1, drop=0.05):
        super().__init__()
        assert d % (heads*2)==0 and layers >= 2 and loops > 0 and vocab <= 2048
        self.d, self.loops = d, loops
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads, ff, drop) for i in range(layers))
        self.norm = rms(d)
        self.drop = nn.Dropout(drop)
        inv = 10000.0**(-torch.arange(0,d//heads,2,dtype=torch.float)/(d//heads))
        self.register_buffer("freq", inv)
        if loops > 1:
            self.clock = nn.Parameter(torch.zeros(loops, d))
        self.apply(init)
        for block in self.blocks:
            for linear in [block.down, block.proj]:
                nn.init.normal_(linear.weight, std=0.02 / math.sqrt(2*(2+(layers-2)*loops)))

    def forward(self, x, extra=None, mask=None, use_rope=True, inputs=None):
        h = self.emb(x) if inputs is None else inputs
        if extra is not None:
            h = h + extra
        h = self.drop(h)
        rope = None
        if use_rope:
            phases = torch.outer(torch.arange(h.shape[1], device=h.device), self.freq)
            rope = (phases.cos().to(h.dtype), phases.sin().to(h.dtype))
        h = self.blocks[0](h, rope, mask, x)
        for i in range(self.loops):
            if self.loops>1:
                h = h + self.clock[i]
            for j in range(1, len(self.blocks)-1):
                h = self.blocks[j](h, rope, mask, x)
        return self.norm(self.blocks[-1](h, rope, mask, x))


def schedule(step, total, warm, peak, ratio=0.12):
    if step < warm:
        return peak * (step + 1)/warm
    frac = (step-warm) / max(1, total-1-warm)
    return peak*(ratio+(1-ratio)*0.5*(1+math.cos(math.pi*frac)))


def update(model, opt, loss, lr):
    if not torch.isfinite(loss).item():
        raise RuntimeError("Non-finite loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    for group in opt.param_groups:
        group["lr"] = lr
    opt.step()
