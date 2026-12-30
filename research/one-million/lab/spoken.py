"""Character/byte codec and optional span continuation in a small LM."""
from __future__ import annotations
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F

from .net import Core, counts, init

PAD, START, END, USER, BOT = range(5)
BASE = 5 + 256
VOC = 2048


class Codec:
    """A reversible UTF-8 escape ALPHABET. No normalization or silent UNK."""
    def __init__(self, chars):
        assert len(chars) == len(set(chars)) == VOC-BASE
        self.chars = chars
        self.ids = {s: i+BASE for i, s in enumerate(chars)}

    @classmethod
    def fit(cls):
        from .corpora import rows
        c = Counter()
        for d in rows("real","train"):
            for _, s in d:
                c.update(s)
        return cls("".join(sorted(c, key=lambda ch: (-c[ch], ch))[:VOC-BASE]))

    def encode(self, s):
        out = []
        for ch in s:
            if ch in self.ids:
                out.append(self.ids[ch])
            else:
                out.extend(5 + b for b in ch.encode("utf-8"))
        return out

    def decode(self, ids):
        buf = bytearray()
        for i in ids:
            if i >= BASE:
                buf.extend(self.chars[i-BASE].encode("utf-8"))
            elif i >= 5:
                buf.append(i-5)
            else:
                raise ValueError("control token in utterance")
        return buf.decode("utf-8")

    def encode_dialog(self, d, open_turn=False):
        seq = [START]
        for who, s in d:
            seq += [USER+who] + self.encode(s) + [END]
        if open_turn:
            seq.append(BOT)
        return seq

    def decode_dialog(self, seq):
        if not seq or seq[0] != START:
            raise ValueError("no start")
        i, d = 1, []
        while i < len(seq):
            if seq[i] not in (USER, BOT):
                raise ValueError("missing role")
            j = seq.index(END, i+1)
            content = self.decode(seq[i+1:j])
            d.append([seq[i]-USER, content])
            i = j+1
        if self.encode_dialog(d) != list(seq):
            raise ValueError("noncanonical form")
        return d


def kernels():
    # Cross-correlation with a left/top padded equality matrix. At output
    # (i,j), kernel r checks x[i-r+1:i+1] == x[j-r:j]. Threshold all matches.
    w = torch.zeros(3, 1, 3, 4)
    for n in range(1,4):
        for k in range(n):
            w[n-1, 0, 2-k, 2-k] = 1.
    return w, torch.tensor([0., -1., -2.])


class SpanHead(nn.Module):
    """A learned positional pointer and a tiny frozen sequence operation."""
    def __init__(self, d, mode):
        super().__init__()
        self.mode = mode
        self.qk = nn.Linear(d,128,bias=False)
        self.mix = nn.Linear(d,1)
        # Same number of units for the learned and frozen stencil variant.
        if mode in ("shift", "plastic"):
            k, b = kernels()
            self.kernel = nn.Parameter(k, requires_grad=mode=="plastic")
            self.bias = nn.Parameter(b, requires_grad=mode=="plastic")
            self.gains = nn.Linear(d,3)
        self.apply(init)
        nn.init.constant_(self.mix.bias, -2.2)
        if mode in ("shift", "plastic"):
            with torch.no_grad():
                self.gains.bias.copy_(torch.tensor([1.5, 1., .5]))

    def match(self, x):
        eq = (x[:, :, None] == x[:, None, :]).to(self.kernel.dtype)
        feats = F.conv2d(F.pad(eq[:,None], (3,0,2,0)), self.kernel, self.bias)
        return F.relu(feats)

    def forward(self, h, x, last=False):
        q, k = self.qk(h).chunk(2, dim=-1)
        query = slice(-1, None) if last else slice(None)
        scores = q[:,query] @ k.transpose(-1,-2) / 8.
        if self.mode in ("shift","plastic"):
            features = self.match(x)[:, :, query, :]
            gain = self.gains(h[:, query]).transpose(1,2).unsqueeze(-1)
            scores = scores + (gain*features).sum(1)
        if not last:
            scores = scores.masked_fill(torch.ones(x.size(1), x.size(1),
                                                  device=x.device, dtype=torch.bool).triu(1), -torch.inf)
        # The model can point at any preceding input including controls.
        return scores.float().softmax(-1), self.mix(h[:, query]).float().sigmoid()


class SpokenLM(nn.Module):
    def __init__(self, mode="base", loops=1, drop=.08):
        super().__init__()
        assert mode in ("base", "pointer", "shift", "plastic")
        self.mode = mode
        self.core = Core(VOC, loops=loops, drop=drop)
        self.head = None if mode=="base" else SpanHead(self.core.d,mode)
        assert counts(self)["total"] <= 1_000_000

    def forward(self,x,y=None,last=False):
        """Exact marginal likelihood; no source pointer supervision."""
        h = self.core(x)
        out = h[:, -1:] if last else h
        logits = F.linear(out, self.core.emb.weight).float()
        if y is not None:
            assert not last
            nll = F.cross_entropy(logits.flatten(0,1),y.reshape(-1),reduction="none").reshape_as(y)
            if self.head is None:
                return nll
            ptr, mix = self.head(h,x)
            cp = (ptr*(x[:,None,:] == y[:,:,None])).sum(-1)
            gate = mix.squeeze(-1)
            return -(gate*cp + (1-gate)*(-nll).exp()).clamp_min(1.e-30).log()
        p = logits.softmax(-1)
        if self.head is None:
            return p
        ptr, mix = self.head(h, x, last)
        return ((1-mix)*p).scatter_add(2, x[:,None,:].expand_as(ptr), mix*ptr)
