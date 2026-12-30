"""Disentangle the v0.2 WSP intervention on the actual upstream network."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from m1_japanese_lm.model import LoopedTransformer, ModelConfig
from m1_japanese_lm.model.wsp import MARKER_CLASS_BLOCKS, MARKER_DIRECTION_SCALE
from m1_japanese_lm.lang.vocabulary import TOKEN_TO_ID as ID, decode_ids, VOCAB_SIZE
from m1_japanese_lm.eval.metrics import score_sequences
from m1_japanese_lm.train.pretrain import get_batch, load_stream_bin

# input fixed, output fixed, clock fixed, marker output multiplier
DESIGNS = {
    "learn": (False, False, False, 1),
    "old": (True, True, True, 1),
    "x4": (True, True, True, 4),
    "clock": (False, False, True, 1),
    "tied": (True, True, False, 1),
    "input": (True, False, False, 1),
    "output": (False, True, False, 1),
    "input_clock": (True, False, True, 1),
}
STRUCT = [ID[k] for k in MARKER_CLASS_BLOCKS[-1][1]]
SMOKE_SHA = "254fa345dcc49aca837abaa14657d75af4d1b5b6a052d983cb0845bd043c8786"


class Intervention(LoopedTransformer):
    def __init__(self, name):
        self.fi, self.fo, clock, self.scale = DESIGNS[name]
        super().__init__(ModelConfig(vocab_size=VOCAB_SIZE, wsp_markers=self.fi or self.fo,
                                    wsp_iteration_schedule=clock))

    def matrices(self):
        # For asymmetric controls the original marker training rows are used
        # only on the learned side. Content rows stay tied in every condition.
        comp = self.embedding_weight()
        inp = comp if self.fi else self.embed.weight
        out = comp if self.fo else self.embed.weight
        if self.scale != 1:
            out = comp + (self.scale - 1) * self.wsp_fixed_embed
        return inp, out

    def forward(self, idx, targets=None):
        inp, out = self.matrices()
        x = F.embedding(idx, inp)
        for layer in self.prelude:
            x = layer(x, self.rope)
        for i in range(self.config.iterations):
            x = x + self.iter_embed[i]
            for layer in self.recurrent:
                x = layer(x, self.rope)
        for layer in self.coda:
            x = layer(x, self.rope)
        logits = self.final_norm(x) @ out.T
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten()) if targets is not None else None
        return logits, loss


def cap(gain, scale=1., k=len(STRUCT), d=128):
    """Same-class upper bound via Jensen and the RMSNorm radius."""
    margin = MARKER_DIRECTION_SCALE * scale * math.sqrt(d * k / (k - 1)) * gain
    return 1.0 / (1.0 + (k - 1) * math.exp(-margin))


@torch.inference_mode()
def evaluate(model, valid, n):
    model.eval()
    # One flat stream as in pretraining. Fixed chunks, no sampling or shuffling.
    nlls, pr, hits = [], [], []
    for rows in valid.split(64):
        x, y = rows[:, :-1], rows[:, 1:]
        logits = model(x)[0].flatten(0, 1)
        labels = y.flatten()
        mask = torch.isin(labels, torch.tensor(STRUCT, device=valid.device))
        ce = F.cross_entropy(logits, labels, reduction="none")
        nlls.append(ce)
        pr.append((-ce[mask]).exp())
        hits.append(logits[mask].argmax(-1).eq(labels[mask]))
    # Upper bound uses gamma on the 12 relevant coordinates only.
    gain = model.final_norm.weight[17:29].abs().max().item()
    bound = cap(gain, model.scale) if model.fo else None
    if bound is not None:
        assert torch.cat(pr).max().item() <= bound + 1.e-5
    torch.manual_seed(1307)
    sample = []
    for start in range(0, n, 64):
        seq = torch.full((min(64, n-start), 1), ID["@decl"], device=valid.device)
        for _ in range(40):
            p = model(seq)[0][:, -1].softmax(-1)
            seq = torch.cat((seq, torch.multinomial(p, 1)), dim=1)
            if (seq == ID["@end"]).any(-1).all():
                break
        sample += [decode_ids(row) for row in seq.tolist()]
    score = score_sequences(sample)
    return dict(nll=torch.cat(nlls).mean().item(), valid_tokens=valid.shape[0]*32,
                p_struct=torch.cat(pr).mean().item(), p_struct_max=torch.cat(pr).max().item(),
                acc_struct=torch.cat(hits).float().mean().item(),
                p_struct_bound=bound, gamma=gain,
                n=n, valid=score["valid_rate"], clean=score["clean_rate"],
                examples=score["samples"][:5])


def run(name, seed, stream, valid, args):
    torch.manual_seed(seed)
    model = Intervention(name).to(args.device)
    if model.fi == model.fo and model.scale == 1:
        probe = stream[:64].view(2, 32).to(args.device)
        with torch.no_grad():
            assert torch.equal(model(probe)[0], LoopedTransformer.forward(model, probe)[0])
    opt = torch.optim.AdamW(model.parameters(), lr=5.e-4)
    gen = torch.Generator().manual_seed(seed + 1)
    t0 = time.perf_counter()
    curve = []
    buf = []
    for i in range(args.steps):
        x, y = get_batch(stream, 32, 32, torch.device(args.device), gen)
        opt.param_groups[0]["lr"] = 5.e-4 * min((i + 1) / 20., 1.)
        opt.zero_grad(set_to_none=True)
        loss = model(x, y)[1]
        loss.backward()
        opt.step()
        buf.append(loss.item())
        if (i+1) % 100 == 0 or i+1 == args.steps:
            curve.append([i+1, sum(buf)/len(buf)])
            print(name, seed, curve[-1], round(time.perf_counter()-t0, 1), flush=True)
            buf = []
    elapsed = time.perf_counter() - t0
    m = evaluate(model, valid, args.samples)
    report = dict(design=name, seed=seed, device=args.device, torch=torch.__version__,
                  params=sum(p.numel() for p in model.parameters()),
                  extra_fixed_effective=20*128 if model.fi != model.fo else 0,
                  steps=args.steps, train_sec=elapsed, curve=curve, **m)
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.save / f"{name}-{seed}.pt")
    print(name, seed, m["nll"], m["clean"], flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("work/smoke"))
    p.add_argument("--out", type=Path, default=Path("results/wsp"))
    p.add_argument("--save", type=Path)
    p.add_argument("--designs", nargs="+", choices=list(DESIGNS), default=list(DESIGNS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--samples", type=int, default=512)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    assert hashlib.sha256((a.data/"train.bin").read_bytes()).hexdigest() == SMOKE_SHA
    stream = load_stream_bin(a.data / "train.bin")
    vl = [i for line in (a.data/"valid.jsonl").read_text().splitlines()
          for i in json.loads(line)["token_ids"]]
    v = torch.tensor(vl).unfold(0, 33, 32).to(a.device)
    for seed in a.seeds:
        for name in a.designs:
            dest = a.out / f"{name}-{seed}.json"
            stats = run(name, seed, stream, v, a)
            dest.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
