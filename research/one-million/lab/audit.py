"""Independent, weights-only v0.2 probes. No model updates."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch

from m1_japanese_lm.model import LoopedTransformer, ModelConfig
from m1_japanese_lm.lang.vocabulary import TOKEN_TO_ID as ID, encode_ids, decode_ids
from m1_japanese_lm.lang.parser import parse
from m1_japanese_lm.lang.encoder import encode
from m1_japanese_lm.lang.schema import Meaning
from m1_japanese_lm.lang.lexicon import VERB_BY_KEY, ADJ_BY_KEY, topic_nouns_for_adj, VERB_OBJECT_FILLERS
from m1_japanese_lm.eval.constraints import check_meaning
from m1_japanese_lm.data.holdout import HoldoutSplit
from m1_japanese_lm.data.sampler import MeaningSampler
from m1_japanese_lm.eval.metrics import score_sequences

CKPT_SHA = "f645d924f9aa60daea509de80f45f612ef9bfdc91b095bd225f7ec45fb4624ca"
FRAME = ["@decl", "@plain", "@nonpast", "@pos"]


def load_model(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != CKPT_SHA:
        raise ValueError("Expected the published v0.2 weights")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = LoopedTransformer(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model, dict(params=sum(p.numel() for p in model.parameters()),
                       step=ckpt["step"], loss_in_checkpoint=ckpt["loss"], sha256=CKPT_SHA)


@torch.inference_mode()
def last_logp(model, prefixes):
    groups = defaultdict(list)
    for i, p in enumerate(prefixes):
        groups[len(p)].append(i)
    result = torch.empty(len(prefixes), len(ID))
    for ids in groups.values():
        for j in range(0, len(ids), 128):
            rows = ids[j:j+128]
            x = torch.tensor([encode_ids(prefixes[i]) for i in rows])
            result[rows] = model(x)[0][:, -1, :].log_softmax(-1)
    return result


def read_samples(root, part):
    return [json.loads(s)["tokens"] for s in
            (root/"scale-v02-prod"/f"{part}.jsonl").read_text().splitlines()]


def held_pairs(tokens, split):
    # Return the identity AND rightmost position of each held pair.
    m = parse(tokens)
    out = {}
    def add(family, a, b, pos):
        if (a, b) in split.held_out[family]:
            out[family, a, b] = pos
    for slot in ("location", "goal", "partner", "object", "time"):
        noun = getattr(m, slot)
        add(slot, m.verb, noun, len(tokens)-2)
        if slot != "time" and getattr(m, slot + "_adj") is not None:
            role = dict(location="@loc", goal="@goal", partner="@with", object="@obj")[slot]
            add("noun_adj", noun, getattr(m, slot + "_adj"), tokens.index(role) + 2)
    add("pred", m.pred_adj, m.topic, len(tokens)-2)
    if m.object_counter:
        add("noun_counter", m.object, m.object_counter, tokens.index("c:"+m.object_counter))
    add("verb_adverb", m.verb, m.adverb, len(tokens)-2)
    assert bool(out) == split.is_held_out(m)
    return out


def audit_report(root, split, held):
    import random
    old = json.loads((root/"eval-v02-prod"/"report.json").read_text())
    rng = random.Random(old["seed"]+2)
    counts = Counter()
    for record in old["prefix_continuation_holdout"]["samples"]:
        target = rng.choice(held)
        cut = rng.randint(4, len(target)-2)
        prefix = target[:cut]
        assert prefix == record["prefix"]
        gold = held_pairs(target, split)
        if any(pos < cut for pos in gold.values()):
            counts["has_given_pair"] += 1
        else:
            counts["no_given_pair"] += 1
        counts["total"] += 1
        if record["status"] != "clean":
            continue
        counts["clean"] += 1
        tokens = prefix + record["continuation"]
        got = held_pairs(tokens, split)
        counts["any_held_in_full"] += int(bool(got))
        counts["new_held"] += int(any(pos >= cut for pos in got.values()))
        counts["completed_gold_pair"] += int(any(pos >= cut and k in gold for k, pos in got.items()))
        counts["whole_target"] += int(tokens == target)
    return dict(counts)


def teacher_probe(model, samples, split):
    # v0.2 chooses the predicate LAST, so the probability of producing
    # ANY compatible held-out combination can be summed exactly at that step.
    logp = last_logp(model, [s[:-2] for s in samples]).numpy().astype(np.float64)
    p = np.exp(logp)
    stats = defaultdict(list)
    for i, s in enumerate(samples):
        target = ID[s[-2]]
        pairs = held_pairs(s, split)
        pred = s[-3] == "@pred"
        kind = "pred" if pred else "verb"
        given = any(pos < len(s)-2 for pos in pairs.values())
        label = "given" if given else "new" if pairs else "seen"
        base = parse(s)
        if pred:
            possible = [("a:"+a, Meaning(topic=base.topic, pred_adj=a))
                        for a in ADJ_BY_KEY if base.topic in topic_nouns_for_adj(a)]
        else:
            from dataclasses import replace
            possible = [("v:"+v, replace(base, verb=v)) for v in VERB_BY_KEY]
            possible = [(t, m) for t, m in possible if not check_meaning(m)]
        allowed = [ID[t] for t, _ in possible]
        unseen = [ID[t] for t, m in possible if split.is_held_out(m)]
        assert target in allowed and (target in unseen) == bool(pairs)
        # Given cases are reported separately and never used as new completions.
        top = int(np.argmax(p[i]))
        vals = dict(top1=top == target, target_nats=-logp[i, target],
                    p_target=p[i, target], p_valid=sum(p[i, allowed]),
                    p_held=sum(p[i, unseen]), top_held=top in unseen,
                    uniform_held=len(unseen) / len(allowed), n_candidates=len(allowed))
        for key in [label, kind+"_"+label]:
            stats[key].append(vals)
        if label=="new":
            stats["new_mixed" if len(allowed) > len(unseen) else "new_only"].append(vals)
    return {k: dict(n=len(v), **{name: float(np.mean([row[name] for row in v]))
                                for name in v[0]}) for k, v in stats.items()}


def noun_probe(model, split):
    # Full crossed panel: condition on a fixed noun, measure the held-out
    # portion of its plausible predicates without relying on the sample mix.
    rel = defaultdict(list)
    for a in sorted(ADJ_BY_KEY):
        for n in topic_nouns_for_adj(a):
            rel[n].append(a)
    nouns = sorted(n for n in rel if any((a, n) in split.held_out["pred"] for a in rel[n]))
    prefixes = [FRAME+["@topic","n:"+n,"@pred"] for n in nouns]
    p = last_logp(model, prefixes).double().exp()
    rows = []
    for i, n in enumerate(nouns):
        held = [a for a in rel[n] if (a, n) in split.held_out["pred"]]
        prior = lambda a: 1./len(topic_nouns_for_adj(a))
        q = sum(prior(a) for a in held)/sum(prior(a) for a in rel[n])
        got = sum(p[i, ID["a:"+a]].item() for a in held)
        rows.append(dict(noun=n, held=held, model=got, sampler=q))
    return dict(rows=rows, p_model=float(np.mean([r["model"] for r in rows])),
                p_sampler=float(np.mean([r["sampler"] for r in rows])))


def echo(model, split):
    # Repetition is a deliberately artificial response criterion, not a
    # requirement for all natural conversations. No such pairs were used in training.
    kept = sorted(n for n in VERB_OBJECT_FILLERS["drink"] if
                  ("drink", n) not in split.held_out["object"])
    acc = []
    pool = [ID["n:"+n] for n in kept]
    for n in kept:
        question = ["@int"] + FRAME[1:] + ["@obj","n:"+n,"@v","v:drink","@end"]
        assert not check_meaning(parse(question))
        acc.append(question+FRAME+["@obj"])
    logp = last_logp(model, acc)
    prior = last_logp(model, [FRAME+["@obj"]])
    p = logp[:, pool].double().softmax(-1)
    base = prior[:, pool].double().softmax(-1)
    avg = p.mean(0)
    return dict(alternatives=kept, chance=1./len(pool), full_p=logp[:,pool].exp().diag().mean().item(),
                restricted_p=p.diag().mean().item(), restricted_acc=p.argmax(-1).eq(torch.arange(len(pool))).float().mean().item(),
                variation_from_mean=0.5*(p-avg).abs().sum(-1).mean().item(),
                matrix=p.tolist(), no_history=base[0].tolist())


def replay(valid, split, train_size=1_000_000):
    # Replay the sampler; validation set collected before training; after
    # reaching size, the production code does not filter recurring meanings.
    seen = {tuple(row) for row in valid}
    history, overlap = set(), set()
    train, count = 0, 0
    sampler = MeaningSampler(seed=0)
    while train < train_size:
        m = sampler.sample()
        if split.is_held_out(m):
            continue
        tokens = tuple(encode(m))
        if len(history) < len(valid):
            if tokens not in history:
                assert tuple(valid[len(history)]) == tokens
                history.add(tokens)
            continue
        train += len(tokens)
        if tokens in seen:
            count += 1
            overlap.add(tokens)
    return dict(valid=len(history), reconstructed_tokens=train,
                train_rows_in_valid=count, valid_reappearing=len(overlap))


@torch.inference_mode()
def generation(model, split, n=512):
    torch.manual_seed(129)
    rows = []
    for _ in range(n//64):
        x = torch.full((64,1), ID["@decl"])
        for _ in range(40):
            x = torch.cat([x, torch.multinomial(model(x)[0][:,-1].softmax(-1), 1)], 1)
            if (x == ID["@end"]).any(-1).all():
                break
        rows.extend([decode_ids(xx) for xx in x.tolist()])
    out = score_sequences(rows)
    return dict(n=len(rows), clean=out["clean_rate"],
                any_holdout=sum(bool(held_pairs(r["tokens"], split)) for r in out["samples"]
                                if r["status"]=="valid"), examples=out["samples"][:8])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/audit.json"))
    a = ap.parse_args()
    torch.manual_seed(0)
    model, report = load_model(a.ckpt)
    data = a.upstream/"data"
    split = HoldoutSplit.load(data/"holdout-v0.2.json")
    valid, held = (read_samples(data, k) for k in ("valid", "holdout"))
    report.update(torch=torch.__version__, archived=audit_report(data, split, held),
                  echo=echo(model, split), noun=noun_probe(model, split))
    print(report["archived"], report["echo"], report["noun"]["p_model"], flush=True)
    report["replay"] = replay(valid, split)
    print(report["replay"], flush=True)
    report["gen"] = generation(model, split)
    print(report["gen"]["clean"], report["gen"]["any_holdout"], flush=True)
    report["last"] = teacher_probe(model, valid+held, split)
    print(report["last"], flush=True)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
