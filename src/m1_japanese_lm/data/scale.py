"""Large-scale dataset generation with compositional holdout.

Generates, into --out-dir:
- `train.bin`: flat little-endian int32 token-id stream for training
  (loadable with numpy/torch without JSON parsing; ~4 bytes/token)
- `valid.jsonl`: train-distribution records (excluded from the train
  stream) for prefix-continuation eval
- `holdout.jsonl`: held-out unseen-composition records (excluded from
  the train stream) for generalization eval
- `meta.json`: generation metadata (counts, seed, split identity)

Meanings are routed by the HoldoutSplit: held-out meanings never enter
the train stream, and the valid/holdout eval sets never enter it either.

Usage:
    uv run python -m m1_japanese_lm.data.scale \
        --out-dir data/v0.1-scale --train-tokens 300000000 \
        --holdout data/holdout.json --create-holdout \
        --weights data/corpus-smoke/weights.json --seed 0
"""

from __future__ import annotations

import argparse
import json
import time
from array import array
from pathlib import Path

from ..lang.vocabulary import VOCAB_SIZE, encode_ids
from ..lang.encoder import encode
from .holdout import HoldoutSplit, count_meaning_space
from .records import language_version, make_record, meaning_key
from .sampler import MeaningSampler

_FLUSH_TOKENS = 4_000_000


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate(
    out_dir: Path,
    train_tokens: int,
    split: HoldoutSplit,
    seed: int = 0,
    valid_sentences: int = 10_000,
    holdout_sentences: int = 10_000,
    weights_path: Path | None = None,
    log_every: int = 10_000_000,
) -> dict:
    """Generate the scale dataset; returns the meta dict (also written)."""
    from .frequency import LexiconWeights

    weights = None
    if weights_path is not None:
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        weights = LexiconWeights.from_dict(data)
    sampler = MeaningSampler(seed=seed, weights=weights)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.bin"
    buffer = array("i")
    assert buffer.itemsize == 4, "int32 required for train.bin"

    valid_records: list[dict] = []
    holdout_records: list[dict] = []
    valid_keys: set[tuple] = set()
    holdout_keys: set[tuple] = set()

    train_tok_count = 0
    train_sent_count = 0
    heldout_seen = 0
    heldout_discarded = 0
    t0 = time.time()

    def train_done() -> bool:
        return (
            train_tok_count >= train_tokens
            and len(valid_records) >= valid_sentences
            and len(holdout_records) >= holdout_sentences
        )

    with train_path.open("wb") as train_file:
        while not train_done():
            meaning = sampler.sample()
            tokens = encode(meaning)
            ids = encode_ids(tokens)
            if split.is_held_out(meaning):
                heldout_seen += 1
                if len(holdout_records) < holdout_sentences:
                    key = meaning_key(meaning)
                    if key not in holdout_keys:
                        holdout_keys.add(key)
                        holdout_records.append(make_record(meaning))
                else:
                    heldout_discarded += 1
                continue
            if len(valid_records) < valid_sentences:
                key = meaning_key(meaning)
                if key not in valid_keys:
                    valid_keys.add(key)
                    valid_records.append(make_record(meaning))
                continue
            buffer.extend(ids)
            train_tok_count += len(ids)
            train_sent_count += 1
            if len(buffer) >= _FLUSH_TOKENS:
                train_file.write(buffer.tobytes())
                buffer = array("i")
            if train_tok_count % log_every < len(ids):
                elapsed = time.time() - t0
                print(
                    f"  {train_tok_count:,} tokens "
                    f"({train_tok_count / elapsed:,.0f} tok/s)"
                )
        if buffer:
            train_file.write(buffer.tobytes())

    _write_jsonl(out_dir / "valid.jsonl", valid_records)
    _write_jsonl(out_dir / "holdout.jsonl", holdout_records)

    meaning_space = count_meaning_space(split)
    meta = {
        "language_version": language_version(),
        "vocab_size": VOCAB_SIZE,
        "seed": seed,
        "train_tokens_target": train_tokens,
        "train_tokens": train_tok_count,
        "train_sentences": train_sent_count,
        "valid_sentences": len(valid_records),
        "holdout_sentences": len(holdout_records),
        "heldout_meanings_seen": heldout_seen,
        "heldout_meanings_discarded": heldout_discarded,
        "holdout_fraction": split.fraction,
        "holdout_seed": split.seed,
        "holdout_pairs": {
            slot: len(pairs) for slot, pairs in split.held_out.items()
        },
        "meaning_space": meaning_space,
        "weights": str(weights_path) if weights_path else None,
        "avg_tokens_per_sentence": train_tok_count / max(train_sent_count, 1),
        "generation_seconds": time.time() - t0,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-tokens", type=int, required=True)
    parser.add_argument("--valid-sentences", type=int, default=10_000)
    parser.add_argument("--holdout-sentences", type=int, default=10_000)
    parser.add_argument("--holdout", type=Path, required=True,
                        help="HoldoutSplit JSON (created with --create-holdout "
                             "or loaded otherwise)")
    parser.add_argument("--create-holdout", action="store_true",
                        help="create a new split instead of loading --holdout")
    parser.add_argument("--holdout-fraction", type=float, default=0.1)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.create_holdout:
        split = HoldoutSplit.create(fraction=args.holdout_fraction, seed=args.seed)
        split.save(args.holdout)
        print(f"created holdout split -> {args.holdout} "
              f"({split.num_held_out_pairs()} pairs)")
    else:
        split = HoldoutSplit.load(args.holdout)

    meta = generate(
        out_dir=args.out_dir,
        train_tokens=args.train_tokens,
        split=split,
        seed=args.seed,
        valid_sentences=args.valid_sentences,
        holdout_sentences=args.holdout_sentences,
        weights_path=args.weights,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
