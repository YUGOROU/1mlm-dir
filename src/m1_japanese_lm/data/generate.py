"""Dataset generation CLI: sample Meaning data and write JSONL splits.

Usage:
    uv run python -m m1_japanese_lm.data.generate \
        --out-dir data/v0.1 --train 10000 --valid 1000 --test 1000 --seed 0

Writes train.jsonl / valid.jsonl / test.jsonl (one record per line) and
meta.json (seed, sampler config, counts, vocabulary and language version).
Meanings are deduplicated globally across splits so that no identical
meaning appears in more than one split.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ..lang.lexicon import NOUNS, TIME_WORDS, VERBS
from ..lang.vocabulary import VOCAB_SIZE
from .frequency import LexiconWeights
from .records import language_version, make_record, meaning_key
from .sampler import MeaningSampler, SamplerConfig

_MAX_ATTEMPTS_FACTOR = 100


def generate_splits(
    counts: dict[str, int],
    config: SamplerConfig | None = None,
    seed: int = 0,
    weights: LexiconWeights | None = None,
) -> dict[str, list[dict]]:
    """Sample `counts` per split with global meaning-level dedup."""
    sampler = MeaningSampler(config, seed=seed, weights=weights)
    seen: set[tuple] = set()
    splits: dict[str, list[dict]] = {name: [] for name in counts}
    for name, count in counts.items():
        attempts = 0
        max_attempts = max(count * _MAX_ATTEMPTS_FACTOR, 1000)
        while len(splits[name]) < count:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(
                    f"could not sample {count} unique meanings for split {name!r} "
                    f"(space exhausted after {attempts} attempts)"
                )
            meaning = sampler.sample()
            key = meaning_key(meaning)
            if key in seen:
                continue
            seen.add(key)
            splits[name].append(make_record(meaning))
    return splits


def write_splits(splits: dict[str, list[dict]], out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in splits.items():
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train", type=int, default=10000)
    parser.add_argument("--valid", type=int, default=1000)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--weights", type=Path, default=None,
                        help="B2 weights JSON from m1_japanese_lm.data.frequency")
    args = parser.parse_args(argv)

    config = SamplerConfig()
    weights = None
    weights_meta = None
    if args.weights is not None:
        payload = json.loads(args.weights.read_text(encoding="utf-8"))
        weights = LexiconWeights.from_dict(payload["weights"])
        weights_meta = {
            "source": str(args.weights),
            "floor": weights.floor,
            "meta": payload.get("meta", {}),
        }
    counts = {"train": args.train, "valid": args.valid, "test": args.test}
    splits = generate_splits(counts, config, seed=args.seed, weights=weights)
    meta = {
        "language_version": language_version(),
        "seed": args.seed,
        "sampler_config": asdict(config),
        "counts": {name: len(records) for name, records in splits.items()},
        "vocab_size": VOCAB_SIZE,
        "lexicon": {
            "verbs": len(VERBS),
            "nouns": len(NOUNS),
            "time_words": len(TIME_WORDS),
        },
    }
    if weights_meta is not None:
        meta["weights"] = weights_meta
    write_splits(splits, args.out_dir, meta)
    total = sum(len(r) for r in splits.values())
    print(f"wrote {total} records to {args.out_dir}")


if __name__ == "__main__":
    main()
