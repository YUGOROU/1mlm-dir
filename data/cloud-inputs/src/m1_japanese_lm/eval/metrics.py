"""Model-free scoring of generated token sequences.

Two scoring modes:
- score_sequences: unconditional generations (valid rate, realizability,
  per-constraint violation breakdown, distinct-n).
- score_continuation / summarize_continuations: prefix-continuation
  consistency. The prefix is assumed to come from clean sampler-generated
  data, so any constraint violation in the completed sequence involves
  tokens the model generated.
"""

from __future__ import annotations

from collections import Counter

from ..lang.parser import parse
from ..lang.realizer import realize_meaning
from .constraints import check_meaning


def truncate_at_end(tokens: list[str]) -> list[str] | None:
    """Tokens up to and including the first @end; None if @end is absent."""
    try:
        end = tokens.index("@end")
    except ValueError:
        return None
    return tokens[: end + 1]


def _ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(sequences: list[list[str]], n: int) -> dict:
    """Distinct n-gram counts over the given token sequences."""
    total = 0
    unique: set[tuple[str, ...]] = set()
    for seq in sequences:
        grams = _ngrams(seq, n)
        total += len(grams)
        unique.update(grams)
    return {
        "n": n,
        "unique": len(unique),
        "total": total,
        "ratio": (len(unique) / total) if total else 0.0,
    }


def score_sequences(token_sequences: list[list[str]]) -> dict:
    """Score raw unconditional generations (full sequences incl. prefix)."""
    per_sample: list[dict] = []
    violations: Counter[str] = Counter()
    valid = 0
    realizable = 0
    clean = 0
    scored_sequences: list[list[str]] = []
    for tokens in token_sequences:
        trunc = truncate_at_end(tokens)
        if trunc is None:
            per_sample.append({"status": "no_end", "tokens": tokens})
            scored_sequences.append(tokens)
            continue
        scored_sequences.append(trunc)
        try:
            meaning = parse(trunc)
        except ValueError as e:
            per_sample.append(
                {"status": "invalid", "tokens": trunc, "error": str(e)}
            )
            continue
        valid += 1
        viols = check_meaning(meaning)
        for v in viols:
            violations[v.constraint] += 1
        japanese = None
        try:
            japanese = realize_meaning(meaning)
            realizable += 1
        except ValueError:
            pass
        if not viols:
            clean += 1
        per_sample.append(
            {
                "status": "valid",
                "tokens": trunc,
                "japanese": japanese,
                "violations": [v.constraint for v in viols],
            }
        )
    total = len(token_sequences)
    return {
        "num_samples": total,
        "valid_rate": valid / total if total else 0.0,
        "realizable_rate": realizable / total if total else 0.0,
        "clean_rate": clean / total if total else 0.0,
        "constraint_violations": {
            "total": sum(violations.values()),
            "by_constraint": dict(violations),
            "per_valid_sample": (sum(violations.values()) / valid) if valid else 0.0,
        },
        "distinct": [
            distinct_n(scored_sequences, 1),
            distinct_n(scored_sequences, 2),
        ],
        "samples": per_sample,
    }


def score_continuation(prefix: list[str], continuation: list[str]) -> dict:
    """Score one prefix-continuation sample.

    `continuation` is the raw generated token list (prefix excluded).
    """
    trunc = truncate_at_end(continuation)
    if trunc is None:
        return {"status": "no_end", "continuation": continuation}
    full = prefix + trunc
    try:
        meaning = parse(full)
    except ValueError as e:
        return {"status": "invalid", "continuation": trunc, "error": str(e)}
    viols = check_meaning(meaning)
    japanese = None
    try:
        japanese = realize_meaning(meaning)
    except ValueError:
        pass
    return {
        "status": "clean" if not viols else "constraint_violation",
        "continuation": trunc,
        "japanese": japanese,
        "violations": [v.constraint for v in viols],
    }


def summarize_continuations(results: list[dict]) -> dict:
    """Aggregate per-sample prefix-continuation results."""
    total = len(results)
    counts: Counter[str] = Counter(r["status"] for r in results)
    violations: Counter[str] = Counter()
    for r in results:
        for constraint in r.get("violations", []):
            violations[constraint] += 1
    return {
        "num_samples": total,
        "clean_rate": counts.get("clean", 0) / total if total else 0.0,
        "status_counts": dict(counts),
        "constraint_violations": dict(violations),
        "samples": results,
    }
