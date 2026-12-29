"""Tests for model-free generation scoring."""

from __future__ import annotations

from m1_japanese_lm.eval.metrics import (
    distinct_n,
    score_continuation,
    score_sequences,
    summarize_continuations,
    truncate_at_end,
)
from m1_japanese_lm.lang.encoder import encode
from m1_japanese_lm.lang.schema import Meaning, Tense


def _tokens(verb: str = "go", **kwargs) -> list[str]:
    return encode(Meaning(verb=verb, **kwargs))


def test_truncate_at_end() -> None:
    assert truncate_at_end(["@decl", "@end", "extra"]) == ["@decl", "@end"]
    assert truncate_at_end(["@decl"]) is None


def test_distinct_n() -> None:
    seqs = [["a", "b", "a"], ["a", "b"]]
    d1 = distinct_n(seqs, 1)
    assert d1["unique"] == 2 and d1["total"] == 5
    d2 = distinct_n(seqs, 2)
    # bigrams: (a,b), (b,a), (a,b) -> 2 unique of 3 total
    assert d2["unique"] == 2 and d2["total"] == 3
    assert d2["ratio"] == 2 / 3


def test_score_sequences_mixed() -> None:
    good = _tokens(verb="go", time="today")
    bad_tense = _tokens(verb="go", tense=Tense.PAST, time="tomorrow")
    no_end = ["@decl", "@plain"]
    unknown_verb = ["@decl", "@plain", "@nonpast", "@pos", "@v", "v:nope", "@end"]
    report = score_sequences([good, bad_tense, no_end, unknown_verb])

    assert report["num_samples"] == 4
    # good, bad_tense and unknown_verb all parse (the parser does not
    # validate lexicon keys); no_end does not.
    assert report["valid_rate"] == 0.75
    assert report["clean_rate"] == 0.25
    # bad_tense realizes fine (the realizer does not check coherence);
    # unknown_verb fails in the conjugator.
    assert report["realizable_rate"] == 0.5
    by_constraint = report["constraint_violations"]["by_constraint"]
    assert by_constraint == {"time_tense_coherence": 1, "verb_known": 1}
    statuses = [s["status"] for s in report["samples"]]
    assert statuses == ["valid", "valid", "no_end", "valid"]


def test_score_sequences_empty() -> None:
    report = score_sequences([])
    assert report["num_samples"] == 0
    assert report["valid_rate"] == 0.0


def test_prefix_continuation_clean() -> None:
    full = _tokens(verb="go", time="today")
    prefix, continuation = full[:6], full[6:]
    result = score_continuation(prefix, continuation)
    assert result["status"] == "clean"
    assert result["japanese"] is not None


def test_prefix_continuation_tense_violation_across_boundary() -> None:
    # Prefix fixes @past; the continuation supplies a future time word.
    prefix = ["@decl", "@plain", "@past", "@pos"]
    continuation = ["@time", "time:tomorrow", "@v", "v:go", "@end"]
    result = score_continuation(prefix, continuation)
    assert result["status"] == "constraint_violation"
    assert result["violations"] == ["time_tense_coherence"]


def test_prefix_continuation_invalid() -> None:
    prefix = ["@decl", "@plain", "@nonpast", "@pos"]
    result = score_continuation(prefix, ["@end"])  # missing @v v:<key>
    assert result["status"] == "invalid"


def test_prefix_continuation_no_end() -> None:
    result = score_continuation(["@decl"], ["@plain", "@nonpast"])
    assert result["status"] == "no_end"


def test_summarize_continuations() -> None:
    results = [
        {"status": "clean"},
        {"status": "constraint_violation", "violations": ["time_tense_coherence"]},
        {"status": "invalid"},
    ]
    summary = summarize_continuations(results)
    assert summary["num_samples"] == 3
    assert summary["clean_rate"] == 1 / 3
    assert summary["status_counts"] == {
        "clean": 1,
        "constraint_violation": 1,
        "invalid": 1,
    }
    assert summary["constraint_violations"] == {"time_tense_coherence": 1}
