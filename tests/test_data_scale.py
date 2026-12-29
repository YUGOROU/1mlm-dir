"""Tests for large-scale dataset generation with holdout."""

from __future__ import annotations

import json
from array import array

from m1_japanese_lm.data.holdout import HoldoutSplit
from m1_japanese_lm.data.scale import generate
from m1_japanese_lm.lang.parser import parse
from m1_japanese_lm.lang.vocabulary import ID_TO_TOKEN


def _read_records(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_generate_small_dataset(tmp_path) -> None:
    split = HoldoutSplit.create(fraction=0.1, seed=0)
    out = tmp_path / "scale"
    meta = generate(
        out_dir=out,
        train_tokens=20_000,
        split=split,
        seed=0,
        valid_sentences=50,
        holdout_sentences=50,
        log_every=10**9,
    )

    # train.bin is a flat int32 stream of exactly meta["train_tokens"] ids
    ids = array("i")
    with (out / "train.bin").open("rb") as f:
        ids.frombytes(f.read())
    assert len(ids) == meta["train_tokens"]
    assert meta["train_tokens"] >= 20_000

    # every sentence in the train stream parses and is NOT held out
    tokens = [ID_TO_TOKEN[i] for i in ids]
    sentences = []
    current = []
    for tok in tokens:
        current.append(tok)
        if tok == "@end":
            sentences.append(current)
            current = []
    assert not current  # stream ends exactly at a sentence boundary
    assert len(sentences) == meta["train_sentences"]
    for sentence in sentences:
        meaning = parse(sentence)
        assert not split.is_held_out(meaning)

    # valid records are train-distribution; holdout records are held out
    valid = _read_records(out / "valid.jsonl")
    holdout = _read_records(out / "holdout.jsonl")
    assert len(valid) == 50
    assert len(holdout) == 50
    for record in valid:
        assert not split.is_held_out(parse(record["tokens"]))
    for record in holdout:
        assert split.is_held_out(parse(record["tokens"]))

    # eval sets are disjoint from each other by meaning identity
    valid_keys = {json.dumps(r["meaning"], sort_keys=True) for r in valid}
    holdout_keys = {json.dumps(r["meaning"], sort_keys=True) for r in holdout}
    assert valid_keys.isdisjoint(holdout_keys)

    # meta records the meaning-space partition (full v0.2 support incl.
    # optional modifiers; analytic count verified against brute force)
    assert meta["meaning_space"]["total"] == 119_605_139_712
    assert (out / "meta.json").exists()


def test_generate_deterministic(tmp_path) -> None:
    split = HoldoutSplit.create(fraction=0.1, seed=0)
    meta_a = generate(
        out_dir=tmp_path / "a", train_tokens=5_000, split=split, seed=1,
        valid_sentences=10, holdout_sentences=10, log_every=10**9,
    )
    meta_b = generate(
        out_dir=tmp_path / "b", train_tokens=5_000, split=split, seed=1,
        valid_sentences=10, holdout_sentences=10, log_every=10**9,
    )
    assert meta_a["train_tokens"] == meta_b["train_tokens"]
    assert (tmp_path / "a" / "train.bin").read_bytes() == (
        tmp_path / "b" / "train.bin"
    ).read_bytes()
