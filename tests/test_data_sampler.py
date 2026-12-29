"""Tests for the Track A meaning sampler and dataset generation."""

from __future__ import annotations

import json

import pytest

from m1_japanese_lm.data import (
    MeaningSampler,
    SamplerConfig,
    make_record,
    meaning_from_dict,
    meaning_key,
    meaning_to_dict,
)
from m1_japanese_lm.data.generate import generate_splits, main, write_splits
from m1_japanese_lm.lang import Tense, encode, parse
from m1_japanese_lm.lang.lexicon import (
    SLOT_FILLERS,
    TIME_ORIENTATION,
    VERB_OBJECT_FILLERS,
    VERB_SLOTS,
)


def test_sampler_deterministic() -> None:
    a = MeaningSampler(SamplerConfig(), seed=42)
    b = MeaningSampler(SamplerConfig(), seed=42)
    assert [a.sample() for _ in range(50)] == [b.sample() for _ in range(50)]


def test_sampler_respects_verb_slots_and_categories() -> None:
    sampler = MeaningSampler(
        SamplerConfig(
            p_pred=0.0,
            p_time=1.0, p_location=1.0, p_goal=1.0, p_partner=1.0, p_object=1.0
        ),
        seed=0,
    )
    for _ in range(500):
        meaning = sampler.sample()
        allowed = VERB_SLOTS[meaning.verb]
        for slot in ("location", "goal", "partner", "object"):
            filler = getattr(meaning, slot)
            if filler is not None:
                assert slot in allowed, f"{meaning.verb} must not take {slot}"
                fillers = SLOT_FILLERS[slot]
                if slot == "object":
                    fillers = VERB_OBJECT_FILLERS.get(meaning.verb, fillers)
                assert filler in fillers, f"bad {slot} filler for {meaning.verb}: {filler}"
        if meaning.time is not None:
            assert meaning.time in SLOT_FILLERS["time"]


def test_sampled_meanings_roundtrip() -> None:
    sampler = MeaningSampler(SamplerConfig(), seed=7)
    for _ in range(500):
        meaning = sampler.sample()
        assert parse(encode(meaning)) == meaning


def test_tense_coheres_with_time_orientation() -> None:
    sampler = MeaningSampler(
        SamplerConfig(p_time=1.0, p_past=0.5), seed=11
    )
    for _ in range(500):
        meaning = sampler.sample()
        if meaning.time is None:
            continue
        orientation = TIME_ORIENTATION[meaning.time]
        if orientation == "past":
            assert meaning.tense is Tense.PAST, meaning
        elif orientation == "future":
            assert meaning.tense is Tense.NONPAST, meaning


def test_record_serialization_roundtrip() -> None:
    sampler = MeaningSampler(SamplerConfig(), seed=3)
    for _ in range(100):
        record = make_record(sampler.sample())
        meaning = meaning_from_dict(record["meaning"])
        assert meaning_to_dict(meaning) == record["meaning"]
        assert parse(record["tokens"]) == meaning
        # JSON survival
        assert meaning_from_dict(json.loads(json.dumps(record["meaning"]))) == meaning


def test_splits_are_disjoint_and_deduplicated() -> None:
    splits = generate_splits({"train": 300, "valid": 100, "test": 100}, seed=1)
    keys = [
        meaning_key(meaning_from_dict(record["meaning"]))
        for records in splits.values()
        for record in records
    ]
    assert len(keys) == len(set(keys)) == 500


def test_generate_splits_deterministic() -> None:
    a = generate_splits({"train": 50}, seed=9)
    b = generate_splits({"train": 50}, seed=9)
    assert a == b


def test_cli_writes_jsonl_and_meta(tmp_path) -> None:
    out = tmp_path / "data"
    main(["--out-dir", str(out), "--train", "200", "--valid", "50", "--test", "50", "--seed", "5"])
    for name, expected in (("train", 200), ("valid", 50), ("test", 50)):
        lines = (out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == expected
        record = json.loads(lines[0])
        assert set(record) == {"meaning", "tokens", "token_ids", "japanese"}
        assert parse(record["tokens"]) == meaning_from_dict(record["meaning"])
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 5
    assert meta["counts"] == {"train": 200, "valid": 50, "test": 50}
    assert meta["language_version"] == "artificial-language-v0.2"
    assert meta["vocab_size"] > 0


def test_write_splits_creates_dir(tmp_path) -> None:
    splits = generate_splits({"train": 10}, seed=2)
    out = tmp_path / "nested" / "dir"
    write_splits(splits, out, {"seed": 2})
    assert (out / "train.jsonl").exists()
    assert (out / "meta.json").exists()


def test_sampler_config_rejects_bad_probabilities() -> None:
    with pytest.raises(ValueError):
        SamplerConfig(p_time=1.5)


# --- v0.2 sampling ---


def test_pred_sampling_produces_compatible_predicative_sentences() -> None:
    from m1_japanese_lm.lang.lexicon import ADJ_COMPAT, NOUN_BY_KEY

    sampler = MeaningSampler(SamplerConfig(p_pred=1.0), seed=0)
    for _ in range(300):
        meaning = sampler.sample()
        assert meaning.pred_adj is not None
        assert meaning.verb is None
        assert meaning.topic is not None
        category = NOUN_BY_KEY[meaning.topic].category
        assert category in ADJ_COMPAT[meaning.pred_adj]
        # predicative sentences carry no verb-sentence slots
        assert meaning.object is None and meaning.adverb is None


def test_pred_tense_coheres_with_time_orientation() -> None:
    sampler = MeaningSampler(
        SamplerConfig(p_pred=1.0, p_time=1.0), seed=0
    )
    for _ in range(300):
        meaning = sampler.sample()
        assert meaning.time is not None
        orientation = TIME_ORIENTATION[meaning.time]
        if orientation == "past":
            assert meaning.tense is Tense.PAST
        elif orientation == "future":
            assert meaning.tense is Tense.NONPAST


def test_attributive_adjectives_are_compatible() -> None:
    from m1_japanese_lm.lang.lexicon import adjs_for_noun

    sampler = MeaningSampler(
        SamplerConfig(p_pred=0.0, p_adj=1.0, p_location=1.0, p_object=1.0),
        seed=0,
    )
    seen_adj = False
    for _ in range(300):
        meaning = sampler.sample()
        for slot in ("location", "goal", "partner", "object"):
            filler = getattr(meaning, slot)
            adj = getattr(meaning, f"{slot}_adj")
            if filler is not None:
                assert adj is not None
                assert adj in adjs_for_noun(filler)
                seen_adj = True
            else:
                assert adj is None
    assert seen_adj


def test_adverb_sampling() -> None:
    from m1_japanese_lm.lang.lexicon import ADVERB_BY_KEY

    sampler = MeaningSampler(SamplerConfig(p_pred=0.0, p_adverb=1.0), seed=0)
    for _ in range(100):
        meaning = sampler.sample()
        assert meaning.adverb in ADVERB_BY_KEY


def test_counter_sampling_is_compatible() -> None:
    from m1_japanese_lm.lang.lexicon import counters_for_noun

    sampler = MeaningSampler(
        SamplerConfig(p_pred=0.0, p_counter=1.0, p_object=1.0), seed=0
    )
    seen_counter = False
    for _ in range(300):
        meaning = sampler.sample()
        if meaning.object is None:
            continue
        compatible = counters_for_noun(meaning.object)
        if not compatible:
            # no compatible counter: none is added even at p_counter=1
            assert meaning.object_counter is None
            continue
        assert meaning.object_counter in compatible
        assert meaning.object_count is not None
        assert 1 <= meaning.object_count <= 10
        seen_counter = True
    assert seen_counter


def test_v02_sampled_meanings_roundtrip_and_realize() -> None:
    from m1_japanese_lm.lang import realize

    sampler = MeaningSampler(SamplerConfig(), seed=11)
    for _ in range(500):
        meaning = sampler.sample()
        assert parse(encode(meaning)) == meaning
        sentence = realize(encode(meaning))
        assert sentence.endswith("。")
