"""Tests for the compositional holdout split."""

from __future__ import annotations

import pytest

from m1_japanese_lm.data.holdout import (
    HoldoutSplit,
    count_meaning_space,
    enumerate_pairs,
    iter_meaning_space,
)
from m1_japanese_lm.data.sampler import MeaningSampler
from m1_japanese_lm.lang.lexicon import TIME_BY_KEY, VERB_SLOTS
from m1_japanese_lm.lang.schema import Meaning, Tense, Unknown


def test_enumerate_pairs_covers_sampler_support() -> None:
    pairs = enumerate_pairs()
    # time is allowed for every verb
    assert len(pairs["time"]) == len(VERB_SLOTS) * len(TIME_BY_KEY)
    pair_sets = {slot: set(ps) for slot, ps in pairs.items()}
    sampler = MeaningSampler(seed=1)
    for _ in range(3000):
        meaning = sampler.sample()
        if meaning.pred_adj is not None:
            # predicative sentence: checked against the pred family
            assert (meaning.pred_adj, meaning.topic) in pair_sets["pred"]
            continue
        for slot in ("time", "location", "goal", "partner", "object"):
            filler = getattr(meaning, slot)
            if filler is None or isinstance(filler, Unknown):
                continue
            assert (meaning.verb, filler) in pair_sets[slot], (
                f"sampler produced pair outside enumeration: "
                f"{slot}={filler} with verb={meaning.verb}"
            )
        # v0.2 families
        for slot in ("location", "goal", "partner", "object"):
            filler = getattr(meaning, slot)
            adj = getattr(meaning, f"{slot}_adj")
            if filler is not None and adj is not None:
                assert (filler, adj) in pair_sets["noun_adj"]
        if meaning.object is not None and meaning.object_counter is not None:
            assert (meaning.object, meaning.object_counter) in pair_sets["noun_counter"]
        if meaning.adverb is not None:
            assert (meaning.verb, meaning.adverb) in pair_sets["verb_adverb"]


def test_create_is_deterministic() -> None:
    a = HoldoutSplit.create(fraction=0.1, seed=42)
    b = HoldoutSplit.create(fraction=0.1, seed=42)
    c = HoldoutSplit.create(fraction=0.1, seed=43)
    assert a.held_out == b.held_out
    assert a.held_out != c.held_out


def test_fraction_respected_per_slot() -> None:
    fraction = 0.1
    split = HoldoutSplit.create(fraction=fraction, seed=0)
    for slot, pairs in enumerate_pairs().items():
        expected = round(len(pairs) * fraction)
        assert len(split.held_out[slot]) == expected


def test_is_held_out_basic() -> None:
    split = HoldoutSplit.create(fraction=0.5, seed=0)
    verb, filler = next(iter(split.held_out["location"]))
    assert split.is_held_out(Meaning(verb=verb, location=filler))
    # no slots -> never held out
    assert not split.is_held_out(Meaning(verb=verb))
    # Unknown fillers are not part of the pair tables
    assert not split.is_held_out(
        Meaning(verb=verb, location=Unknown(katakana="トウキョウ"))
    )


def test_save_load_roundtrip(tmp_path) -> None:
    split = HoldoutSplit.create(fraction=0.1, seed=7)
    path = tmp_path / "holdout.json"
    split.save(path)
    loaded = HoldoutSplit.load(path)
    assert loaded.held_out == split.held_out
    assert loaded.fraction == split.fraction
    sampler = MeaningSampler(seed=3)
    for _ in range(500):
        meaning = sampler.sample()
        assert loaded.is_held_out(meaning) == split.is_held_out(meaning)


def test_invalid_fraction_rejected() -> None:
    with pytest.raises(ValueError):
        HoldoutSplit.create(fraction=0.0)
    with pytest.raises(ValueError):
        HoldoutSplit.create(fraction=1.0)


def test_meaning_space_total_matches_independent_computation() -> None:
    """iter_meaning_space must reproduce the known CORE support size.

    3,912,192 = 3,761,280 core verb sentences (verified independently from
    the lexicon tables) + 150,912 predicative sentences (524 compatible
    (adjective, topic) combos x 36 time options x 8 feature combos).
    Optional v0.2 modifiers on verb sentences are not enumerated here;
    count_meaning_space computes the full support exactly.
    """
    total = sum(1 for _ in iter_meaning_space())
    assert total == 3_912_192


def test_count_meaning_space_partitions() -> None:
    split = HoldoutSplit.create(fraction=0.1, seed=0)
    counts = count_meaning_space(split)
    # Full support incl. optional v0.2 modifiers; the analytic count was
    # verified against exhaustive enumeration for a single-slot verb.
    assert counts["total"] == 119_605_139_712
    assert counts["held_out"] + counts["train"] == counts["total"]
    # 10% of pairs per family (9 families) removes over half of meanings
    # (meanings with more features are more likely to contain a held-out pair)
    ratio = counts["held_out"] / counts["total"]
    assert 0.3 < ratio < 0.7


def test_is_held_out_v02_families() -> None:
    split = HoldoutSplit.create(fraction=0.5, seed=0)
    # noun_adj family
    noun, adj = next(iter(split.held_out["noun_adj"]))
    assert split.is_held_out(Meaning(verb="eat", object=noun, object_adj=adj))
    # pred family
    adj2, topic = next(iter(split.held_out["pred"]))
    assert split.is_held_out(Meaning(pred_adj=adj2, topic=topic))
    # noun_counter family
    noun2, counter = next(iter(split.held_out["noun_counter"]))
    assert split.is_held_out(
        Meaning(verb="buy", object=noun2, object_count=2, object_counter=counter)
    )
    # verb_adverb family
    verb, adverb = next(iter(split.held_out["verb_adverb"]))
    assert split.is_held_out(Meaning(verb=verb, adverb=adverb))


def test_count_meaning_space_total_exceeds_core_enumeration() -> None:
    """The full support (with optional modifiers) must exceed the core."""
    split = HoldoutSplit.create(fraction=0.1, seed=0)
    counts = count_meaning_space(split)
    core = sum(1 for _ in iter_meaning_space())
    assert counts["total"] > core
    assert counts["held_out"] <= counts["total"]
