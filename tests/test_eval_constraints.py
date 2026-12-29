"""Tests for the rule-based semantic constraint checker."""

from __future__ import annotations

from m1_japanese_lm.data.sampler import MeaningSampler
from m1_japanese_lm.eval.constraints import (
    CONSTRAINT_FILLER_ALLOWED,
    CONSTRAINT_FILLER_KNOWN,
    CONSTRAINT_SLOT_ALLOWED,
    CONSTRAINT_TIME_TENSE,
    CONSTRAINT_VERB_KNOWN,
    check_meaning,
)
from m1_japanese_lm.lang.encoder import encode
from m1_japanese_lm.lang.parser import parse
from m1_japanese_lm.lang.schema import Meaning, Tense, Unknown


def _constraints(meaning: Meaning) -> set[str]:
    return {v.constraint for v in check_meaning(meaning)}


def test_sampler_data_has_zero_violations() -> None:
    """The checker must agree with the sampler: clean data, zero violations."""
    for seed in range(5):
        sampler = MeaningSampler(seed=seed)
        for _ in range(200):
            meaning = sampler.sample()
            parsed = parse(encode(meaning))
            assert check_meaning(parsed) == []


def test_unknown_verb_flagged() -> None:
    assert _constraints(Meaning(verb="nonexistent")) == {CONSTRAINT_VERB_KNOWN}


def test_future_time_with_past_tense_flagged() -> None:
    meaning = Meaning(verb="go", tense=Tense.PAST, time="tomorrow")
    assert CONSTRAINT_TIME_TENSE in _constraints(meaning)


def test_past_time_with_past_tense_ok() -> None:
    meaning = Meaning(verb="go", tense=Tense.PAST, time="yesterday")
    assert check_meaning(meaning) == []


def test_neutral_time_allows_both_tenses() -> None:
    for tense in (Tense.PAST, Tense.NONPAST):
        meaning = Meaning(verb="go", tense=tense, time="today")
        assert check_meaning(meaning) == []


def test_disallowed_slot_flagged() -> None:
    # go allows goal/partner, not location.
    meaning = Meaning(verb="go", location="office")
    assert CONSTRAINT_SLOT_ALLOWED in _constraints(meaning)


def test_object_filler_per_verb() -> None:
    # drink takes drinks only.
    assert CONSTRAINT_FILLER_ALLOWED in _constraints(
        Meaning(verb="drink", object="book")
    )
    # read takes book/letter.
    assert check_meaning(Meaning(verb="read", object="book")) == []
    # see takes movie/photo (items), not food.
    assert CONSTRAINT_FILLER_ALLOWED in _constraints(
        Meaning(verb="see", object="coffee")
    )
    assert check_meaning(Meaning(verb="see", object="movie")) == []


def test_unknown_filler_exempt_from_membership() -> None:
    # Spelled-out unknown words are part of the language; goal is allowed
    # for go, so this is clean.
    meaning = Meaning(verb="go", goal=Unknown(katakana="トウキョウ"))
    assert check_meaning(meaning) == []


def test_unknown_filler_still_subject_to_slot_allowed() -> None:
    meaning = Meaning(verb="go", location=Unknown(katakana="トウキョウ"))
    assert CONSTRAINT_SLOT_ALLOWED in _constraints(meaning)


def test_unknown_time_key_flagged() -> None:
    meaning = Meaning(verb="go", time="someday")
    assert _constraints(meaning) == {CONSTRAINT_FILLER_KNOWN}


def test_unknown_noun_key_flagged() -> None:
    meaning = Meaning(verb="go", goal="nowhere")
    assert _constraints(meaning) == {CONSTRAINT_FILLER_KNOWN}
