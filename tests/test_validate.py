"""Tests for input-level contradiction auto-correction (lang/validate.py)."""

from __future__ import annotations

import pytest

from m1_japanese_lm.lang import Meaning, Polarity, Politeness, Tense, Unknown
from m1_japanese_lm.lang.validate import correct_tense_for_time, normalize
from m1_japanese_lm.lang import encode


def test_normalize_valid_meaning_unchanged():
    m = Meaning(verb="drink", object="coffee", time="today")
    normalized, corrections = normalize(m)
    assert normalized == m
    assert corrections == []


def test_tense_corrected_to_past_oriented_time_word():
    m = Meaning(verb="go", tense=Tense.NONPAST, time="yesterday")
    normalized, corrections = normalize(m)
    assert normalized.tense is Tense.PAST
    assert len(corrections) == 1
    assert corrections[0].field == "tense"
    assert corrections[0].before == "nonpast"
    assert corrections[0].after == "past"


def test_tense_corrected_to_future_oriented_time_word():
    m = Meaning(verb="go", tense=Tense.PAST, time="next_year")
    normalized, corrections = normalize(m)
    assert normalized.tense is Tense.NONPAST
    assert corrections[0].after == "nonpast"


def test_neutral_time_word_never_conflicts():
    for tense in (Tense.PAST, Tense.NONPAST):
        m = Meaning(verb="go", tense=tense, time="today")
        normalized, corrections = normalize(m)
        assert normalized == m
        assert corrections == []


def test_correct_tense_for_time_helper():
    tense, corr = correct_tense_for_time(Tense.NONPAST, "last_week")
    assert tense is Tense.PAST and corr is not None
    tense, corr = correct_tense_for_time(Tense.PAST, "tomorrow")
    assert tense is Tense.NONPAST and corr is not None
    tense, corr = correct_tense_for_time(Tense.PAST, None)
    assert tense is Tense.PAST and corr is None
    tense, corr = correct_tense_for_time(Tense.PAST, Unknown(katakana="スミス"))
    assert tense is Tense.PAST and corr is None


def test_unknown_time_word_dropped():
    m = Meaning(verb="go", time="nonexistent")
    normalized, corrections = normalize(m)
    assert normalized.time is None
    assert corrections[0].field == "time"


def test_disallowed_slot_dropped_with_adjective_and_counter():
    # go does not allow an object slot.
    m = Meaning(
        verb="go",
        object="coffee",
        object_adj="hot",
        object_count=2,
        object_counter="cup",
    )
    normalized, corrections = normalize(m)
    assert normalized.object is None
    assert normalized.object_adj is None
    assert normalized.object_count is None
    assert normalized.object_counter is None
    assert {c.field for c in corrections} == {"object"}


def test_disallowed_filler_dropped():
    # drink's object fillers are drinks only; book is not allowed.
    m = Meaning(verb="drink", object="book")
    normalized, corrections = normalize(m)
    assert normalized.object is None
    assert corrections[0].field == "object"
    assert "not an allowed filler" in corrections[0].reason


def test_unknown_filler_dropped():
    m = Meaning(verb="go", goal="nonexistent")
    normalized, corrections = normalize(m)
    assert normalized.goal is None
    assert "unknown" in corrections[0].reason


def test_unknown_adjective_dropped():
    m = Meaning(verb="eat", object="ramen", object_adj="nonexistent")
    normalized, corrections = normalize(m)
    assert normalized.object == "ramen"  # the slot itself survives
    assert normalized.object_adj is None
    assert corrections[0].field == "object_adj"


def test_unknown_adverb_dropped():
    m = Meaning(verb="go", adverb="nonexistent")
    normalized, corrections = normalize(m)
    assert normalized.adverb is None
    assert corrections[0].field == "adverb"


def test_unknown_counter_dropped():
    m = Meaning(verb="drink", object="coffee", object_count=2, object_counter="nonexistent")
    normalized, corrections = normalize(m)
    assert normalized.object == "coffee"
    assert normalized.object_count is None
    assert normalized.object_counter is None
    assert corrections[0].field == "object_counter"


def test_unknown_verb_left_for_encoder():
    m = Meaning(verb="nonexistent", object="coffee")
    normalized, corrections = normalize(m)
    assert normalized == m
    assert corrections == []
    with pytest.raises(ValueError):
        encode(normalized)


def test_unknown_fillers_exempt_when_spelled_out():
    m = Meaning(verb="meet", partner=Unknown(katakana="スミス"))
    normalized, corrections = normalize(m)
    assert normalized == m
    assert corrections == []


def test_pred_sentence_tense_correction():
    m = Meaning(pred_adj="tasty", topic="ramen", tense=Tense.NONPAST, time="yesterday")
    normalized, corrections = normalize(m)
    assert normalized.tense is Tense.PAST
    assert normalized.pred_adj == "tasty"
    assert len(corrections) == 1


def test_pred_sentence_otherwise_unchanged():
    m = Meaning(pred_adj="quiet", topic="park", politeness=Politeness.POLITE)
    normalized, corrections = normalize(m)
    assert normalized == m
    assert corrections == []


def test_normalized_meaning_encodes():
    """After normalize(), previously contradictory input encodes cleanly."""
    m = Meaning(verb="go", tense=Tense.NONPAST, time="yesterday", goal="station")
    normalized, _ = normalize(m)
    tokens = encode(normalized)
    assert "@past" in tokens
