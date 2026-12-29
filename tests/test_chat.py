"""Tests for the chat utterance generation module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from m1_japanese_lm.chat.core import (
    Frame,
    build_prefix,
    generate_utterance,
    lexicon_options,
    load_model,
)
from m1_japanese_lm.lang.lexicon import NOUNS, TIME_WORDS, VERBS
from m1_japanese_lm.lang.parser import parse
from m1_japanese_lm.lang.vocabulary import TOKEN_TO_ID

# --- Frame ---


def test_frame_default_tokens():
    f = Frame()
    assert f.tokens() == ["@decl", "@plain", "@nonpast", "@pos"]


def test_frame_all_options():
    f = Frame(mood="interrogative", politeness="polite", tense="past", polarity="negative")
    assert f.tokens() == ["@int", "@polite", "@past", "@neg"]


# --- build_prefix ---


def test_build_prefix_frame_only():
    prefix, corrections = build_prefix(Frame())
    assert prefix == ["@decl", "@plain", "@nonpast", "@pos"]
    assert corrections == []


def test_build_prefix_with_time():
    prefix, corrections = build_prefix(Frame(), time="today")
    assert prefix == ["@decl", "@plain", "@nonpast", "@pos", "@time", "time:today"]
    assert corrections == []


def test_build_prefix_with_location():
    prefix, corrections = build_prefix(Frame(), location="gym")
    assert prefix == ["@decl", "@plain", "@nonpast", "@pos", "@loc", "n:gym"]
    assert corrections == []


def test_build_prefix_slot_order():
    prefix, corrections = build_prefix(Frame(), time="today", goal="station", verb="go")
    assert prefix == [
        "@decl", "@plain", "@nonpast", "@pos",
        "@time", "time:today",
        "@goal", "n:station",
        "@v", "v:go",
    ]
    assert corrections == []


def test_build_prefix_all_slots():
    prefix, corrections = build_prefix(
        Frame(),
        time="today", location="home",
        partner="friend", object="coffee", verb="drink",
    )
    assert prefix == [
        "@decl", "@plain", "@nonpast", "@pos",
        "@time", "time:today",
        "@loc", "n:home",
        "@with", "n:friend",
        "@obj", "n:coffee",
        "@v", "v:drink",
    ]
    assert corrections == []


def test_build_prefix_drops_disallowed_slots():
    """meet allows only location/partner: goal and object are dropped."""
    prefix, corrections = build_prefix(
        Frame(), goal="station", object="coffee", verb="meet"
    )
    assert prefix == ["@decl", "@plain", "@nonpast", "@pos", "@v", "v:meet"]
    fields = {c.field for c in corrections}
    assert fields == {"goal", "object"}


def test_build_prefix_corrects_tense_to_past_oriented_time():
    prefix, corrections = build_prefix(Frame(tense="nonpast"), time="yesterday")
    assert prefix[:4] == ["@decl", "@plain", "@past", "@pos"]
    assert len(corrections) == 1
    assert corrections[0].field == "tense"
    assert corrections[0].after == "past"


def test_build_prefix_corrects_tense_to_future_oriented_time():
    prefix, corrections = build_prefix(Frame(tense="past"), time="tomorrow")
    assert prefix[:4] == ["@decl", "@plain", "@nonpast", "@pos"]
    assert len(corrections) == 1
    assert corrections[0].after == "nonpast"


def test_build_prefix_drops_unknown_filler():
    prefix, corrections = build_prefix(Frame(), location="nonexistent")
    assert prefix == ["@decl", "@plain", "@nonpast", "@pos"]
    assert len(corrections) == 1
    assert corrections[0].field == "location"


def test_build_prefix_all_tokens_in_vocab():
    prefix, corrections = build_prefix(
        Frame(mood="interrogative", politeness="polite", tense="past", polarity="negative"),
        time="yesterday", location="restaurant", verb="eat",
    )
    assert corrections == []
    for tok in prefix:
        assert tok in TOKEN_TO_ID, f"token {tok!r} not in vocabulary"


# --- lexicon_options ---


def test_lexicon_options_structure():
    opts = lexicon_options()
    assert len(opts["verbs"]) == len(VERBS)
    assert len(opts["nouns"]) == len(NOUNS)
    assert len(opts["time_words"]) == len(TIME_WORDS)
    assert opts["moods"] == ["declarative", "interrogative"]
    assert opts["politeness_levels"] == ["plain", "polite"]
    assert opts["tenses"] == ["nonpast", "past"]
    assert opts["polarities"] == ["affirmative", "negative"]


def test_lexicon_options_entries_have_key_and_japanese():
    opts = lexicon_options()
    for v in opts["verbs"]:
        assert "key" in v and "japanese" in v
    for n in opts["nouns"]:
        assert "key" in n and "japanese" in n and "category" in n
    for t in opts["time_words"]:
        assert "key" in t and "japanese" in t


# --- generate_utterance (requires a checkpoint; use a tiny random model) ---


@pytest.fixture(scope="module")
def tiny_model():
    """Create a tiny randomly-initialized model for generation tests."""
    from m1_japanese_lm.model import LoopedTransformer, ModelConfig

    config = ModelConfig(
        vocab_size=len(TOKEN_TO_ID),
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        num_prelude_layers=1,
        num_recurrent_layers=1,
        num_coda_layers=1,
        iterations=2,
    )
    model = LoopedTransformer(config)
    model.eval()
    return model


def test_generate_utterance_returns_valid_structure(tiny_model):
    torch.manual_seed(0)
    prefix, _ = build_prefix(Frame())
    result = generate_utterance(tiny_model, prefix, device="cpu")
    assert result.prefix_tokens == prefix
    assert result.full_tokens[: len(prefix)] == prefix
    assert len(result.full_tokens) > len(prefix)
    assert result.continuation_tokens == result.full_tokens[len(prefix):]
    # japanese may be None if the random model produced an invalid sequence
    assert result.japanese is None or isinstance(result.japanese, str)


def test_generate_utterance_full_sequence_parses(tiny_model):
    """With a random model the output may not be valid Japanese, but
    generate_utterance should not crash — it returns japanese=None instead.
    """
    torch.manual_seed(42)
    prefix, _ = build_prefix(Frame(), verb="drink")
    result = generate_utterance(tiny_model, prefix, device="cpu", max_new_tokens=8)
    assert len(result.continuation_tokens) > 0


def test_generate_utterance_respects_prefix(tiny_model):
    torch.manual_seed(7)
    prefix, _ = build_prefix(Frame(politeness="polite", tense="past"))
    result = generate_utterance(tiny_model, prefix, device="cpu")
    assert result.full_tokens[:4] == ["@decl", "@polite", "@past", "@pos"]
