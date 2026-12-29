"""Round-trip tests: encode/parse must be exact inverses."""

from __future__ import annotations

import itertools

import pytest

from m1_japanese_lm.lang import (
    Meaning,
    Mood,
    Polarity,
    Politeness,
    Tense,
    Unknown,
    decode_ids,
    encode,
    encode_ids,
    parse,
)
from m1_japanese_lm.lang.vocabulary import VOCAB_BUDGET, VOCAB_SIZE


def _sample_meanings() -> list[Meaning]:
    meanings = []
    for mood, politeness, tense, polarity in itertools.product(
        Mood, Politeness, Tense, Polarity
    ):
        for time in (None, "yesterday", "tomorrow"):
            for location in (None, "cafe", "home"):
                for goal in (None, "station"):
                    for partner in (None, "friend"):
                        for obj in (None, "coffee", "ramen"):
                            for verb in ("drink", "eat", "go", "study", "come"):
                                meanings.append(
                                    Meaning(
                                        verb=verb,
                                        mood=mood,
                                        politeness=politeness,
                                        tense=tense,
                                        polarity=polarity,
                                        time=time,
                                        location=location,
                                        goal=goal,
                                        partner=partner,
                                        object=obj,
                                    )
                                )
    return meanings


@pytest.mark.parametrize("meaning", _sample_meanings())
def test_encode_parse_roundtrip(meaning: Meaning) -> None:
    assert parse(encode(meaning)) == meaning


@pytest.mark.parametrize("meaning", _sample_meanings()[:200])
def test_encode_ids_decode_ids_roundtrip(meaning: Meaning) -> None:
    tokens = encode(meaning)
    assert decode_ids(encode_ids(tokens)) == tokens
    assert parse(decode_ids(encode_ids(tokens))) == meaning


def test_unknown_word_roundtrip() -> None:
    meaning = Meaning(
        verb="meet",
        politeness=Politeness.POLITE,
        partner=Unknown("スミス"),
        object=Unknown("コーヒー"),
    )
    tokens = encode(meaning)
    assert tokens == [
        "@decl", "@polite", "@nonpast", "@pos",
        "@with", "@x_beg", "uk:ス", "uk:ミ", "uk:ス", "@x_end",
        "@obj", "@x_beg", "uk:コ", "uk:ー", "uk:ヒ", "uk:ー", "@x_end",
        "@v", "v:meet", "@end",
    ]
    assert parse(tokens) == meaning


def test_unknown_word_with_dakuten_roundtrip() -> None:
    meaning = Meaning(verb="go", location=Unknown("ギンザ"))
    assert parse(encode(meaning)) == meaning


def test_vocab_within_budget() -> None:
    assert VOCAB_SIZE <= VOCAB_BUDGET


@pytest.mark.parametrize(
    "tokens",
    [
        # missing @end
        ["@decl", "@plain", "@nonpast", "@pos", "@v", "v:drink"],
        # trailing tokens after @end
        ["@decl", "@plain", "@nonpast", "@pos", "@v", "v:drink", "@end", "@end"],
        # wrong feature order
        ["@plain", "@decl", "@nonpast", "@pos", "@v", "v:drink", "@end"],
        # slot out of canonical order (@obj before @time)
        [
            "@decl", "@plain", "@nonpast", "@pos",
            "@obj", "n:coffee", "@time", "time:yesterday",
            "@v", "v:drink", "@end",
        ],
        # slot out of canonical order (@goal after @with)
        [
            "@decl", "@plain", "@nonpast", "@pos",
            "@with", "n:friend", "@goal", "n:station",
            "@v", "v:go", "@end",
        ],
        # wrong filler prefix for the slot
        [
            "@decl", "@plain", "@nonpast", "@pos",
            "@obj", "time:yesterday", "@v", "v:drink", "@end",
        ],
        # empty unknown word
        [
            "@decl", "@plain", "@nonpast", "@pos",
            "@obj", "@x_beg", "@x_end", "@v", "v:drink", "@end",
        ],
        # unknown verb token
        ["@decl", "@plain", "@nonpast", "@pos", "@v", "n:coffee", "@end"],
    ],
)
def test_parser_rejects_malformed_input(tokens: list[str]) -> None:
    with pytest.raises(ValueError):
        parse(tokens)


def test_encoder_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError):
        encode(Meaning(verb="nonexistent_verb"))
    with pytest.raises(ValueError):
        encode(Meaning(verb="drink", object="nonexistent_noun"))
    with pytest.raises(ValueError):
        encode(Meaning(verb="drink", time="nonexistent_time"))


def test_encoder_rejects_non_chart_characters() -> None:
    with pytest.raises(ValueError):
        encode(Meaning(verb="drink", object=Unknown("abc")))
