"""Tests for the artificial language v0.2 features.

Covers: attributive adjectives, predicative-adjective sentences,
adverbs, object counters, the expanded lexicon (new domains), and the
schema validations that keep the two sentence types disjoint.
"""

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
    encode,
    parse,
    realize,
)
from m1_japanese_lm.lang.conjugator import conjugate_adjective
from m1_japanese_lm.lang.lexicon import ADJECTIVES, ADVERBS, COUNTERS
from m1_japanese_lm.lang.vocabulary import VOCAB_BUDGET, VOCAB_SIZE

FEATURES = list(itertools.product(Mood, Politeness, Tense, Polarity))


def _pred_meanings() -> list[Meaning]:
    meanings = []
    for adj in ADJECTIVES:
        for topic in ("ramen", "park"):
            for mood, politeness, tense, polarity in FEATURES:
                for time in (None, "yesterday"):
                    meanings.append(
                        Meaning(
                            pred_adj=adj.key,
                            topic=topic,
                            mood=mood,
                            politeness=politeness,
                            tense=tense,
                            polarity=polarity,
                            time=time,
                        )
                    )
    return meanings


def _verb_meanings_v02() -> list[Meaning]:
    meanings = []
    # attributive adjectives on every noun slot
    for adj in ADJECTIVES:
        for slot in ("location", "goal", "partner", "object"):
            filler = {
                "location": "park",
                "goal": "station",
                "partner": "friend",
                "object": "ramen",
            }[slot]
            verb = {
                "location": "walk",
                "goal": "go",
                "partner": "meet",
                "object": "eat",
            }[slot]
            meanings.append(
                Meaning(verb=verb, **{slot: filler, f"{slot}_adj": adj.key})
            )
    # adverbs on a few verbs
    for adv in ADVERBS:
        for verb in ("walk", "go", "read"):
            meanings.append(Meaning(verb=verb, adverb=adv.key))
    # counters: every counter x numbers {1, 5, 10} x a few objects
    for counter in COUNTERS:
        for count in (1, 5, 10):
            for obj in ("coffee", "book"):
                meanings.append(
                    Meaning(
                        verb="buy",
                        object=obj,
                        object_count=count,
                        object_counter=counter.key,
                    )
                )
    # adjective + counter together
    meanings.append(
        Meaning(
            verb="read",
            object="book",
            object_adj="interesting",
            object_count=3,
            object_counter="book",
        )
    )
    # new domain verbs with their characteristic slots
    meanings += [
        Meaning(verb="sing", object="song", partner="friend"),
        Meaning(verb="swim", location="sea"),
        Meaning(verb="climb", goal="mountain"),
        Meaning(verb="play_instrument", object="guitar"),
        Meaning(verb="fish", object="fish", location="sea"),
        Meaning(verb="travel", goal="airport", partner="family"),
        Meaning(verb="stay", goal="hotel"),
        Meaning(verb="ride", goal="train"),
        Meaning(verb="get_off", location="station"),
        Meaning(verb="keep_pet", object="dog", location="home"),
        Meaning(verb="scold", object="child"),
        Meaning(verb="praise", object="child", location="school"),
        Meaning(verb="do", object="game"),
        Meaning(verb="do", object="sports"),
    ]
    # unknown word as topic
    meanings.append(Meaning(pred_adj="famous", topic=Unknown(katakana="スミス")))
    return meanings


@pytest.mark.parametrize("meaning", _pred_meanings())
def test_pred_sentence_roundtrip(meaning: Meaning) -> None:
    assert parse(encode(meaning)) == meaning


@pytest.mark.parametrize("meaning", _verb_meanings_v02())
def test_verb_sentence_v02_roundtrip(meaning: Meaning) -> None:
    assert parse(encode(meaning)) == meaning


def test_vocab_size_v02() -> None:
    """v0.2 vocabulary: 193 (v0.1) + 86 new tokens = 279."""
    assert VOCAB_SIZE == 279
    assert VOCAB_SIZE <= VOCAB_BUDGET


# --- adjective conjugation tables -------------------------------------


@pytest.mark.parametrize(
    "adj_key,tense,polarity,politeness,expected",
    [
        # i-adjective: おいしい
        ("tasty", Tense.NONPAST, Polarity.AFFIRMATIVE, Politeness.PLAIN, "おいしい"),
        ("tasty", Tense.NONPAST, Polarity.NEGATIVE, Politeness.PLAIN, "おいしくない"),
        ("tasty", Tense.PAST, Polarity.AFFIRMATIVE, Politeness.PLAIN, "おいしかった"),
        ("tasty", Tense.PAST, Polarity.NEGATIVE, Politeness.PLAIN, "おいしくなかった"),
        ("tasty", Tense.NONPAST, Polarity.AFFIRMATIVE, Politeness.POLITE, "おいしいです"),
        ("tasty", Tense.NONPAST, Polarity.NEGATIVE, Politeness.POLITE, "おいしくないです"),
        ("tasty", Tense.PAST, Polarity.AFFIRMATIVE, Politeness.POLITE, "おいしかったです"),
        ("tasty", Tense.PAST, Polarity.NEGATIVE, Politeness.POLITE, "おいしくなかったです"),
        # na-adjective: 静か
        ("quiet", Tense.NONPAST, Polarity.AFFIRMATIVE, Politeness.PLAIN, "静かだ"),
        ("quiet", Tense.NONPAST, Polarity.NEGATIVE, Politeness.PLAIN, "静かではない"),
        ("quiet", Tense.PAST, Polarity.AFFIRMATIVE, Politeness.PLAIN, "静かだった"),
        ("quiet", Tense.PAST, Polarity.NEGATIVE, Politeness.PLAIN, "静かではなかった"),
        ("quiet", Tense.NONPAST, Polarity.AFFIRMATIVE, Politeness.POLITE, "静かです"),
        ("quiet", Tense.NONPAST, Polarity.NEGATIVE, Politeness.POLITE, "静かではありません"),
        ("quiet", Tense.PAST, Polarity.AFFIRMATIVE, Politeness.POLITE, "静かでした"),
        ("quiet", Tense.PAST, Polarity.NEGATIVE, Politeness.POLITE, "静かではありませんでした"),
    ],
)
def test_adjective_conjugation_table(
    adj_key: str, tense: Tense, polarity: Polarity, politeness: Politeness, expected: str
) -> None:
    assert conjugate_adjective(adj_key, tense, polarity, politeness) == expected


def test_all_adjectives_conjugate_in_all_forms() -> None:
    """Every lexicon adjective must produce all 8 forms without error."""
    for adj in ADJECTIVES:
        for tense, polarity, politeness in itertools.product(
            Tense, Polarity, Politeness
        ):
            form = conjugate_adjective(adj.key, tense, polarity, politeness)
            assert form
            if adj.conjugation == "i":
                assert form.startswith(adj.japanese[:-1])
            else:
                assert form.startswith(adj.japanese)


# --- realizer expectations ---------------------------------------------


@pytest.mark.parametrize(
    "meaning,expected",
    [
        (
            Meaning(verb="eat", politeness=Politeness.POLITE, tense=Tense.PAST,
                    object="ramen", object_adj="tasty"),
            "おいしいラーメンを食べました。",
        ),
        (
            Meaning(verb="walk", location="park", location_adj="quiet"),
            "静かな公園で散歩する。",
        ),
        (
            Meaning(verb="walk", location="park", adverb="slowly"),
            "公園でゆっくりと散歩する。",
        ),
        (
            Meaning(verb="go", goal="station", adverb="soon"),
            "駅にすぐに行く。",
        ),
        (
            Meaning(verb="drink", politeness=Politeness.POLITE, object="coffee",
                    object_count=2, object_counter="cup"),
            "コーヒーを2杯飲みます。",
        ),
        (
            Meaning(verb="read", object="book", object_adj="interesting",
                    object_count=3, object_counter="book"),
            "おもしろい本を3冊読む。",
        ),
        (
            Meaning(pred_adj="tasty", topic="ramen", politeness=Politeness.POLITE),
            "ラーメンはおいしいです。",
        ),
        (
            Meaning(pred_adj="quiet", topic="park", tense=Tense.PAST,
                    polarity=Polarity.NEGATIVE, time="yesterday"),
            "昨日公園は静かではなかった。",
        ),
        (
            Meaning(pred_adj="quiet", topic="park", mood=Mood.INTERROGATIVE,
                    politeness=Politeness.POLITE),
            "公園は静かですか。",
        ),
        (
            Meaning(verb="sing", object="song", partner="friend"),
            "友達と歌を歌う。",
        ),
        (
            Meaning(verb="ride", goal="train", time="tomorrow"),
            "明日電車に乗る。",
        ),
        (
            Meaning(verb="keep_pet", object="dog", location="home"),
            "家で犬を飼う。",
        ),
        (
            Meaning(pred_adj="famous", topic=Unknown(katakana="スミス")),
            "スミスは有名だ。",
        ),
    ],
)
def test_realizer_v02_expectations(meaning: Meaning, expected: str) -> None:
    assert realize(encode(meaning)) == expected


# --- parser rejection of malformed v0.2 input --------------------------


@pytest.mark.parametrize(
    "tokens",
    [
        # predicative sentence without topic
        ["@decl", "@plain", "@nonpast", "@pos", "@pred", "a:tasty", "@end"],
        # topic in a verb sentence
        ["@decl", "@plain", "@nonpast", "@pos", "@topic", "n:ramen",
         "@v", "v:eat", "@end"],
        # predicative sentence with an object slot
        ["@decl", "@plain", "@nonpast", "@pos", "@topic", "n:ramen",
         "@obj", "n:coffee", "@pred", "a:tasty", "@end"],
        # predicative sentence with an adverb
        ["@decl", "@plain", "@nonpast", "@pos", "@topic", "n:ramen",
         "@adv", "adv:soon", "@pred", "a:tasty", "@end"],
        # modifier on the time slot
        ["@decl", "@plain", "@nonpast", "@pos", "@time", "a:tasty",
         "time:yesterday", "@v", "v:go", "@end"],
        # counter on a non-object slot
        ["@decl", "@plain", "@nonpast", "@pos", "@loc", "n:park",
         "num:2", "c:cup", "@v", "v:walk", "@end"],
        # counter number without a counter word
        ["@decl", "@plain", "@nonpast", "@pos", "@obj", "n:coffee",
         "num:2", "@v", "v:drink", "@end"],
        # counter number out of range
        ["@decl", "@plain", "@nonpast", "@pos", "@obj", "n:coffee",
         "num:0", "c:cup", "@v", "v:drink", "@end"],
        ["@decl", "@plain", "@nonpast", "@pos", "@obj", "n:coffee",
         "num:11", "c:cup", "@v", "v:drink", "@end"],
        # modifier after the filler
        ["@decl", "@plain", "@nonpast", "@pos", "@obj", "n:ramen",
         "a:tasty", "@v", "v:eat", "@end"],
        # empty adjective key
        ["@decl", "@plain", "@nonpast", "@pos", "@obj", "a:",
         "n:ramen", "@v", "v:eat", "@end"],
        # time slot after the topic
        ["@decl", "@plain", "@nonpast", "@pos", "@topic", "n:ramen",
         "@time", "time:yesterday", "@pred", "a:tasty", "@end"],
        # adverb after @v
        ["@decl", "@plain", "@nonpast", "@pos", "@v", "v:go",
         "@adv", "adv:soon", "@end"],
    ],
)
def test_parser_rejects_malformed_v02(tokens: list[str]) -> None:
    with pytest.raises(ValueError):
        parse(tokens)


# --- encoder rejection of unknown keys ---------------------------------


@pytest.mark.parametrize(
    "meaning",
    [
        Meaning(verb="eat", object="ramen", object_adj="nonexistent"),
        Meaning(verb="go", adverb="nonexistent"),
        Meaning(verb="drink", object="coffee", object_count=2, object_counter="nonexistent"),
        Meaning(pred_adj="nonexistent", topic="ramen"),
    ],
)
def test_encoder_rejects_unknown_v02_keys(meaning: Meaning) -> None:
    with pytest.raises(ValueError):
        encode(meaning)


# --- schema validations -------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"verb": "eat", "pred_adj": "tasty", "topic": "ramen"},  # both set
        {},  # neither set
        {"pred_adj": "tasty"},  # predicative without topic
        {"pred_adj": "tasty", "topic": "ramen", "object": "coffee"},  # slot in pred
        {"pred_adj": "tasty", "topic": "ramen", "adverb": "soon"},  # adverb in pred
        {"verb": "eat", "topic": "ramen"},  # topic in verb sentence
        {"verb": "drink", "object": "coffee", "object_count": 2},  # count w/o counter
        {"verb": "drink", "object_count": 2, "object_counter": "cup"},  # counter w/o object
        {"verb": "drink", "object": "coffee", "object_count": 0, "object_counter": "cup"},
        {"verb": "drink", "object": "coffee", "object_count": 11, "object_counter": "cup"},
    ],
)
def test_schema_rejects_invalid_combinations(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        Meaning(**kwargs)
