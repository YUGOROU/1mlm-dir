"""Table-driven tests for the explicit conjugation rules."""

from __future__ import annotations

import itertools

import pytest

from m1_japanese_lm.lang.conjugator import conjugate
from m1_japanese_lm.lang.lexicon import VERBS
from m1_japanese_lm.lang.schema import Polarity, Politeness, Tense

# (verb key, plain/nonpast/pos, plain/nonpast/neg, plain/past/pos,
#  plain/past/neg, polite/nonpast/pos, polite/nonpast/neg,
#  polite/past/pos, polite/past/neg)
CASES = [
    ("drink", "飲む", "飲まない", "飲んだ", "飲まなかった",
     "飲みます", "飲みません", "飲みました", "飲みませんでした"),
    ("eat", "食べる", "食べない", "食べた", "食べなかった",
     "食べます", "食べません", "食べました", "食べませんでした"),
    ("go", "行く", "行かない", "行った", "行かなかった",
     "行きます", "行きません", "行きました", "行きませんでした"),
    ("come", "くる", "こない", "きた", "こなかった",
     "きます", "きません", "きました", "きませんでした"),
    ("do", "する", "しない", "した", "しなかった",
     "します", "しません", "しました", "しませんでした"),
    ("study", "勉強する", "勉強しない", "勉強した", "勉強しなかった",
     "勉強します", "勉強しません", "勉強しました", "勉強しませんでした"),
    ("buy", "買う", "買わない", "買った", "買わなかった",
     "買います", "買いません", "買いました", "買いませんでした"),
    ("speak", "話す", "話さない", "話した", "話さなかった",
     "話します", "話しません", "話しました", "話しませんでした"),
    ("wait", "待つ", "待たない", "待った", "待たなかった",
     "待ちます", "待ちません", "待ちました", "待ちませんでした"),
    ("play", "遊ぶ", "遊ばない", "遊んだ", "遊ばなかった",
     "遊びます", "遊びません", "遊びました", "遊びませんでした"),
    ("hear", "聞く", "聞かない", "聞いた", "聞かなかった",
     "聞きます", "聞きません", "聞きました", "聞きませんでした"),
    ("make", "作る", "作らない", "作った", "作らなかった",
     "作ります", "作りません", "作りました", "作りませんでした"),
    ("return", "帰る", "帰らない", "帰った", "帰らなかった",
     "帰ります", "帰りません", "帰りました", "帰りませんでした"),
    ("sleep", "寝る", "寝ない", "寝た", "寝なかった",
     "寝ます", "寝ません", "寝ました", "寝ませんでした"),
]

_FEATURE_COMBOS = list(itertools.product(Tense, Polarity, Politeness))


@pytest.mark.parametrize("case", CASES)
def test_conjugation_table(case: tuple[str, ...]) -> None:
    key, *expected = case
    order = [
        (Tense.NONPAST, Polarity.AFFIRMATIVE, Politeness.PLAIN),
        (Tense.NONPAST, Polarity.NEGATIVE, Politeness.PLAIN),
        (Tense.PAST, Polarity.AFFIRMATIVE, Politeness.PLAIN),
        (Tense.PAST, Polarity.NEGATIVE, Politeness.PLAIN),
        (Tense.NONPAST, Polarity.AFFIRMATIVE, Politeness.POLITE),
        (Tense.NONPAST, Polarity.NEGATIVE, Politeness.POLITE),
        (Tense.PAST, Polarity.AFFIRMATIVE, Politeness.POLITE),
        (Tense.PAST, Polarity.NEGATIVE, Politeness.POLITE),
    ]
    actual = [
        conjugate(key, tense, polarity, politeness)
        for tense, polarity, politeness in order
    ]
    assert actual == expected


def test_every_lexicon_verb_conjugates_all_combinations() -> None:
    for entry in VERBS:
        for tense, polarity, politeness in _FEATURE_COMBOS:
            form = conjugate(entry.key, tense, polarity, politeness)
            assert form, f"{entry.key} produced an empty form"


def test_unknown_verb_key_raises() -> None:
    with pytest.raises(ValueError):
        conjugate("nonexistent", Tense.NONPAST, Polarity.AFFIRMATIVE, Politeness.PLAIN)
