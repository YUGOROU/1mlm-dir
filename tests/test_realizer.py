"""Curated realization tests: tokens -> Japanese, dictionary + rules only."""

from __future__ import annotations

import pytest

from m1_japanese_lm.lang import (
    Meaning,
    Mood,
    Polarity,
    Politeness,
    Tense,
    Unknown,
    encode,
    realize,
)

CASES = [
    # The design doc's running example (section 3). v0.1 has no topic-は
    # token, so the time adverb attaches directly.
    (
        Meaning(
            verb="drink",
            politeness=Politeness.POLITE,
            tense=Tense.PAST,
            polarity=Polarity.NEGATIVE,
            time="yesterday",
            object="coffee",
        ),
        "昨日コーヒーを飲みませんでした。",
    ),
    (Meaning(verb="drink", object="coffee"), "コーヒーを飲む。"),
    (
        Meaning(verb="drink", object="coffee", politeness=Politeness.POLITE),
        "コーヒーを飲みます。",
    ),
    (
        Meaning(
            verb="drink",
            object="coffee",
            mood=Mood.INTERROGATIVE,
            politeness=Politeness.POLITE,
        ),
        "コーヒーを飲みますか。",
    ),
    (
        Meaning(
            verb="drink",
            politeness=Politeness.POLITE,
            time="tomorrow",
            location="cafe",
            partner="friend",
            object="tea",
        ),
        "明日カフェで友達と紅茶を飲みます。",
    ),
    (
        Meaning(
            verb="eat",
            tense=Tense.PAST,
            polarity=Polarity.NEGATIVE,
            time="tonight",
            object="ramen",
        ),
        "今晩ラーメンを食べなかった。",
    ),
    (
        Meaning(verb="study", location="library", politeness=Politeness.POLITE),
        "図書館で勉強します。",
    ),
    (
        Meaning(verb="come", time="tomorrow", politeness=Politeness.POLITE),
        "明日きます。",
    ),
    # Destination takes に via the @goal slot; action location takes で.
    (
        Meaning(verb="go", goal="station", tense=Tense.PAST),
        "駅に行った。",
    ),
    (
        Meaning(verb="return", goal="home", time="today", politeness=Politeness.POLITE),
        "今日家に帰ります。",
    ),
    (
        Meaning(verb="meet", partner=Unknown("スミス"), politeness=Politeness.POLITE),
        "スミスと会います。",
    ),
    (
        Meaning(
            verb="buy",
            object=Unknown("チーズケーキ"),
            location="shop",
            mood=Mood.INTERROGATIVE,
        ),
        "店でチーズケーキを買うか。",
    ),
    (
        Meaning(verb="rest", time="weekend", politeness=Politeness.POLITE),
        "週末休みます。",
    ),
]


@pytest.mark.parametrize("meaning,expected", CASES)
def test_realize(meaning: Meaning, expected: str) -> None:
    assert realize(encode(meaning)) == expected


def test_realize_rejects_malformed_tokens() -> None:
    with pytest.raises(ValueError):
        realize(["@decl", "@plain"])
