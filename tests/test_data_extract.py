"""Tests for Track B1 reverse-realizer extraction."""

from __future__ import annotations

import json

import pytest

from m1_japanese_lm.data.extract import (
    _verb_form_index,
    extract_lines,
    extract_sentence,
    main,
)
from m1_japanese_lm.data.records import make_record, meaning_from_dict
from m1_japanese_lm.data.sampler import MeaningSampler, SamplerConfig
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


def test_extract_roundtrip_on_sampled_meanings() -> None:
    """Every sampler-generated meaning must be recovered exactly from its
    realized sentence (the core losslessness property of B1).

    The extractor covers the v0.1 sentence structures; v0.2 constructs
    (attributive adjectives, adverbs, counters, predicative sentences)
    are disabled here. Extending extraction to v0.2 is an open item for
    corpus re-measurement.
    """
    sampler = MeaningSampler(
        SamplerConfig(p_pred=0.0, p_adj=0.0, p_adverb=0.0, p_counter=0.0),
        seed=123,
    )
    for _ in range(500):
        meaning = sampler.sample()
        sentence = realize(encode(meaning))
        assert extract_sentence(sentence) == meaning


def test_extract_unknown_word() -> None:
    meaning = extract_sentence("スミスと会います。")
    assert meaning == Meaning(
        verb="meet", politeness=Politeness.POLITE, partner=Unknown("スミス")
    )


def test_extract_unknown_word_question() -> None:
    meaning = extract_sentence("チーズケーキを買うか。")
    assert meaning == Meaning(
        verb="buy", mood=Mood.INTERROGATIVE, object=Unknown("チーズケーキ")
    )


def test_extract_canonicalizes_lexicon_surface() -> None:
    # A surface that matches a lexicon entry extracts as the lexicon key,
    # not as an Unknown word (documented canonicalization).
    meaning = extract_sentence("コーヒーを飲む。")
    assert meaning == Meaning(verb="drink", object="coffee")
    assert not isinstance(meaning.object, Unknown)


def test_extract_full_slot_sentence() -> None:
    meaning = extract_sentence("明日カフェで友達と紅茶を飲みます。")
    assert meaning == Meaning(
        verb="drink",
        politeness=Politeness.POLITE,
        time="tomorrow",
        location="cafe",
        partner="friend",
        object="tea",
    )


def test_verb_form_index_has_no_collisions() -> None:
    # Current lexicon state: every conjugated surface form is unambiguous.
    # If a future lexicon entry introduces a collision, extraction rejects
    # those sentences and this test must be revisited.
    index = _verb_form_index()
    collisions = {f: p for f, p in index.items() if len(set(map(tuple, p))) > 1}
    assert collisions == {}


@pytest.mark.parametrize(
    "sentence",
    [
        "昨日はコーヒーを飲みませんでした。",  # topic-は is out of grammar
        "友達と駅に行く。",  # non-canonical slot order
        "コーヒーを友達と飲む。",  # non-canonical slot order
        "美味しいコーヒーを飲む。",  # adjective
        "コーヒーを飲む",  # no sentence-final punctuation
        "一昨日コーヒーを飲んだ。",  # time word outside the lexicon
        "田中と会う。",  # kanji spelling of an unknown word
        "勉強をした。",  # noun outside the lexicon
        "。",  # empty body
        "",  # empty
        "こんにちは。",  # greeting, out of domain
        "コーヒーを飲みます。余計な文。",  # trailing text
    ],
)
def test_extract_rejects_out_of_grammar(sentence: str) -> None:
    assert extract_sentence(sentence) is None


def test_extract_lines_stats_and_dedup() -> None:
    lines = [
        "コーヒーを飲む。",
        "コーヒーを飲む。",  # duplicate
        "昨日コーヒーを飲みませんでした。",
        "昨日はコーヒーを飲みませんでした。",  # rejected (topic-は)
        "スミスと会います。",
        "",
    ]
    meanings, stats = extract_lines(lines)
    assert stats["total"] == 5
    assert stats["extracted"] == 4
    assert stats["rejected"] == 1
    assert stats["unique"] == 3
    assert stats["with_unknown_word"] == 1
    assert len(meanings) == 3


def test_cli(tmp_path) -> None:
    source = tmp_path / "sentences.txt"
    source.write_text(
        "コーヒーを飲む。\n昨日はコーヒーを飲みませんでした。\n駅に行った。\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    main(["--input", str(source), "--out-dir", str(out)])
    records = [
        json.loads(line)
        for line in (out / "extracted.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 2
    for record in records:
        assert set(record) == {"meaning", "tokens", "token_ids", "japanese"}
        # Records satisfy the same invariant as generated data.
        assert record["japanese"] == realize(encode(meaning_from_dict(record["meaning"])))
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["total"] == 3
    assert stats["extracted"] == 2
    assert stats["rejected"] == 1


def test_cli_jsonl_input(tmp_path) -> None:
    source = tmp_path / "sentences.jsonl"
    source.write_text(
        json.dumps({"text": "コーヒーを飲む。"}) + "\n"
        + json.dumps({"text": "明日きます。"}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    main([
        "--input", str(source), "--input-format", "jsonl",
        "--out-dir", str(out),
    ])
    lines = (out / "extracted.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
