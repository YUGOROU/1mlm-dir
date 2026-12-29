"""Tests for Track B2 frequency measurement and weighted sampling."""

from __future__ import annotations

import json

import pytest

from m1_japanese_lm.data.frequency import (
    LexiconWeights,
    count_frequencies,
    main as frequency_main,
    measure_corpus,
)
from m1_japanese_lm.data.generate import main as generate_main
from m1_japanese_lm.data.sampler import MeaningSampler, SamplerConfig


def test_count_frequencies_basic() -> None:
    texts = [
        "昨日コーヒーを飲んだ。",
        "今日コーヒーを飲む。",
        "明日駅に行く。",
    ]
    verb, noun, time, total = count_frequencies(texts)
    assert verb == {"drink": 2, "go": 1}
    assert noun == {"coffee": 2, "station": 1}
    assert time == {"yesterday": 1, "today": 1, "tomorrow": 1}
    assert total > 0


def test_count_all_conjugations_map_to_dictionary_form() -> None:
    texts = ["コーヒーを飲む。", "コーヒーを飲んだ。", "コーヒーを飲まない。", "コーヒーを飲みます。"]
    verb, _, _, _ = count_frequencies(texts)
    assert verb == {"drink": 4}


def test_count_suru_and_compounds() -> None:
    texts = [
        "図書館で勉強します。",  # study (サ変 compound)
        "料理した。",  # cook (サ変 compound)
        "しました。",  # do (standalone する)
        "宿題をする。",  # do (を intervenes)
        "連絡する。",  # out-of-lexicon サ変 compound: counts as nothing
    ]
    verb, _, _, _ = count_frequencies(texts)
    assert verb == {"study": 1, "cook": 1, "do": 2}


def test_count_kuru_alias() -> None:
    # sudachi normalizes both くる and 来る to 来る; the lexicon alias
    # maps it back to the "come" key.
    verb, _, _, _ = count_frequencies(["明日くる。", "明日来る。", "来なかった。"])
    assert verb == {"come": 3}


def test_token_based_counting_avoids_substring_noise() -> None:
    # 本 must not be counted from 日本, and した must not be double
    # counted from inside ました.
    verb, noun, _, _ = count_frequencies(["日本では水を買う。", "しました。"])
    assert noun == {"water": 1}
    assert "book" not in noun
    assert verb == {"buy": 1, "do": 1}


def test_weights_roundtrip() -> None:
    weights = LexiconWeights(verb={"drink": 3.0}, noun={"coffee": 2.0}, floor=0.5)
    assert LexiconWeights.from_dict(weights.to_dict()) == weights
    assert weights.weight("verb", "drink") == 3.0
    assert weights.weight("verb", "eat") == 0.5  # floor fallback


def test_weighted_sampler_follows_weights() -> None:
    weights = LexiconWeights(verb={"drink": 1000.0}, floor=0.001)
    sampler = MeaningSampler(SamplerConfig(p_pred=0.0), seed=0, weights=weights)
    verbs = [sampler.sample().verb for _ in range(200)]
    assert verbs.count("drink") / len(verbs) > 0.9


def test_weighted_sampler_deterministic() -> None:
    weights = LexiconWeights(verb={"drink": 5.0, "eat": 1.0}, floor=0.1)
    a = MeaningSampler(SamplerConfig(), seed=4, weights=weights)
    b = MeaningSampler(SamplerConfig(), seed=4, weights=weights)
    assert [a.sample() for _ in range(50)] == [b.sample() for _ in range(50)]


def test_unweighted_sampler_unchanged() -> None:
    a = MeaningSampler(SamplerConfig(), seed=42)
    b = MeaningSampler(SamplerConfig(), seed=42)
    assert [a.sample() for _ in range(50)] == [b.sample() for _ in range(50)]


def test_measure_corpus_payload() -> None:
    payload = measure_corpus(["昨日コーヒーを飲んだ。"], source="test")
    assert payload["weights"]["verb"] == {"drink": 1.0}
    assert payload["weights"]["time"] == {"yesterday": 1.0}
    assert payload["meta"]["source"] == "test"
    assert payload["meta"]["morphemes"] > 0


def test_frequency_cli_then_generate_with_weights(tmp_path) -> None:
    source = tmp_path / "corpus.txt"
    source.write_text(
        "昨日コーヒーを飲んだ。\n今日コーヒーを飲む。\n明日駅に行く。\n",
        encoding="utf-8",
    )
    weights_path = tmp_path / "weights.json"
    frequency_main([
        "--input", str(source), "--out", str(weights_path),
    ])
    payload = json.loads(weights_path.read_text(encoding="utf-8"))
    assert payload["weights"]["verb"] == {"drink": 2.0, "go": 1.0}
    assert payload["meta"]["documents"] == 3

    out = tmp_path / "gen"
    generate_main([
        "--out-dir", str(out), "--train", "100", "--valid", "0", "--test", "0",
        "--seed", "0", "--weights", str(weights_path),
    ])
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["weights"]["source"] == str(weights_path)
    # drink has 2/3 of the verb weight mass (plus floor), so it must
    # dominate the generated sample.
    lines = (out / "train.jsonl").read_text(encoding="utf-8").splitlines()
    verbs = [json.loads(line)["meaning"]["verb"] for line in lines]
    assert verbs.count("drink") > verbs.count("go")
