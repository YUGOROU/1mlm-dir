"""End-to-end test for the evaluation CLI on a tiny random checkpoint."""

from __future__ import annotations

import json

from m1_japanese_lm.data.sampler import MeaningSampler
from m1_japanese_lm.eval.cli import main as eval_main
from m1_japanese_lm.eval.cli import render_summary
from m1_japanese_lm.lang.encoder import encode
from m1_japanese_lm.lang.vocabulary import TOKEN_TO_ID, VOCAB_SIZE
from m1_japanese_lm.train.pretrain import main as train_main


def _write_valid(path, n: int = 8) -> None:
    sampler = MeaningSampler(seed=0)
    with path.open("w", encoding="utf-8") as f:
        for _ in range(n):
            tokens = encode(sampler.sample())
            record = {
                "tokens": tokens,
                "token_ids": [TOKEN_TO_ID[t] for t in tokens],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def test_eval_cli_end_to_end(tmp_path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    train_main([
        "--random-tokens", "2000", "--vocab-size", str(VOCAB_SIZE),
        "--hidden-size", "32", "--intermediate-size", "64",
        "--steps", "2", "--batch-size", "4", "--seq-len", "8",
        "--device", "cpu", "--log-every", "1",
        "--out", str(ckpt_dir), "--generate", "0",
    ])
    data = tmp_path / "valid.jsonl"
    _write_valid(data)
    out = tmp_path / "eval"
    eval_main([
        "--ckpt", str(ckpt_dir / "checkpoint.pt"),
        "--data", str(data),
        "--out", str(out),
        "--generate", "4",
        "--prefix-samples", "3",
        "--max-new-tokens", "12",
        "--prefix-max-new-tokens", "8",
        "--device", "cpu",
        "--seed", "0",
    ])

    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["eval_version"] == "0.1"
    assert report["unconditional"]["num_samples"] == 4
    assert report["prefix_continuation"]["num_samples"] == 3
    assert report["config"]["vocab_size"] == VOCAB_SIZE
    assert "judge" not in report
    # every prefix keeps the four feature tokens inside the prefix
    for sample in report["prefix_continuation"]["samples"]:
        assert len(sample["prefix"]) >= 4

    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "Unconditional generation" in summary
    assert "Prefix continuation" in summary


def test_render_summary_with_judge_section() -> None:
    report = {
        "checkpoint": "ckpt.pt",
        "checkpoint_step": 10,
        "seed": 0,
        "device": "cpu",
        "generation": {"temperature": 1.0, "max_new_tokens": 40},
        "unconditional": {
            "num_samples": 1,
            "valid_rate": 1.0,
            "realizable_rate": 1.0,
            "clean_rate": 1.0,
            "constraint_violations": {
                "total": 0,
                "by_constraint": {},
                "per_valid_sample": 0.0,
            },
            "distinct": [{"n": 1, "unique": 2, "total": 2, "ratio": 1.0}],
            "samples": [
                {"status": "valid", "tokens": ["@decl"], "japanese": "行く。", "violations": []}
            ],
        },
        "judge": {
            "model": "m",
            "endpoint": "https://example.com",
            "temperature": 0.0,
            "num_samples": 1,
            "success_rate": 1.0,
            "means": {"naturalness": 4.0, "meaning_correspondence": None,
                      "domain_appropriateness": 3.0},
        },
    }
    summary = render_summary(report)
    assert "LLM-as-a-judge" in summary
    assert "mean naturalness: 4.00" in summary
    assert "mean meaning_correspondence: n/a" in summary


def test_eval_cli_with_holdout_data(tmp_path) -> None:
    from m1_japanese_lm.data.holdout import HoldoutSplit
    from m1_japanese_lm.data.sampler import MeaningSampler
    from m1_japanese_lm.lang.schema import Meaning

    ckpt_dir = tmp_path / "ckpt"
    train_main([
        "--random-tokens", "2000", "--vocab-size", str(VOCAB_SIZE),
        "--hidden-size", "32", "--intermediate-size", "64",
        "--steps", "2", "--batch-size", "4", "--seq-len", "8",
        "--device", "cpu", "--log-every", "1",
        "--out", str(ckpt_dir), "--generate", "0",
    ])

    split = HoldoutSplit.create(fraction=0.5, seed=0)
    sampler = MeaningSampler(seed=5)
    train_records, holdout_records = [], []
    while len(train_records) < 6 or len(holdout_records) < 6:
        meaning = sampler.sample()
        record = {"tokens": encode(meaning)}
        if split.is_held_out(meaning):
            if len(holdout_records) < 6:
                holdout_records.append(record)
        elif len(train_records) < 6:
            train_records.append(record)

    def _write(path, records):
        path.write_text(
            "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
        )

    data = tmp_path / "valid.jsonl"
    holdout_data = tmp_path / "holdout.jsonl"
    _write(data, train_records)
    _write(holdout_data, holdout_records)

    out = tmp_path / "eval"
    eval_main([
        "--ckpt", str(ckpt_dir / "checkpoint.pt"),
        "--data", str(data),
        "--holdout-data", str(holdout_data),
        "--out", str(out),
        "--generate", "2", "--prefix-samples", "3",
        "--max-new-tokens", "12", "--prefix-max-new-tokens", "8",
        "--device", "cpu", "--seed", "0",
    ])
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["prefix_continuation"]["num_samples"] == 3
    assert report["prefix_continuation_holdout"]["num_samples"] == 3
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "held-out unseen compositions" in summary
    assert "generalization gap" in summary
