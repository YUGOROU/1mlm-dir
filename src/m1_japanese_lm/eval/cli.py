"""Evaluation CLI (independent of training).

Usage:
    uv run python -m m1_japanese_lm.eval \
        --ckpt data/phaseB-smoke/ckpt/checkpoint.pt \
        --data data/phaseB-smoke/valid.jsonl \
        --out data/eval-smoke \
        --generate 128 --prefix-samples 64

    # with LLM-as-a-judge (requires MISTRAL_API_KEY):
    uv run python -m m1_japanese_lm.eval ... \
        --judge-model mistral-small-latest --judge-samples 16

Outputs report.json (full detail) and summary.md (top-line numbers) to
--out. The report records the checkpoint, config, seed, generation
settings, and (when used) the judge model, endpoint, temperature and
full system prompt, so any evaluation is reproducible.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from ..lang.vocabulary import ID_TO_TOKEN, TOKEN_TO_ID, VOCAB_SIZE
from ..train.pretrain import resolve_device
from .generate import generate_token_ids, load_checkpoint
from .judge import DEFAULT_ENDPOINT, JudgeSettings, evaluate_with_fallback
from .metrics import score_continuation, score_sequences, summarize_continuations

#: Prefix cuts never go below this position, so the four feature tokens
#: (mood/politeness/tense/polarity) always stay inside the prefix and
#: tense-time coherence is genuinely tested across the boundary.
MIN_PREFIX_LEN = 4


def _load_token_sequences(path: Path) -> list[list[str]]:
    sequences: list[list[str]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                sequences.append(json.loads(line)["tokens"])
    return sequences


def _run_prefix_eval(
    model,
    sequences: list[list[str]],
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    device: torch.device,
    rng: random.Random,
) -> dict:
    """Prefix-continuation eval over the given token sequences."""
    results = []
    for _ in range(num_samples):
        tokens = rng.choice(sequences)
        cut = rng.randint(MIN_PREFIX_LEN, len(tokens) - 2)
        prefix = tokens[:cut]
        prefix_ids = [TOKEN_TO_ID[t] for t in prefix]
        full = generate_token_ids(
            model, [prefix_ids], max_new_tokens, temperature, device
        )[0]
        continuation = [ID_TO_TOKEN[i] for i in full[len(prefix_ids):]]
        results.append({"prefix": prefix, **score_continuation(prefix, continuation)})
    return summarize_continuations(results)


def render_summary(report: dict) -> str:
    """Render the top-line numbers of a report as Markdown."""
    lines = [
        "# Evaluation summary",
        "",
        f"- checkpoint: `{report['checkpoint']}` (step {report['checkpoint_step']})",
        f"- seed: {report['seed']}, device: {report['device']}",
        f"- generation: temperature {report['generation']['temperature']}, "
        f"max_new_tokens {report['generation']['max_new_tokens']}",
        "",
        "## Unconditional generation",
    ]
    u = report["unconditional"]
    lines += [
        f"- samples: {u['num_samples']}",
        f"- valid (parse) rate: {u['valid_rate']:.3f}",
        f"- realizable rate: {u['realizable_rate']:.3f}",
        f"- constraint-clean rate: {u['clean_rate']:.3f}",
    ]
    cv = u["constraint_violations"]
    lines.append(
        f"- constraint violations: {cv['total']} total "
        f"({cv['per_valid_sample']:.3f} per valid sample)"
    )
    for name, count in sorted(cv["by_constraint"].items()):
        lines.append(f"  - {name}: {count}")
    for d in u["distinct"]:
        lines.append(
            f"- distinct-{d['n']}: {d['unique']}/{d['total']} ({d['ratio']:.3f})"
        )
    examples = [s for s in u["samples"] if s["status"] == "valid"][:5]
    if examples:
        lines.append("")
        lines.append("### Examples")
        for s in examples:
            viols = f"  (violations: {', '.join(s['violations'])})" if s["violations"] else ""
            lines.append(f"- {s['japanese']}{viols}")
    if "prefix_continuation" in report:
        p = report["prefix_continuation"]
        lines += [
            "",
            "## Prefix continuation (train distribution)",
            f"- samples: {p['num_samples']}",
            f"- clean rate: {p['clean_rate']:.3f}",
            f"- status counts: {p['status_counts']}",
        ]
        for name, count in sorted(p["constraint_violations"].items()):
            lines.append(f"  - {name}: {count}")
    if "prefix_continuation_holdout" in report:
        p = report["prefix_continuation_holdout"]
        lines += [
            "",
            "## Prefix continuation (held-out unseen compositions)",
            f"- samples: {p['num_samples']}",
            f"- clean rate: {p['clean_rate']:.3f}",
            f"- status counts: {p['status_counts']}",
        ]
        for name, count in sorted(p["constraint_violations"].items()):
            lines.append(f"  - {name}: {count}")
        if "prefix_continuation" in report:
            train_rate = report["prefix_continuation"]["clean_rate"]
            lines.append(
                f"- generalization gap (train - holdout clean rate): "
                f"{train_rate - p['clean_rate']:+.3f}"
            )
    if "judge" in report:
        j = report["judge"]
        model_line = f"- model: {j['model']} (temperature {j['temperature']}"
        if j.get("reasoning_effort"):
            model_line += f", reasoning_effort {j['reasoning_effort']}"
        model_line += ")"
        if j.get("fallback_used"):
            model_line += f"  [fallback; requested {j['requested_model']}]"
        lines += [
            "",
            "## LLM-as-a-judge",
            model_line,
            f"- endpoint: {j['endpoint']}",
            f"- samples: {j['num_samples']}, success rate: {j['success_rate']:.3f}",
        ]
        for attempt in j.get("attempts", []):
            line = (
                f"  - attempt: {attempt['model']} "
                f"(reasoning_effort={attempt['reasoning_effort']}): "
                f"success {attempt['success_rate']:.3f}"
            )
            if attempt["first_error"] and attempt["success_rate"] == 0.0:
                line += f" — {attempt['first_error'][:150]}"
            lines.append(line)
        for criterion, mean in j["means"].items():
            rendered = "n/a" if mean is None else f"{mean:.2f}"
            lines.append(f"- mean {criterion}: {rendered}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True,
                        help="checkpoint.pt from train.pretrain")
    parser.add_argument("--data", type=Path, default=None,
                        help="JSONL with a tokens field (prefix-continuation eval)")
    parser.add_argument("--holdout-data", type=Path, default=None,
                        help="JSONL of held-out unseen-composition records "
                             "(prefix-continuation generalization eval)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generate", type=int, default=128,
                        help="unconditional generations to score")
    parser.add_argument("--prefix-samples", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--prefix-max-new-tokens", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--judge-model", default=None,
                        help="enable LLM-as-a-judge with this model")
    parser.add_argument("--judge-samples", type=int, default=16)
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--judge-endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--judge-reasoning-effort", default=None,
                        help="reasoning_effort passthrough (e.g. low)")
    parser.add_argument("--judge-fallback-model", default=None,
                        help="retry with this model if every primary sample fails")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = resolve_device(args.device)

    model, config, ckpt = load_checkpoint(args.ckpt, device)
    if config.vocab_size != VOCAB_SIZE:
        parser.error(
            f"checkpoint vocab_size={config.vocab_size} != artificial-language "
            f"vocab {VOCAB_SIZE}; token-level eval requires the full v0.1 vocabulary"
        )

    report: dict = {
        "eval_version": "0.1",
        "checkpoint": str(args.ckpt),
        "checkpoint_step": ckpt.get("step"),
        "config": config.to_dict(),
        "seed": args.seed,
        "device": str(device),
        "generation": {
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
        },
    }

    # 1. Unconditional generation from @decl.
    start_id = TOKEN_TO_ID["@decl"]
    full_ids = generate_token_ids(
        model, [[start_id]] * args.generate,
        args.max_new_tokens, args.temperature, device,
    )
    sequences = [[ID_TO_TOKEN[i] for i in row] for row in full_ids]
    report["unconditional"] = score_sequences(sequences)

    # 2. Prefix continuation on held-out sequences.
    if args.data is not None and args.prefix_samples > 0:
        report["prefix_continuation"] = _run_prefix_eval(
            model, _load_token_sequences(args.data), args.prefix_samples,
            args.prefix_max_new_tokens, args.temperature, device,
            random.Random(args.seed),
        )
    if args.holdout_data is not None and args.prefix_samples > 0:
        report["prefix_continuation_holdout"] = _run_prefix_eval(
            model, _load_token_sequences(args.holdout_data), args.prefix_samples,
            args.prefix_max_new_tokens, args.temperature, device,
            random.Random(args.seed + 2),
        )

    # 3. LLM-as-a-judge on realizable generations.
    if args.judge_model is not None:
        candidates = [
            s for s in report["unconditional"]["samples"]
            if s["status"] == "valid" and s.get("japanese")
        ]
        rng = random.Random(args.seed + 1)
        rng.shuffle(candidates)
        chosen = candidates[: args.judge_samples]
        report["judge"] = evaluate_with_fallback(
            [(s["tokens"], s["japanese"]) for s in chosen],
            JudgeSettings(
                model=args.judge_model,
                endpoint=args.judge_endpoint,
                temperature=args.judge_temperature,
                reasoning_effort=args.judge_reasoning_effort,
            ),
            fallback_model=args.judge_fallback_model,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = render_summary(report)
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
