"""Parameter counting against the 1M budget (design doc section 2).

CLI: uv run python -m m1_japanese_lm.model.params [--vocab-size N] [--no-iteration-conditioning] [--wsp-markers] [--wsp-iteration-schedule]

WSP fixed weights add zero new parameters (they freeze values inside the
existing tied embedding and iter_embed), but the accounting reports them
explicitly: total / trainable / frozen, plus the WSP-fixed embedding rows.
The budget is 1M total, not 1M trainable.
"""

from __future__ import annotations

import argparse

from .config import ModelConfig
from .looped import LoopedTransformer
from .wsp import MARKER_TOKENS

PARAM_BUDGET = 1_000_000


def parameter_breakdown(model: LoopedTransformer) -> dict[str, int]:
    """Count parameters grouped by top-level module."""
    breakdown: dict[str, int] = {}
    for name, param in model.named_parameters():
        group = name.split(".")[0]
        breakdown[group] = breakdown.get(group, 0) + param.numel()
    return breakdown


def count_parameters(model: LoopedTransformer) -> int:
    return sum(p.numel() for p in model.parameters())


def wsp_accounting(model: LoopedTransformer) -> dict[str, int]:
    """Trainable / frozen / WSP-fixed value counts (WSP adds 0 new params)."""
    total = count_parameters(model)
    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    frozen_params = total - trainable
    wsp_fixed_rows = 0
    if model.config.wsp_markers:
        # Marker rows are values inside the existing embedding budget.
        wsp_fixed_rows = len(MARKER_TOKENS) * model.config.hidden_size
    return {
        "total": total,
        "trainable": trainable,
        "frozen_params": frozen_params,
        "wsp_fixed_embedding_values": wsp_fixed_rows,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--no-iteration-conditioning", action="store_true")
    parser.add_argument("--wsp-markers", action="store_true")
    parser.add_argument("--wsp-iteration-schedule", action="store_true")
    args = parser.parse_args(argv)

    config = ModelConfig(
        vocab_size=args.vocab_size,
        iterations=args.iterations,
        iteration_conditioning=not args.no_iteration_conditioning,
        wsp_markers=args.wsp_markers,
        wsp_iteration_schedule=args.wsp_iteration_schedule,
    )
    model = LoopedTransformer(config)
    breakdown = parameter_breakdown(model)
    total = count_parameters(model)
    accounting = wsp_accounting(model)

    print(f"config: {config}")
    print(f"unique layers: {config.num_unique_layers}, "
          f"computed layers per pass: {config.num_computed_layers}")
    for group, count in sorted(breakdown.items()):
        print(f"  {group:15s} {count:>10,d}")
    print(f"  {'TOTAL':15s} {total:>10,d}  (budget {PARAM_BUDGET:,}, "
          f"headroom {PARAM_BUDGET - total:,})")
    print(f"  trainable: {accounting['trainable']:,}  "
          f"frozen params: {accounting['frozen_params']:,}  "
          f"WSP-fixed embedding values: "
          f"{accounting['wsp_fixed_embedding_values']:,} "
          f"(inside the total, not additional)")
    if total > PARAM_BUDGET:
        raise SystemExit("OVER BUDGET")


if __name__ == "__main__":
    main()
