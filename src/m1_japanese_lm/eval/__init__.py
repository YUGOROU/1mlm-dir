"""Evaluation infrastructure (experimental eval CLI groundwork).

Exports the model-free scoring components. The CLI lives in
`m1_japanese_lm.eval.cli` (run as `python -m m1_japanese_lm.eval`) and is
deliberately not imported here, so `python -m` runs without import
warnings.
"""

from .constraints import CONSTRAINT_IDS, Violation, check_meaning
from .metrics import (
    distinct_n,
    score_continuation,
    score_sequences,
    summarize_continuations,
    truncate_at_end,
)

__all__ = [
    "CONSTRAINT_IDS",
    "Violation",
    "check_meaning",
    "distinct_n",
    "score_continuation",
    "score_sequences",
    "summarize_continuations",
    "truncate_at_end",
]
