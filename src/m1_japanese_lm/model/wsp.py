"""Weight-Space Programming fixed weights (docs/wsp-design-v0.1.md).

Two WSP components, both design-time fixed and fully frozen:

1. **Marker embedding geometry**: the 20 grammatical function tokens get
   hand-designed embedding rows. The hidden space is partitioned into
   per-class blocks; each class has a shared class direction plus a unique
   direction per marker, so same-class markers have high cosine similarity
   and cross-class markers are exactly orthogonal. A reserved block of
   dims is kept empty for FUTURE markers (decided extensibility). Content
   tokens keep fully learnable rows.

2. **Iteration conditioning schedule**: the per-iteration vectors added
   before each recurrent pass are fixed to mutually orthogonal directions
   in the free region of the hidden space, instead of learned-from-zero.

Both add ZERO new parameters: the marker rows are rows of the existing
tied embedding matrix (freezing values, not adding parameters), and the
iteration schedule replaces the existing iter_embed tensor's values.
Construction is deterministic (no RNG), so checkpoints reconstruct the
geometry from the config flags alone.
"""

from __future__ import annotations

import torch

from ..lang.vocabulary import TOKEN_TO_ID

#: (class name, member tokens, block size in dims). Blocks are laid out
#: sequentially from dim 0. Block size must be >= 1 + len(members)
#: (one class direction + one unique direction per marker).
MARKER_CLASS_BLOCKS: tuple[tuple[str, tuple[str, ...], int], ...] = (
    ("mood", ("@decl", "@int"), 4),
    ("politeness", ("@plain", "@polite"), 4),
    ("tense", ("@past", "@nonpast"), 4),
    ("polarity", ("@pos", "@neg"), 4),
    (
        "structural",
        (
            "@time", "@loc", "@goal", "@with", "@obj", "@v",
            "@topic", "@pred", "@adv", "@end", "@x_beg", "@x_end",
        ),
        16,
    ),
)

#: Dims reserved for FUTURE markers (decided extensibility). Marker rows
#: are exactly zero here; the reservation is consumed by future versions.
RESERVED_DIMS: int = 32

#: Row = CLASS_DIRECTION_SCALE * class_direction + MARKER_DIRECTION_SCALE * unique.
#: Row norm = sqrt(0.22^2 + 0.12^2) ~= 0.251, compatible with the learned
#: embedding init scale (std 0.02 * sqrt(128) ~= 0.226).
CLASS_DIRECTION_SCALE: float = 0.22
MARKER_DIRECTION_SCALE: float = 0.12

#: Scale of the fixed per-iteration directions added to the residual stream.
ITERATION_DIRECTION_SCALE: float = 0.25

MARKER_TOKENS: tuple[str, ...] = tuple(
    token for _name, members, _size in MARKER_CLASS_BLOCKS for token in members
)


def block_layout() -> dict[str, tuple[int, int]]:
    """Class name -> (start, end) dim range of its block."""
    layout: dict[str, tuple[int, int]] = {}
    start = 0
    for name, _members, size in MARKER_CLASS_BLOCKS:
        layout[name] = (start, start + size)
        start += size
    return layout


def free_region_start() -> int:
    """First dim of the free region (after all blocks + the reservation)."""
    return sum(size for _n, _m, size in MARKER_CLASS_BLOCKS) + RESERVED_DIMS


def build_marker_rows(hidden_size: int) -> dict[str, torch.Tensor]:
    """Fixed embedding row for each marker token."""
    layout = block_layout()
    if free_region_start() > hidden_size:
        raise ValueError(
            f"hidden_size {hidden_size} too small for the marker geometry "
            f"(needs >= {free_region_start()})"
        )
    rows: dict[str, torch.Tensor] = {}
    for name, members, size in MARKER_CLASS_BLOCKS:
        start, end = layout[name]
        if size < 1 + len(members):
            raise ValueError(f"block {name} too small for {len(members)} markers")
        for j, token in enumerate(members):
            row = torch.zeros(hidden_size)
            row[start] = CLASS_DIRECTION_SCALE  # shared class direction
            row[start + 1 + j] = MARKER_DIRECTION_SCALE  # unique direction
            rows[token] = row
    return rows


def build_fixed_embedding(
    vocab_size: int, hidden_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(fixed matrix, content mask) for the composed embedding weight.

    The model composes its tied embedding as
    ``fixed + trainable_weight * mask``: marker rows come from the fixed
    matrix (mask 0), content rows from the trainable weight (mask 1).
    """
    fixed = torch.zeros(vocab_size, hidden_size)
    mask = torch.ones(vocab_size, 1)
    for token, row in build_marker_rows(hidden_size).items():
        idx = TOKEN_TO_ID[token]
        if idx >= vocab_size:
            raise ValueError(f"vocab_size {vocab_size} too small for {token}")
        fixed[idx] = row
        mask[idx] = 0.0
    return fixed, mask


def build_iteration_schedule(iterations: int, hidden_size: int) -> torch.Tensor:
    """Fixed orthogonal per-iteration directions in the free region."""
    start = free_region_start()
    if start + iterations > hidden_size:
        raise ValueError(
            f"hidden_size {hidden_size} too small for {iterations} iteration "
            f"directions starting at dim {start}"
        )
    schedule = torch.zeros(iterations, hidden_size)
    for r in range(iterations):
        schedule[r, start + r] = ITERATION_DIRECTION_SCALE
    return schedule
