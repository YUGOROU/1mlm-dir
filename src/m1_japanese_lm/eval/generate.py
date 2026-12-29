"""Model-dependent generation utilities for evaluation."""

from __future__ import annotations

from pathlib import Path

import torch

from ..lang.vocabulary import TOKEN_TO_ID
from ..model import LoopedTransformer, ModelConfig


def load_checkpoint(
    path: Path, device: torch.device
) -> tuple[LoopedTransformer, ModelConfig, dict]:
    """Load a pretrain.py checkpoint onto the given device."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    config = ModelConfig.from_dict(ckpt["config"])
    model = LoopedTransformer(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, config, ckpt


def generate_token_ids(
    model: LoopedTransformer,
    prefixes: list[list[int]],
    max_new_tokens: int,
    temperature: float,
    device: torch.device,
) -> list[list[int]]:
    """Generate one continuation per prefix.

    Returns the full id sequences (prefix included), each stopped early
    when @end is emitted. Sampling uses the global torch RNG, so callers
    seed with torch.manual_seed for reproducibility.
    """
    eos_id = TOKEN_TO_ID["@end"]
    outputs: list[list[int]] = []
    for prefix in prefixes:
        idx = torch.tensor([prefix], dtype=torch.long, device=device)
        ids = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            eos_token_id=eos_id,
        )
        outputs.append(ids[0].tolist())
    return outputs
