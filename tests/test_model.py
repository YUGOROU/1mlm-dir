"""Tests for the Looped Transformer (Phase B)."""

from __future__ import annotations

import torch

from m1_japanese_lm.model import LoopedTransformer, ModelConfig
from m1_japanese_lm.model.params import count_parameters, parameter_breakdown

# Hand-computed parameter counts for the design-doc candidate config
# (hidden 128, FFN 256, 4 heads, no biases):
#   per layer: attn 4*128*128 = 65,536; SwiGLU 3*128*256 = 98,304;
#              2 RMSNorm = 256  -> 164,096
#   4 unique layers (prelude 1 + recurrent 2 + coda 1) = 656,384
#   final norm = 128; iteration embedding = iterations * 128
#   embedding = vocab * 128 (tied input/output)
LAYER_PARAMS = 164_096


def test_param_count_default_config() -> None:
    config = ModelConfig()  # vocab 2048, iterations 8, conditioning on
    model = LoopedTransformer(config)
    expected = 2048 * 128 + 4 * LAYER_PARAMS + 128 + 8 * 128
    assert count_parameters(model) == expected == 919_680


def test_param_count_without_iteration_conditioning() -> None:
    config = ModelConfig(iteration_conditioning=False)
    model = LoopedTransformer(config)
    assert count_parameters(model) == 2048 * 128 + 4 * LAYER_PARAMS + 128 == 918_656


def test_param_count_language_vocab() -> None:
    # The v0.1 artificial language uses 193 tokens.
    config = ModelConfig(vocab_size=193)
    model = LoopedTransformer(config)
    assert count_parameters(model) == 193 * 128 + 4 * LAYER_PARAMS + 128 + 8 * 128


def test_recurrent_weights_are_shared_across_iterations() -> None:
    config = ModelConfig(iterations=8)
    model = LoopedTransformer(config)
    breakdown = parameter_breakdown(model)
    # 2 recurrent layers counted ONCE, not 2 x 8.
    assert breakdown["recurrent"] == 2 * LAYER_PARAMS
    assert config.num_computed_layers == 18
    assert config.num_unique_layers == 4


def test_forward_shapes() -> None:
    config = ModelConfig(vocab_size=50, hidden_size=32, intermediate_size=64,
                         num_heads=4, iterations=2)
    model = LoopedTransformer(config)
    idx = torch.randint(0, 50, (3, 7))
    logits, loss = model(idx, targets=idx)
    assert logits.shape == (3, 7, 50)
    assert loss is not None and loss.ndim == 0


def test_causality() -> None:
    """Logits at position t must not depend on tokens after t."""
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=50, hidden_size=32, intermediate_size=64,
                         num_heads=4, iterations=2)
    model = LoopedTransformer(config).eval()
    idx = torch.randint(0, 50, (1, 8))
    with torch.no_grad():
        logits_a, _ = model(idx)
        idx_b = idx.clone()
        idx_b[0, 5:] = torch.randint(0, 50, (3,))
        logits_b, _ = model(idx_b)
    assert torch.allclose(logits_a[0, :5], logits_b[0, :5], atol=1e-5)
    assert not torch.allclose(logits_a[0, 5], logits_b[0, 5], atol=1e-5)


def test_tied_embedding() -> None:
    config = ModelConfig(vocab_size=50, hidden_size=32, intermediate_size=64,
                         num_heads=4, iterations=2)
    model = LoopedTransformer(config)
    # No separate lm_head parameters: the output projection reuses
    # embed.weight (visible in looped.py: logits = x @ self.embed.weight.T).
    assert not any("lm_head" in name for name, _ in model.named_parameters())
    idx = torch.randint(0, 50, (2, 5))
    logits, _ = model(idx)
    assert logits.shape[-1] == config.vocab_size


def test_overfit_tiny_batch() -> None:
    """A tiny model must be able to overfit a fixed batch (learning works)."""
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                         num_heads=4, num_prelude_layers=1,
                         num_recurrent_layers=1, num_coda_layers=1,
                         iterations=2)
    model = LoopedTransformer(config)
    idx = torch.randint(0, 32, (8, 16))
    targets = torch.randint(0, 32, (8, 16))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)

    model.train()
    initial_loss = None
    for step in range(150):
        _, loss = model(idx, targets)
        if initial_loss is None:
            initial_loss = loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    final_loss = loss.item()
    assert final_loss < 0.5 * initial_loss
    assert final_loss < 1.5


def test_generate() -> None:
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                         num_heads=4, iterations=2)
    model = LoopedTransformer(config)
    idx = torch.randint(0, 32, (2, 3))
    out = model.generate(idx, max_new_tokens=5)
    assert out.shape == (2, 8)
    # EOS stops generation for the whole batch.
    out = model.generate(idx, max_new_tokens=10, eos_token_id=int(idx[0, 0]))
    assert out.shape[1] <= 13


def test_config_roundtrip() -> None:
    config = ModelConfig(vocab_size=193, iterations=4)
    assert ModelConfig.from_dict(config.to_dict()) == config


def test_config_validation() -> None:
    import pytest

    with pytest.raises(ValueError):
        ModelConfig(hidden_size=30, num_heads=4)
    with pytest.raises(ValueError):
        ModelConfig(iterations=0)
