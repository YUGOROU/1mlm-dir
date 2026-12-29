"""Tests for the WSP fixed weights (docs/wsp-design-v0.1.md)."""

from __future__ import annotations

import torch

from m1_japanese_lm.lang.vocabulary import TOKEN_TO_ID, VOCAB_SIZE
from m1_japanese_lm.model import LoopedTransformer, ModelConfig
from m1_japanese_lm.model.params import PARAM_BUDGET, count_parameters, wsp_accounting
from m1_japanese_lm.model.wsp import (
    CLASS_DIRECTION_SCALE,
    MARKER_CLASS_BLOCKS,
    MARKER_DIRECTION_SCALE,
    MARKER_TOKENS,
    RESERVED_DIMS,
    block_layout,
    build_iteration_schedule,
    build_marker_rows,
    free_region_start,
)

HIDDEN = 128


def _model(**overrides) -> LoopedTransformer:
    config = ModelConfig(
        vocab_size=VOCAB_SIZE, hidden_size=HIDDEN, **overrides
    )
    torch.manual_seed(0)
    return LoopedTransformer(config)


def test_marker_geometry_same_class_similar_cross_class_orthogonal() -> None:
    rows = build_marker_rows(HIDDEN)
    assert set(rows) == set(MARKER_TOKENS)
    layout = block_layout()
    for name, members, _size in MARKER_CLASS_BLOCKS:
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                cos = torch.dot(rows[a], rows[b]) / (
                    rows[a].norm() * rows[b].norm()
                )
                assert cos > 0.7, f"same-class {a}/{b} cosine {cos:.3f}"
        # cross-class: exactly orthogonal (disjoint dims)
        start, end = layout[name]
        for other_name, other_members, _s in MARKER_CLASS_BLOCKS:
            if other_name == name:
                continue
            o_start, o_end = layout[other_name]
            assert end <= o_start or o_end <= start
            for a in members:
                for b in other_members:
                    assert torch.dot(rows[a], rows[b]) == 0.0


def test_marker_rows_respect_reserved_and_free_regions() -> None:
    rows = build_marker_rows(HIDDEN)
    reserved_start = free_region_start() - RESERVED_DIMS
    for token, row in rows.items():
        # reserved block is exactly zero (future markers)
        assert torch.all(row[reserved_start: free_region_start()] == 0)
        # free region is exactly zero in fixed rows
        assert torch.all(row[free_region_start():] == 0)
        # row norm matches the design scale
        expected = (CLASS_DIRECTION_SCALE**2 + MARKER_DIRECTION_SCALE**2) ** 0.5
        assert abs(row.norm().item() - expected) < 1e-5


def test_composed_embedding_marker_rows_fixed_content_rows_trainable() -> None:
    model = _model(wsp_markers=True)
    w = model.embedding_weight()
    rows = build_marker_rows(HIDDEN)
    for token, row in rows.items():
        idx = TOKEN_TO_ID[token]
        assert torch.equal(w[idx], row), f"marker row {token} not fixed"
    # content rows come from the trainable weight
    content_idx = TOKEN_TO_ID["v:drink"]
    assert torch.equal(w[content_idx], model.embed.weight[content_idx])
    # marker rows of the trainable weight are masked out
    marker_idx = TOKEN_TO_ID["@decl"]
    assert model.wsp_content_mask[marker_idx].item() == 0.0
    assert model.wsp_content_mask[content_idx].item() == 1.0


def test_wsp_off_backward_compatible() -> None:
    """Flags default to off; the composed path reduces to the plain weight."""
    model = _model()
    assert not model.config.wsp_markers
    assert torch.equal(model.embedding_weight(), model.embed.weight)
    # no WSP buffers registered
    assert not hasattr(model, "wsp_fixed_embed")


def test_frozen_values_survive_optimizer_steps() -> None:
    """Marker rows and the iteration schedule are bit-identical after steps."""
    model = _model(wsp_markers=True, wsp_iteration_schedule=True)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    w_before = model.embedding_weight().detach().clone()
    iter_before = model.iter_embed.detach().clone()
    assert not model.iter_embed.requires_grad

    vocab = VOCAB_SIZE
    for _ in range(5):
        idx = torch.randint(0, vocab, (4, 16))
        targets = torch.randint(0, vocab, (4, 16))
        _, loss = model(idx, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    w_after = model.embedding_weight().detach()
    for token in MARKER_TOKENS:
        idx = TOKEN_TO_ID[token]
        assert torch.equal(w_before[idx], w_after[idx]), f"{token} row moved"
    assert torch.equal(iter_before, model.iter_embed.detach())
    # content rows DID train
    content_idx = TOKEN_TO_ID["v:drink"]
    assert not torch.equal(w_before[content_idx], w_after[content_idx])


def test_iteration_schedule_orthogonal_and_decodable() -> None:
    schedule = build_iteration_schedule(8, HIDDEN)
    # mutually orthogonal
    for i in range(8):
        for j in range(i + 1, 8):
            assert torch.dot(schedule[i], schedule[j]) == 0.0
    # linear readout recovers the iteration index exactly
    start = free_region_start()
    for r in range(8):
        x = torch.zeros(HIDDEN) + schedule[r]
        energies = x[start: start + 8]
        assert int(torch.argmax(energies)) == r


def test_iteration_schedule_frozen_in_model() -> None:
    model = _model(wsp_iteration_schedule=True)
    expected = build_iteration_schedule(8, HIDDEN)
    assert torch.equal(model.iter_embed.detach(), expected)
    assert not model.iter_embed.requires_grad


def test_budget_accounting_with_wsp() -> None:
    model = _model(wsp_markers=True, wsp_iteration_schedule=True)
    accounting = wsp_accounting(model)
    total = count_parameters(model)
    assert accounting["total"] == total
    assert total <= PARAM_BUDGET
    # WSP adds zero new parameters vs the plain model
    plain = _model()
    assert total == count_parameters(plain)
    # frozen values are reported
    assert accounting["frozen_params"] == 8 * HIDDEN  # iter_embed
    assert accounting["wsp_fixed_embedding_values"] == len(MARKER_TOKENS) * HIDDEN
    assert (
        accounting["trainable"] + accounting["frozen_params"] == total
    )


def test_scale_compatibility_marker_vs_content_positions() -> None:
    """RMSNorm output magnitudes at marker vs content positions stay in band."""
    model = _model(wsp_markers=True, wsp_iteration_schedule=True)
    model.eval()
    # a realistic sentence: markers + content tokens
    tokens = ["@decl", "@polite", "@nonpast", "@pos", "@obj", "n:coffee",
              "@v", "v:drink", "@end"]
    idx = torch.tensor([[TOKEN_TO_ID[t] for t in tokens]])
    with torch.no_grad():
        w = model.embedding_weight()
        x = torch.nn.functional.embedding(idx, w)
        for layer in model.prelude:
            x = layer(x, model.rope)
        for r in range(model.config.iterations):
            x = x + model.iter_embed[r]
            for layer in model.recurrent:
                x = layer(x, model.rope)
        for layer in model.coda:
            x = layer(x, model.rope)
        x = model.final_norm(x)
    marker_pos = [0, 1, 2, 3, 4, 6, 8]
    content_pos = [5, 7]
    marker_mag = x[0, marker_pos].norm(dim=-1).mean().item()
    content_mag = x[0, content_pos].norm(dim=-1).mean().item()
    ratio = marker_mag / content_mag
    assert 0.2 < ratio < 5.0, f"marker/content magnitude ratio {ratio:.3f}"


def test_checkpoint_roundtrip_with_wsp(tmp_path) -> None:
    """WSP geometry is reconstructed from config; state_dict stays compatible."""
    model = _model(wsp_markers=True, wsp_iteration_schedule=True)
    path = tmp_path / "ckpt.pt"
    torch.save(
        {"config": model.config.to_dict(), "model_state": model.state_dict()},
        path,
    )
    ckpt = torch.load(path, weights_only=False)
    restored = LoopedTransformer(ModelConfig.from_dict(ckpt["config"]))
    restored.load_state_dict(ckpt["model_state"])
    restored.eval()
    model.eval()
    idx = torch.randint(0, VOCAB_SIZE, (2, 12))
    with torch.no_grad():
        a, _ = model(idx)
        b, _ = restored(idx)
    assert torch.allclose(a, b)
    # old-style checkpoint (no WSP flags) still loads into a plain model
    plain = _model()
    plain_path = tmp_path / "plain.pt"
    torch.save(
        {"config": plain.config.to_dict(), "model_state": plain.state_dict()},
        plain_path,
    )
    ckpt2 = torch.load(plain_path, weights_only=False)
    restored2 = LoopedTransformer(ModelConfig.from_dict(ckpt2["config"]))
    restored2.load_state_dict(ckpt2["model_state"])
