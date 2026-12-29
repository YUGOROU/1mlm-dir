"""Tests for the small-scale pretraining loop."""

from __future__ import annotations

import json

import torch

from m1_japanese_lm.train.pretrain import get_batch, load_stream, main


def test_load_stream_concatenates_records(tmp_path) -> None:
    path = tmp_path / "data.jsonl"
    records = [
        {"token_ids": [1, 2, 3]},
        {"token_ids": [4, 5]},
    ]
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    assert load_stream(path) == [1, 2, 3, 4, 5]


def test_get_batch_shapes_and_next_token_alignment() -> None:
    stream = torch.arange(100)
    g = torch.Generator().manual_seed(0)
    x, y = get_batch(stream, batch_size=4, seq_len=8,
                     device=torch.device("cpu"), generator=g)
    assert x.shape == (4, 8) and y.shape == (4, 8)
    # y must be x shifted by one position within the stream
    for row_x, row_y in zip(x.tolist(), y.tolist()):
        start = stream.tolist().index(row_x[0])
        assert stream[start + 1:start + 9].tolist() == row_y


def test_pretrain_main_runs_and_saves_checkpoint(tmp_path) -> None:
    out = tmp_path / "ckpt"
    main([
        "--random-tokens", "2000", "--vocab-size", "32",
        "--hidden-size", "32", "--intermediate-size", "64",
        "--steps", "3", "--batch-size", "4", "--seq-len", "8",
        "--device", "cpu", "--log-every", "1",
        "--out", str(out), "--generate", "0",
    ])
    ckpt = torch.load(out / "checkpoint.pt", weights_only=False)
    assert ckpt["step"] == 3
    assert ckpt["config"]["vocab_size"] == 32
    assert "model_state" in ckpt


def test_load_stream_bin_roundtrip(tmp_path) -> None:
    import numpy as np

    from m1_japanese_lm.train.pretrain import load_stream_bin

    ids = np.array([5, 6, 7, 200], dtype=np.int32)
    path = tmp_path / "stream.bin"
    ids.tofile(path)
    stream = load_stream_bin(path)
    assert stream.tolist() == [5, 6, 7, 200]
    assert stream.dtype == torch.long


def test_pretrain_data_bin_and_target_tokens(tmp_path) -> None:
    import numpy as np

    from m1_japanese_lm.lang.vocabulary import VOCAB_SIZE

    rng = np.random.default_rng(0)
    ids = rng.integers(0, VOCAB_SIZE, size=4000, dtype=np.int32)
    data_bin = tmp_path / "train.bin"
    ids.tofile(data_bin)
    out = tmp_path / "ckpt"
    main([
        "--data-bin", str(data_bin),
        "--hidden-size", "32", "--intermediate-size", "64",
        "--target-tokens", "800", "--batch-size", "4", "--seq-len", "8",
        "--device", "cpu", "--log-every", "1000",
        "--out", str(out), "--generate", "0",
    ])
    ckpt = torch.load(out / "checkpoint.pt", weights_only=False)
    # 800 target tokens / (4 batch x 8 seq) = 25 steps
    assert ckpt["step"] == 25
    assert ckpt["config"]["vocab_size"] == VOCAB_SIZE


def test_resolve_device_prefers_cuda(monkeypatch) -> None:
    from m1_japanese_lm.train.pretrain import resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resolve_device("auto").type == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto").type == "mps"

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu"

    assert resolve_device("cpu").type == "cpu"


def test_pretrain_save_every(tmp_path) -> None:
    out = tmp_path / "ckpt"
    main([
        "--random-tokens", "2000", "--vocab-size", "32",
        "--hidden-size", "32", "--intermediate-size", "64",
        "--steps", "4", "--batch-size", "4", "--seq-len", "8",
        "--device", "cpu", "--log-every", "1000",
        "--save-every", "2",
        "--out", str(out), "--generate", "0",
    ])
    assert (out / "checkpoint-step2.pt").exists()
    assert (out / "checkpoint-step4.pt").exists()
    assert (out / "checkpoint.pt").exists()
    ckpt = torch.load(out / "checkpoint-step2.pt", weights_only=False)
    assert ckpt["step"] == 2
