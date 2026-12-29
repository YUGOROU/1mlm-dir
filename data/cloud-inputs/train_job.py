# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.16.0", "numpy==2.5.5"]
# ///
"""HF Jobs training entry point for the 1M Looped Transformer.

Mounts (see the hf jobs uv run invocation):
- /inputs  (read-only): package source under /inputs/src, train.bin,
  valid.jsonl, holdout.jsonl, holdout.json, weights.json
- /outputs (read-write bucket): checkpoints are written here

Configuration is injected via environment variables (TARGET_TOKENS,
BATCH_SIZE, SEQ_LEN, SEED, LOG_EVERY, OUT_DIR) so the same script serves
smoke and production runs.
"""

import os
import sys

sys.path.insert(0, "/inputs/src")

from m1_japanese_lm.train.pretrain import main

main([
    "--data-bin", "/inputs/train.bin",
    "--target-tokens", os.environ.get("TARGET_TOKENS", "10000000"),
    "--batch-size", os.environ.get("BATCH_SIZE", "64"),
    "--seq-len", os.environ.get("SEQ_LEN", "24"),
    "--out", os.environ.get("OUT_DIR", "/outputs/ckpt"),
    "--generate", "0",
    "--device", "auto",
    "--seed", os.environ.get("SEED", "0"),
    "--log-every", os.environ.get("LOG_EVERY", "50"),
    "--save-every", os.environ.get("SAVE_EVERY", "0"),
])
