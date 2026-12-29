"""Entry point for the chat CLI.

Usage:
    uv run python -m m1_japanese_lm.chat --ckpt <checkpoint.pt>
    uv run python -m m1_japanese_lm.chat --ckpt <checkpoint.pt> --serve --port 8000
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True, help="Checkpoint path")
    parser.add_argument("--device", default="auto", help="Device (auto/mps/cuda/cpu)")
    parser.add_argument("--serve", action="store_true", help="Start Web UI server instead of CLI")
    parser.add_argument("--port", type=int, default=8000, help="Port for Web UI server")
    parser.add_argument("--host", default="127.0.0.1", help="Host for Web UI server")
    args = parser.parse_args()

    if args.serve:
        from .server import run_server
        run_server(args.ckpt, host=args.host, port=args.port, device=args.device)
    else:
        from .cli import run_cli
        run_cli(args.ckpt, args.device)


if __name__ == "__main__":
    main()
