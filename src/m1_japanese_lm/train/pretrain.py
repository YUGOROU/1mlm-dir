"""Small-scale pretraining loop for the Looped Transformer (Phase B).

Trains on artificial-language token data produced by
`m1_japanese_lm.data` (JSONL with a `token_ids` field), or on random
tokens for smoke tests. Saves a checkpoint and generates samples,
decoding them back through the artificial-language parser/realizer.

Usage:
    uv run python -m m1_japanese_lm.train.pretrain \
        --data data/v0.1/train.jsonl --steps 500 --out data/ckpt
    uv run python -m m1_japanese_lm.train.pretrain \
        --random-tokens 100000 --vocab-size 193 --steps 50 --out /tmp/ckpt
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from ..lang.parser import parse
from ..lang.realizer import realize_meaning
from ..lang.vocabulary import ID_TO_TOKEN, TOKEN_TO_ID, VOCAB_SIZE
from ..model import LoopedTransformer, ModelConfig
from ..model.params import count_parameters


def load_stream(path: Path, field: str = "token_ids") -> list[int]:
    """Concatenate all records' token ids into one stream."""
    stream: list[int] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                stream.extend(json.loads(line)[field])
    return stream


def load_stream_bin(path: Path) -> torch.Tensor:
    """Load a flat int32 token-id stream (data.scale train.bin).

    Reads via numpy to avoid building a giant Python list; the int64
    copy is created once up front.
    """
    import numpy as np

    ids = np.fromfile(path, dtype=np.int32)
    return torch.from_numpy(ids).to(torch.long)


def get_batch(
    stream: torch.Tensor, batch_size: int, seq_len: int, device: torch.device,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(stream) - seq_len - 1
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    x = torch.stack([stream[s:s + seq_len] for s in starts]).to(device)
    y = torch.stack([stream[s + 1:s + seq_len + 1] for s in starts]).to(device)
    return x, y


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None,
                        help="JSONL with token_ids (from m1_japanese_lm.data)")
    parser.add_argument("--data-bin", type=Path, default=None,
                        help="flat int32 token stream (from m1_japanese_lm.data.scale)")
    parser.add_argument("--random-tokens", type=int, default=None,
                        help="smoke test: random token stream of this length")
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--intermediate-size", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--no-iteration-conditioning", action="store_true")
    parser.add_argument("--wsp-markers", action="store_true",
                        help="WSP: fixed marker embedding geometry")
    parser.add_argument("--wsp-iteration-schedule", action="store_true",
                        help="WSP: fixed orthogonal iteration conditioning")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--target-tokens", type=int, default=None,
                        help="override --steps: train on approximately this "
                             "many tokens (batch_size * seq_len per step)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=0,
                        help="also save checkpoint-step<N>.pt every N steps "
                             "(0 = only the final checkpoint)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generate", type=int, default=5)
    parser.add_argument("--gen-len", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = resolve_device(args.device)

    if args.data is not None:
        stream = torch.tensor(load_stream(args.data), dtype=torch.long)
        vocab_size = args.vocab_size or (int(stream.max()) + 1)
    elif args.data_bin is not None:
        stream = load_stream_bin(args.data_bin)
        vocab_size = args.vocab_size or VOCAB_SIZE
    elif args.random_tokens is not None:
        g = torch.Generator().manual_seed(args.seed)
        vocab_size = args.vocab_size or 193
        stream = torch.randint(0, vocab_size, (args.random_tokens,), generator=g)
    else:
        parser.error("either --data, --data-bin or --random-tokens is required")

    if args.target_tokens is not None:
        tokens_per_step = args.batch_size * args.seq_len
        args.steps = -(-args.target_tokens // tokens_per_step)
        print(f"target {args.target_tokens:,} tokens -> {args.steps} steps "
              f"({tokens_per_step} tokens/step)")
    config = ModelConfig(
        vocab_size=vocab_size,
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_heads=args.num_heads,
        iterations=args.iterations,
        iteration_conditioning=not args.no_iteration_conditioning,
        wsp_markers=args.wsp_markers,
        wsp_iteration_schedule=args.wsp_iteration_schedule,
    )
    model = LoopedTransformer(config).to(device)
    n_params = count_parameters(model)
    print(f"device={device} params={n_params:,} vocab={vocab_size} "
          f"stream={len(stream):,} tokens")
    print(f"config: {config}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    batch_generator = torch.Generator().manual_seed(args.seed + 1)

    def lr_at(step: int) -> float:
        if args.warmup_steps > 0 and step < args.warmup_steps:
            return args.lr * (step + 1) / args.warmup_steps
        return args.lr

    model.train()
    running_loss = 0.0
    t0 = time.time()
    for step in range(args.steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        x, y = get_batch(stream, args.batch_size, args.seq_len, device, batch_generator)
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if (step + 1) % args.log_every == 0 or step == 0:
            avg = running_loss / (args.log_every if step > 0 else 1)
            running_loss = 0.0
            elapsed = time.time() - t0
            print(f"step {step + 1:5d}/{args.steps}  loss {avg:.4f}  "
                  f"({elapsed:.1f}s elapsed)")
        if args.save_every > 0 and (step + 1) % args.save_every == 0:
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config.to_dict(),
                    "step": step + 1,
                    "loss": loss.item(),
                },
                args.out / f"checkpoint-step{step + 1}.pt",
            )

    args.out.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out / "checkpoint.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config.to_dict(),
            "step": args.steps,
            "loss": loss.item(),
        },
        ckpt_path,
    )
    print(f"saved checkpoint to {ckpt_path}")

    # Generate samples and decode them through the language infrastructure.
    if args.generate > 0 and vocab_size == len(ID_TO_TOKEN):
        model.eval()
        start_id = TOKEN_TO_ID["@decl"]
        end_id = TOKEN_TO_ID["@end"]
        idx = torch.full((args.generate, 1), start_id, dtype=torch.long, device=device)
        out = model.generate(idx, max_new_tokens=args.gen_len,
                             temperature=args.temperature)
        valid = 0
        print("samples:")
        for row in out.tolist():
            tokens = [ID_TO_TOKEN[i] for i in row]
            # truncate at @end for display
            if end_id in row:
                tokens = tokens[: row.index(end_id) + 1]
            try:
                meaning = parse(tokens)
                japanese = realize_meaning(meaning)
                valid += 1
                print(f"  [valid] {' '.join(tokens)}  ->  {japanese}")
            except ValueError:
                print(f"  [invalid] {' '.join(tokens)}")
        print(f"valid samples: {valid}/{args.generate}")


if __name__ == "__main__":
    main()
