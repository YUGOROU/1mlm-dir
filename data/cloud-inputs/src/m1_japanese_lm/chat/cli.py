"""Interactive CLI for utterance generation.

Usage:
    uv run python -m m1_japanese_lm.chat --ckpt data/cloud-outputs/prod/checkpoint.pt

Commands inside the REPL:
    /frame mood=polite tense=past     Set frame features
    /set time=today location=gym      Fix slot fillers (or 'none' to clear)
    /temp 0.8                         Set sampling temperature
    /tokens                           Show current prefix tokens
    /options                          Show available lexicon keys
    /quit                             Exit
    (empty line)                      Generate one utterance
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import (
    Frame,
    build_prefix,
    generate_utterance,
    lexicon_options,
    load_model,
)


def _parse_assignments(args: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for a in args:
        if "=" not in a:
            print(f"  ! expected key=value, got: {a}")
            continue
        k, v = a.split("=", 1)
        result[k.strip()] = v.strip()
    return result


def run_cli(checkpoint: Path, device: str = "auto") -> None:
    print("Loading model...")
    model, dev = load_model(checkpoint, device)
    print(f"Loaded on {dev}.\n")

    frame = Frame()
    slots: dict[str, str | None] = {
        "time": None,
        "location": None,
        "goal": None,
        "partner": None,
        "object": None,
        "verb": None,
    }
    temperature = 1.0
    opts = lexicon_options()

    print("=== 1M Japanese LM — Utterance Generator ===")
    print("Frame: declarative / plain / nonpast / affirmative")
    print("Type /help for commands, empty line to generate.\n")

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            prefix, corrections = build_prefix(frame, **slots)
            for c in corrections:
                print(f"  * auto-corrected {c.field}: {c.before!r} -> {c.after!r} ({c.reason})")
            try:
                result = generate_utterance(
                    model, prefix, temperature=temperature, device=dev
                )
            except Exception as e:
                print(f"  ! generation failed: {e}")
                continue
            print(f"  {result.japanese or '(invalid sequence — try again)'}")
            print(f"  tokens: {' '.join(result.full_tokens)}")
            print()
            continue

        if line.startswith("/"):
            parts = line[1:].split()
            cmd = parts[0]
            args = parts[1:]

            if cmd in ("quit", "exit", "q"):
                break
            elif cmd == "help":
                print(__doc__)
            elif cmd == "frame":
                for k, v in _parse_assignments(args).items():
                    if k == "mood" and v in ("declarative", "interrogative"):
                        frame = Frame(mood=v, politeness=frame.politeness,
                                      tense=frame.tense, polarity=frame.polarity)
                    elif k in ("politeness", "polite") and v in ("plain", "polite"):
                        frame = Frame(mood=frame.mood, politeness=v,
                                      tense=frame.tense, polarity=frame.polarity)
                    elif k == "tense" and v in ("nonpast", "past"):
                        frame = Frame(mood=frame.mood, politeness=frame.politeness,
                                      tense=v, polarity=frame.polarity)
                    elif k == "polarity" and v in ("affirmative", "negative"):
                        frame = Frame(mood=frame.mood, politeness=frame.politeness,
                                      tense=frame.tense, polarity=v)
                    else:
                        print(f"  ! unknown frame option: {k}={v}")
                print(f"  frame: {frame.mood}/{frame.politeness}/{frame.tense}/{frame.polarity}")
            elif cmd == "set":
                for k, v in _parse_assignments(args).items():
                    if k in slots:
                        slots[k] = None if v in ("none", "null", "-") else v
                    else:
                        print(f"  ! unknown slot: {k}")
                active = {k: v for k, v in slots.items() if v is not None}
                print(f"  slots: {active or '(none — model decides everything)'}")
            elif cmd == "temp":
                try:
                    temperature = float(args[0])
                    print(f"  temperature: {temperature}")
                except (IndexError, ValueError):
                    print("  ! usage: /temp 0.8")
            elif cmd == "tokens":
                prefix, corrections = build_prefix(frame, **slots)
                for c in corrections:
                    print(f"  * auto-corrected {c.field}: {c.before!r} -> {c.after!r} ({c.reason})")
                print(f"  prefix: {' '.join(prefix)}")
            elif cmd == "options":
                print(f"  verbs: {', '.join(v['key'] for v in opts['verbs'])}")
                print(f"  nouns: {', '.join(n['key'] for n in opts['nouns'])}")
                print(f"  time: {', '.join(t['key'] for t in opts['time_words'])}")
            else:
                print(f"  ! unknown command: /{cmd}  (try /help)")
            continue

        print("  ! unknown input. Type /help for commands, empty line to generate.")

    print("Bye.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True, help="Checkpoint path")
    parser.add_argument("--device", default="auto", help="Device (auto/mps/cuda/cpu)")
    args = parser.parse_args()
    run_cli(args.ckpt, args.device)


if __name__ == "__main__":
    main()
