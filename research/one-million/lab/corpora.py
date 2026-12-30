"""Verified sources and deterministic dialogue splits.

Only dialogue texts enter the model. Speaker IDs are used once for split
assignment. No profiles, evaluations, timestamps, logs or LLM prompts.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

SOURCES = {
    "real.zip": (
        "https://codeload.github.com/nu-dialogue/real-persona-chat/zip/28d0b6b3865b29cabc26c230a2db37cdf315e937",
        "2fb4fe5c16e6722a0840fe6924113965cffe0b6b9957e436fdb3886fae2743dc",
    ),
    "short.jsonl": (
        "https://huggingface.co/datasets/alfredplpl/meguru-30m-japanese-dialogues-10k/resolve/"
        "3e5d4b507e01c279d05ec4fbb4c3a22741521e87/data/dialogues.jsonl",
        "ebabd6c3f4fe15e7fe4c27a19e9bcb2e3dff930ce34482d978caa0d00b57b72b",
    ),
    "long.jsonl": (
        "https://huggingface.co/datasets/alfredplpl/meguru-30m-japanese-dialogues-long-10k/resolve/"
        "9aa6339df346b2182a077665636efd1c8602bc3c/data/dialogues-long.jsonl",
        "f6ad2e3552f6b3b62a2fa4129cec044a5a83ce307379432ebb36672bf50bb388",
    ),
}
DATA = Path("work/corpus")
SPLITS = ("train", "dev", "test")


def verify(data=DATA, download=False):
    data.mkdir(exist_ok=True, parents=True)
    for name, (url, expected) in SOURCES.items():
        path = data / name
        if download and not path.exists():
            with urlopen(url, timeout=120) as resp:
                blob = resp.read()
            if hashlib.sha256(blob).hexdigest() != expected:
                raise ValueError(f"Source changed for {url}. Compare the release before retrying.")
            path.write_bytes(blob)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected data for {path}")


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def natural(data=DATA):
    with ZipFile(data / "real.zip") as f:
        paths = sorted(n for n in f.namelist() if "/real_persona_chat/dialogues/" in n and n.endswith(".json"))
        assert len(paths) == 13583
        for n in paths:
            o = json.loads(f.read(n))
            ids = o["interlocutors"]
            # Preserve original turns even if the same speaker posts twice.
            rows = [(ids.index(u["interlocutor_id"]), u["text"]) for u in o["utterances"]]
            yield ids, rows


def generated(name, data=DATA):
    with (data / f"{name}.jsonl").open(encoding="utf-8") as src:
        for line in src:
            msgs = json.loads(line)["messages"]
            assert all(m["role"] == ("user", "assistant")[i%2] for i, m in enumerate(msgs))
            yield [(i%2, m["content"]) for i, m in enumerate(msgs)]


def build(data=DATA, download=False):
    verify(data, download)
    dialogues = list(natural(data))
    people = sorted(set(i for ids, _ in dialogues for i in ids), key=lambda s: digest("speaker-v1|" + s))
    group = {p: ("test" if i < 28 else "dev" if i < 56 else "train") for i, p in enumerate(people)}
    participants = {s:set() for s in SPLITS}
    seen = set()
    stats = {}
    for k in ("real", "short", "long"):
        splits = {s:[] for s in SPLITS}
        dropped = Counter()
        source = dialogues if k == "real" else ((None, d) for d in generated(k, data))
        for ids, d in source:
            key = digest(json.dumps([t for _, t in d], ensure_ascii=False))
            if key in seen:
                dropped["exact_copy"] += 1
                continue
            seen.add(key)
            if ids is not None:
                if group[ids[0]] != group[ids[1]]:
                    dropped["cross_split"] += 1
                    continue
                split = group[ids[0]]
                participants[split].update(ids)
            else:
                # Identical first exchanges in both synthetic sources go together.
                n = int(digest("exchange-v1|" + json.dumps(d[:2], ensure_ascii=False)), 16) % 100
                split = "test" if n < 10 else "dev" if n < 20 else "train"
            splits[split].append(d)
        stats[k] = dict(omitted=dict(dropped))
        for split, rows in splits.items():
            path = data / f"{k}.{split}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as out:
                for d in rows:
                    out.write(json.dumps(d, ensure_ascii=False, separators=(",", ":"))+"\n")
            stats[k][split] = dict(dialogues=len(rows), utterances=sum(map(len, rows)),
                                   chars=sum(len(t) for d in rows for _, t in d),
                                   sha=digest(path.read_text(encoding="utf-8")))
            if k == "real":
                stats[k][split]["speakers"] = len(participants[split])
    for s in SPLITS:
        assert participants[s].isdisjoint(set().union(*(participants[t] for t in SPLITS if s != t)))
    return stats


def rows(k, split, data=DATA):
    assert split in SPLITS and k in ("real", "long", "short")
    with (data / f"{k}.{split}.jsonl").open(encoding="utf-8") as src:
        for s in src:
            yield json.loads(s)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/corpora.json"))
    a = p.parse_args()
    r = build(download=a.download)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(r, indent=2)+"\n")
    print(json.dumps(r, indent=2))
