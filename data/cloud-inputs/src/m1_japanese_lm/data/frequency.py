"""Track B2: corpus frequency measurement and distribution transfer.

Measures how often the lexicon's surface forms occur in a natural Japanese
corpus, using morphological analysis (SudachiPy) so that counts are
token-based rather than noisy substring counts (した⊂ました, 本⊂日本).
The resulting `LexiconWeights` reweight the Track A sampler so that
sampled meaning data follows real usage frequencies (see
docs/data-design-v0.1.md section 2, Track B2).

v0.1 scope: only *lexical* distributions are transferred (verb / noun /
time-word frequencies). Feature probabilities (mood, politeness, tense,
polarity, slot presence) remain the Track A defaults.

SudachiPy is a dev-only dependency, imported lazily inside functions so
that sampling with precomputed weights does not require it.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from ..lang.lexicon import NOUNS, TIME_WORDS, VERBS


@dataclass(frozen=True)
class LexiconWeights:
    """Frequency weights for sampler reweighting.

    Keys are lexicon keys; missing keys fall back to `floor` (additive
    smoothing) so that corpus-unseen words still appear occasionally.
    """

    verb: dict[str, float] = field(default_factory=dict)
    noun: dict[str, float] = field(default_factory=dict)
    time: dict[str, float] = field(default_factory=dict)
    floor: float = 0.1

    def weight(self, kind: str, key: str) -> float:
        table = {"verb": self.verb, "noun": self.noun, "time": self.time}[kind]
        return table.get(key, self.floor)

    def to_dict(self) -> dict:
        return {
            "verb": dict(self.verb),
            "noun": dict(self.noun),
            "time": dict(self.time),
            "floor": self.floor,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LexiconWeights":
        return cls(
            verb={k: float(v) for k, v in data.get("verb", {}).items()},
            noun={k: float(v) for k, v in data.get("noun", {}).items()},
            time={k: float(v) for k, v in data.get("time", {}).items()},
            floor=float(data.get("floor", 0.1)),
        )


def _sudachi_tokenizer():
    import sudachipy

    # sudachipy >= 0.7 automatically uses the installed sudachidict_core
    # package when no explicit dictionary is given.
    return sudachipy.Dictionary().tokenizer()


#: Normalized forms sudachi assigns to する/し/した etc.
_SURU_NORMALIZED = frozenset(["為る", "する"])

#: Key of the standalone する verb (conjugation class "suru").
_DO_KEY = next(v.key for v in VERBS if v.conjugation == "suru")

#: sudachi rejects inputs longer than 49149 bytes; chunk below that.
_MAX_CHUNK_BYTES = 40000


def _chunk_text(text: str, max_bytes: int = _MAX_CHUNK_BYTES) -> Iterable[str]:
    """Split an over-long text into sentence-aligned chunks under the
    sudachi input limit (hard-cutting any single over-long sentence)."""
    if len(text.encode("utf-8")) <= max_bytes:
        yield text
        return
    buf = ""
    for sentence in text.split("。"):
        piece = sentence + "。"
        while len(piece.encode("utf-8")) > max_bytes:
            if buf:
                yield buf
                buf = ""
            cut = max_bytes // 3  # conservative char count for utf-8
            yield piece[:cut]
            piece = piece[cut:]
        if len((buf + piece).encode("utf-8")) > max_bytes and buf:
            yield buf
            buf = piece
        else:
            buf += piece
    if buf:
        yield buf


def count_frequencies(
    texts: Iterable[str],
) -> tuple[dict[str, int], dict[str, int], dict[str, int], int]:
    """Count lexicon surface occurrences in texts.

    Returns (verb_counts, noun_counts, time_counts, total_morphemes).

    Matching rules (sudachi token-based, so no substring noise):
    - godan/ichidan/iku/kuru verbs: morpheme POS 動詞 whose normalized
      (dictionary) form equals the lexicon dictionary form or an alias
      (くる is normalized to 来る by sudachi; see VerbEntry.aliases).
      All conjugations count toward the verb's frequency.
    - する (do): a 動詞 morpheme normalized to 為る/する that does NOT
      follow a サ変可能 noun.
    - noun+する compounds (study, cook, ...): a 動詞 morpheme normalized
      to 為る/する immediately following a 名詞-サ変可能 morpheme whose
      surface is the compound's stem. Out-of-lexicon サ変 compounds
      (連絡する etc.) count as nothing.
    - nouns: 名詞 morpheme whose surface equals a noun entry's surface.
    - time words: 名詞/副詞 morpheme whose surface equals a time entry's
      surface.
    """
    verb_forms: dict[str, str] = {}  # normalized form / alias -> key
    compound_stems: dict[str, str] = {}  # stem -> key
    for v in VERBS:
        if v.conjugation == "suru_compound":
            compound_stems[v.japanese[:-2]] = v.key
        elif v.conjugation == "suru":
            continue  # handled by the 為る rule below
        else:
            verb_forms[v.japanese] = v.key
            for alias in v.aliases:
                verb_forms[alias] = v.key

    noun_surfaces = {n.japanese: n.key for n in NOUNS}
    time_surfaces = {t.japanese: t.key for t in TIME_WORDS}

    verb_counts: dict[str, int] = {}
    noun_counts: dict[str, int] = {}
    time_counts: dict[str, int] = {}
    total = 0

    tokenizer = _sudachi_tokenizer()
    for text in texts:
        for chunk in _chunk_text(text):
            morphemes = list(tokenizer.tokenize(chunk))
            total += len(morphemes)
            for i, morpheme in enumerate(morphemes):
                pos = morpheme.part_of_speech()
                pos0 = pos[0]
                surface = morpheme.surface()
                if pos0 == "動詞":
                    normalized = morpheme.normalized_form()
                    if normalized in _SURU_NORMALIZED:
                        prev = morphemes[i - 1] if i > 0 else None
                        prev_pos = prev.part_of_speech() if prev is not None else ()
                        if (
                            prev is not None
                            and prev_pos[0] == "名詞"
                            and len(prev_pos) > 2
                            and prev_pos[2] == "サ変可能"
                        ):
                            stem = prev.surface()
                            if stem in compound_stems:
                                key = compound_stems[stem]
                                verb_counts[key] = verb_counts.get(key, 0) + 1
                            # else: out-of-lexicon サ変 compound, count nothing
                        else:
                            verb_counts[_DO_KEY] = verb_counts.get(_DO_KEY, 0) + 1
                    elif normalized in verb_forms:
                        key = verb_forms[normalized]
                        verb_counts[key] = verb_counts.get(key, 0) + 1
                elif pos0 == "名詞":
                    if surface in noun_surfaces:
                        key = noun_surfaces[surface]
                        noun_counts[key] = noun_counts.get(key, 0) + 1
                    if surface in time_surfaces:
                        key = time_surfaces[surface]
                        time_counts[key] = time_counts.get(key, 0) + 1
                elif pos0 == "副詞" and surface in time_surfaces:
                    key = time_surfaces[surface]
                    time_counts[key] = time_counts.get(key, 0) + 1
    return verb_counts, noun_counts, time_counts, total


def measure_corpus(
    texts: Iterable[str], source: str, floor: float = 0.1
) -> dict:
    """Measure frequencies and build a weights file payload."""
    verb_counts, noun_counts, time_counts, total = count_frequencies(texts)
    weights = LexiconWeights(
        verb={k: float(v) for k, v in verb_counts.items()},
        noun={k: float(v) for k, v in noun_counts.items()},
        time={k: float(v) for k, v in time_counts.items()},
        floor=floor,
    )
    return {
        "weights": weights.to_dict(),
        "meta": {
            "source": source,
            "morphemes": total,
            "verb_types": len(verb_counts),
            "noun_types": len(noun_counts),
            "time_types": len(time_counts),
        },
    }


def _read_texts(args: argparse.Namespace) -> list[str]:
    if args.input_format == "txt":
        return [
            line for line in args.input.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if args.input_format == "jsonl":
        return [
            json.loads(line)[args.field]
            for line in args.input.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    # parquet
    import pyarrow.parquet as pq

    table = pq.read_table(args.input, columns=[args.field])
    return [t for t in table.column(args.field).to_pylist() if t]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--input-format", choices=["txt", "jsonl", "parquet"],
                        default="txt")
    parser.add_argument("--field", default="text",
                        help="jsonl field / parquet column holding the text")
    parser.add_argument("--out", type=Path, required=True,
                        help="output weights JSON path")
    parser.add_argument("--floor", type=float, default=0.1)
    args = parser.parse_args(argv)

    texts = _read_texts(args)
    payload = measure_corpus(texts, source=str(args.input), floor=args.floor)
    payload["meta"]["documents"] = len(texts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload["meta"], ensure_ascii=False))


if __name__ == "__main__":
    main()
