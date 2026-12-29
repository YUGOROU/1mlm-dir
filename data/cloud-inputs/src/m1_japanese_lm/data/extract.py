"""Track B1: reverse-realizer extraction (Japanese sentence -> Meaning).

A sentence is extracted only if it matches the v0.1 surface grammar
*exactly* (the output space of realizer.realize), and the extracted Meaning
is verified by re-realizing it and requiring the identical string.
Extraction therefore has no information loss by construction; sentences
outside the grammar (topic-は, non-canonical slot order, adjectives,
unknown time words, kanji spellings of unknown words, ...) are rejected.

See docs/data-design-v0.1.md section 2 (Track B1).
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Iterable

from ..lang.conjugator import conjugate
from ..lang.encoder import encode
from ..lang.lexicon import NOUNS, TIME_BY_KEY, VERBS
from ..lang.realizer import realize
from ..lang.schema import Meaning, Mood, Polarity, Politeness, Tense, Unknown
from ..lang.vocabulary import KATAKANA_CHARS
from .records import make_record, meaning_key

_KATAKANA_SET = frozenset(KATAKANA_CHARS)
_PARTICLES = frozenset("でにとを")

#: slot -> particle, in canonical order.
_SLOT_PARTICLES = (
    ("location", "で"),
    ("goal", "に"),
    ("partner", "と"),
    ("object", "を"),
)

_VERB_FORMS: dict[str, list[tuple[str, Tense, Polarity, Politeness]]] | None = None
_TIME_SURFACES: list[tuple[str, str]] | None = None  # (surface, key), longest first
_NOUN_SURFACES: dict[str, str] | None = None  # surface -> key


def _verb_form_index() -> dict[str, list[tuple[str, Tense, Polarity, Politeness]]]:
    global _VERB_FORMS
    if _VERB_FORMS is None:
        index: dict[str, list[tuple[str, Tense, Polarity, Politeness]]] = {}
        for entry in VERBS:
            for tense, polarity, politeness in itertools.product(
                Tense, Polarity, Politeness
            ):
                form = conjugate(entry.key, tense, polarity, politeness)
                index.setdefault(form, []).append(
                    (entry.key, tense, polarity, politeness)
                )
        _VERB_FORMS = index
    return _VERB_FORMS


def _time_surfaces() -> list[tuple[str, str]]:
    global _TIME_SURFACES
    if _TIME_SURFACES is None:
        _TIME_SURFACES = sorted(
            ((t.japanese, t.key) for t in TIME_BY_KEY.values()),
            key=lambda pair: -len(pair[0]),
        )
    return _TIME_SURFACES


def _noun_surfaces() -> dict[str, str]:
    global _NOUN_SURFACES
    if _NOUN_SURFACES is None:
        surfaces: dict[str, str] = {}
        for noun in NOUNS:
            if noun.japanese in surfaces and surfaces[noun.japanese] != noun.key:
                raise ValueError(
                    f"duplicate noun surface {noun.japanese!r}: "
                    f"{surfaces[noun.japanese]!r} vs {noun.key!r}"
                )
            surfaces[noun.japanese] = noun.key
        _NOUN_SURFACES = surfaces
    return _NOUN_SURFACES


def _lookup_filler(span: str) -> str | Unknown | None:
    """Map a surface span to a lexicon key or an Unknown word."""
    key = _noun_surfaces().get(span)
    if key is not None:
        return key
    if span and all(c in _KATAKANA_SET for c in span):
        return Unknown(katakana=span)
    return None


def extract_sentence(sentence: str) -> Meaning | None:
    """Extract a Meaning from a Japanese sentence, or None if it does not
    exactly match the v0.1 surface grammar."""
    sentence = sentence.strip()
    if sentence.endswith("か。"):
        mood = Mood.INTERROGATIVE
        body = sentence[: -len("か。")]
    elif sentence.endswith("。"):
        mood = Mood.DECLARATIVE
        body = sentence[:-1]
    else:
        return None
    if not body:
        return None

    # Verb: longest conjugated-form suffix; ambiguous forms are rejected.
    index = _verb_form_index()
    candidates = [form for form in index if body.endswith(form)]
    if not candidates:
        return None
    form = max(candidates, key=len)
    parses = {tuple(p) for p in index[form]}
    if len(parses) != 1:
        return None  # ambiguous conjugated form
    verb, tense, polarity, politeness = next(iter(parses))

    # Prefix: time word, then slot fillers with particles, canonical order.
    prefix = body[: -len(form)]
    slots: dict[str, str | Unknown] = {}
    pos = 0
    for surface, key in _time_surfaces():
        if prefix.startswith(surface):
            slots["time"] = key
            pos = len(surface)
            break
    for slot, particle in _SLOT_PARTICLES:
        idx = prefix.find(particle, pos)
        if idx == -1:
            continue
        span = prefix[pos:idx]
        if not span or any(c in _PARTICLES for c in span):
            return None
        filler = _lookup_filler(span)
        if filler is None:
            return None
        slots[slot] = filler
        pos = idx + 1
    if pos != len(prefix):
        return None  # leftover unparsed text

    meaning = Meaning(
        verb=verb,
        mood=mood,
        politeness=politeness,
        tense=tense,
        polarity=polarity,
        time=slots.get("time"),
        location=slots.get("location"),
        goal=slots.get("goal"),
        partner=slots.get("partner"),
        object=slots.get("object"),
    )
    # Verification: the extracted meaning must re-realize to the exact
    # input string. This makes extraction lossless by construction.
    if realize(encode(meaning)) != sentence:
        return None
    return meaning


def extract_lines(
    lines: Iterable[str],
) -> tuple[list[Meaning], dict[str, int]]:
    """Extract meanings from sentences, deduplicated, with rejection stats."""
    stats = {
        "total": 0,
        "extracted": 0,
        "unique": 0,
        "rejected": 0,
        "with_unknown_word": 0,
    }
    seen: set[tuple] = set()
    meanings: list[Meaning] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        stats["total"] += 1
        meaning = extract_sentence(line)
        if meaning is None:
            stats["rejected"] += 1
            continue
        stats["extracted"] += 1
        if any(
            isinstance(f, Unknown)
            for f in (meaning.time, meaning.location, meaning.goal,
                      meaning.partner, meaning.object)
        ):
            stats["with_unknown_word"] += 1
        key = meaning_key(meaning)
        if key in seen:
            continue
        seen.add(key)
        meanings.append(meaning)
    stats["unique"] = len(meanings)
    return meanings, stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="txt (one sentence per line) or jsonl")
    parser.add_argument("--input-format", choices=["txt", "jsonl"], default="txt")
    parser.add_argument("--field", default="text",
                        help="jsonl field holding the sentence")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.input_format == "txt":
        lines = args.input.read_text(encoding="utf-8").splitlines()
    else:
        lines = [
            json.loads(line)[args.field]
            for line in args.input.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    meanings, stats = extract_lines(lines)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "extracted.jsonl").open("w", encoding="utf-8") as f:
        for meaning in meanings:
            f.write(json.dumps(make_record(meaning), ensure_ascii=False) + "\n")
    with (args.out_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
