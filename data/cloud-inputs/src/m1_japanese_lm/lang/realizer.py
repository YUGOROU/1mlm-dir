"""Realizer: artificial-language tokens -> Japanese surface (v0.2).

The realizer is deliberately dumb: it parses the token sequence, looks up
the dictionary (lexicon.py), and applies the explicit rules below. It
contains no knowledge beyond the dictionary and these rules, and it never
adds meaning that is not present in the token stream (design doc
sections 1 and 6).

Explicit surface rules:
- Verb sentence slot order: time, location, goal, partner, object, adverb,
  verb (fixed).
- Particles: location + で, goal + に, partner + と, object + を; time
  adverbs take no particle.
- Attributive adjective (v0.2): placed before the noun it modifies.
  i-adjective: おいしい + ラーメン; na-adjective: 静か + な + 公園.
- Object counter (v0.2): realized after the object particle as
  <digit><counter>, e.g. コーヒーを2杯. Only the object slot carries counters.
- Adverb (v0.2): placed immediately before the verb; と is inserted when
  the dictionary entry's takes_to flag is set (ゆっくりと歩く).
- Predicative sentence (v0.2): [time] topic + は + conjugated adjective.
  The adjective is conjugated by conjugator.conjugate_adjective (copula
  included in the conjugation tables).
- Verb: conjugated by conjugator.conjugate from the @past/@nonpast,
  @pos/@neg, @plain/@polite tokens.
- Sentence end: declarative -> 「。」, interrogative -> 「か。」
- Unknown words: realized as their katakana spelling, unchanged.
"""

from __future__ import annotations

from .conjugator import conjugate, conjugate_adjective
from .lexicon import ADJ_BY_KEY, ADVERB_BY_KEY, COUNTER_BY_KEY, NOUN_BY_KEY, TIME_BY_KEY
from .parser import parse
from .schema import Meaning, Mood, Unknown

_PARTICLE = {
    "location": "で",
    "goal": "に",
    "partner": "と",
    "object": "を",
}


def _surface(filler: str | Unknown, slot: str) -> str:
    if isinstance(filler, Unknown):
        return filler.katakana
    table = TIME_BY_KEY if slot == "time" else NOUN_BY_KEY
    entry = table.get(filler)
    if entry is None:
        raise ValueError(f"unknown {slot} key: {filler!r}")
    return entry.japanese


def _adjective_surface(adj_key: str) -> str:
    """Attributive form of an adjective (v0.2)."""
    entry = ADJ_BY_KEY.get(adj_key)
    if entry is None:
        raise ValueError(f"unknown adjective key: {adj_key!r}")
    if entry.conjugation == "na":
        return entry.japanese + "な"
    return entry.japanese


def _noun_phrase(meaning: Meaning, slot: str) -> str:
    """Surface of a noun slot filler with its optional attributive adjective."""
    filler = getattr(meaning, slot)
    phrase = _surface(filler, slot)  # type: ignore[arg-type]
    adj = getattr(meaning, f"{slot}_adj")
    if adj is not None:
        phrase = _adjective_surface(adj) + phrase
    return phrase


def realize_meaning(meaning: Meaning) -> str:
    """Realize an already-parsed Meaning as a Japanese sentence."""
    parts: list[str] = []
    if meaning.time is not None:
        parts.append(_surface(meaning.time, "time"))

    if meaning.pred_adj is not None:
        # Predicative-adjective sentence: [time] topic は <adj conjugated>.
        parts.append(_surface(meaning.topic, "topic") + "は")  # type: ignore[arg-type]
        parts.append(
            conjugate_adjective(
                meaning.pred_adj, meaning.tense, meaning.polarity, meaning.politeness
            )
        )
    else:
        for slot in ("location", "goal", "partner", "object"):
            if getattr(meaning, slot) is None:
                continue
            phrase = _noun_phrase(meaning, slot) + _PARTICLE[slot]
            if slot == "object" and meaning.object_count is not None:
                counter = COUNTER_BY_KEY.get(meaning.object_counter)  # type: ignore[arg-type]
                if counter is None:
                    raise ValueError(f"unknown counter key: {meaning.object_counter!r}")
                phrase += f"{meaning.object_count}{counter.japanese}"
            parts.append(phrase)
        if meaning.adverb is not None:
            entry = ADVERB_BY_KEY.get(meaning.adverb)
            if entry is None:
                raise ValueError(f"unknown adverb key: {meaning.adverb!r}")
            parts.append(entry.japanese + ("と" if entry.takes_to else ""))
        parts.append(
            conjugate(
                meaning.verb,  # type: ignore[arg-type]
                meaning.tense,
                meaning.polarity,
                meaning.politeness,
            )
        )

    sentence = "".join(parts)
    if meaning.mood is Mood.INTERROGATIVE:
        sentence += "か"
    return sentence + "。"


def realize(tokens: list[str]) -> str:
    """Realize a token sequence as a Japanese sentence."""
    return realize_meaning(parse(tokens))
