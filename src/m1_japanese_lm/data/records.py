"""Dataset records: Meaning <-> dict serialization and JSONL record building.

Record format (one utterance per line, see docs/data-design-v0.1.md section 4.3):

    {"meaning": {...}, "tokens": [...], "token_ids": [...], "japanese": "..."}

`meaning` is the master data (D2); `tokens`/`token_ids` are its encoding
(D1); `japanese` is the realizer output, kept for verification.

v0.2: the meaning dict carries the new fields (pred_adj, topic, per-slot
adjectives, adverb, object counter). Fields absent from older records
default to None, so v0.1 records still load.
"""

from __future__ import annotations

from typing import Any

from ..lang.encoder import encode
from ..lang.realizer import realize_meaning
from ..lang.schema import Meaning, Mood, Polarity, Politeness, Tense, Unknown
from ..lang.vocabulary import encode_ids

_LANGUAGE_VERSION = "artificial-language-v0.2"


def meaning_to_dict(meaning: Meaning) -> dict[str, Any]:
    def filler_to_json(filler: str | Unknown | None) -> Any:
        if filler is None:
            return None
        if isinstance(filler, Unknown):
            return {"unknown": filler.katakana}
        return filler

    return {
        "verb": meaning.verb,
        "pred_adj": meaning.pred_adj,
        "mood": meaning.mood.value,
        "politeness": meaning.politeness.value,
        "tense": meaning.tense.value,
        "polarity": meaning.polarity.value,
        "time": filler_to_json(meaning.time),
        "topic": filler_to_json(meaning.topic),
        "location": filler_to_json(meaning.location),
        "goal": filler_to_json(meaning.goal),
        "partner": filler_to_json(meaning.partner),
        "object": filler_to_json(meaning.object),
        "location_adj": meaning.location_adj,
        "goal_adj": meaning.goal_adj,
        "partner_adj": meaning.partner_adj,
        "object_adj": meaning.object_adj,
        "adverb": meaning.adverb,
        "object_count": meaning.object_count,
        "object_counter": meaning.object_counter,
    }


def _filler_from_json(value: Any) -> str | Unknown | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return Unknown(katakana=value["unknown"])
    return value


def meaning_from_dict(data: dict[str, Any]) -> Meaning:
    return Meaning(
        verb=data.get("verb"),
        pred_adj=data.get("pred_adj"),
        mood=Mood(data["mood"]),
        politeness=Politeness(data["politeness"]),
        tense=Tense(data["tense"]),
        polarity=Polarity(data["polarity"]),
        time=_filler_from_json(data.get("time")),
        topic=_filler_from_json(data.get("topic")),
        location=_filler_from_json(data.get("location")),
        goal=_filler_from_json(data.get("goal")),
        partner=_filler_from_json(data.get("partner")),
        object=_filler_from_json(data.get("object")),
        location_adj=data.get("location_adj"),
        goal_adj=data.get("goal_adj"),
        partner_adj=data.get("partner_adj"),
        object_adj=data.get("object_adj"),
        adverb=data.get("adverb"),
        object_count=data.get("object_count"),
        object_counter=data.get("object_counter"),
    )


def meaning_key(meaning: Meaning) -> tuple:
    """Hashable identity of a Meaning, used for cross-split dedup."""
    return (
        meaning.verb,
        meaning.pred_adj,
        meaning.mood,
        meaning.politeness,
        meaning.tense,
        meaning.polarity,
        meaning.time,
        meaning.topic,
        meaning.location,
        meaning.goal,
        meaning.partner,
        meaning.object,
        meaning.location_adj,
        meaning.goal_adj,
        meaning.partner_adj,
        meaning.object_adj,
        meaning.adverb,
        meaning.object_count,
        meaning.object_counter,
    )


def make_record(meaning: Meaning) -> dict[str, Any]:
    tokens = encode(meaning)
    return {
        "meaning": meaning_to_dict(meaning),
        "tokens": tokens,
        "token_ids": encode_ids(tokens),
        "japanese": realize_meaning(meaning),
    }


def language_version() -> str:
    return _LANGUAGE_VERSION
