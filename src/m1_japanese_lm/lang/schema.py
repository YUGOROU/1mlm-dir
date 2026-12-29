"""Meaning representation for the artificial language v0.1.

A Meaning is a frame-centered, structured representation of an utterance in
the daily-conversation domain (food/drink, schedules). It is the "common
semantic data" that every candidate language in the RL search (design doc
section 4) must be able to express losslessly.

Design constraints (from docs/1m-japanese-lm-design-v0.1.md):
- The encoder (Meaning -> tokens) must be lossless and exactly reversible
  by the parser (tokens -> Meaning).
- The realizer (tokens -> Japanese) may use only the dictionary and
  explicit rules; it must not supply meaning on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias


class Mood(str, Enum):
    """Sentence mood. v0.1 supports declaratives and yes/no interrogatives."""

    DECLARATIVE = "declarative"
    INTERROGATIVE = "interrogative"


class Politeness(str, Enum):
    PLAIN = "plain"
    POLITE = "polite"


class Tense(str, Enum):
    """Japanese grammatical tense: past vs non-past.

    Future meaning is expressed with a time adverb + non-past, exactly as in
    Japanese, so no separate future value exists.
    """

    PAST = "past"
    NONPAST = "nonpast"


class Polarity(str, Enum):
    AFFIRMATIVE = "affirmative"
    NEGATIVE = "negative"


@dataclass(frozen=True)
class Unknown:
    """A reversible out-of-vocabulary word, spelled in katakana.

    Proper nouns and other unknown words are spelled character-by-character
    between @x_beg and @x_end tokens, so they round-trip exactly.
    """

    katakana: str

    def __post_init__(self) -> None:
        if not self.katakana:
            raise ValueError("Unknown word must not be empty")


Filler: TypeAlias = str | Unknown
"""A slot filler: a lexicon key (str) or an Unknown word."""


@dataclass(frozen=True)
class Meaning:
    """A single utterance's meaning (v0.2).

    Two sentence types share this structure:

    - verb sentence: ``verb`` is set, ``pred_adj``/``topic`` are None.
      Slots appear in fixed order (time, location, goal, partner, object),
      each noun slot may carry an attributive adjective ``*_adj``, the
      object slot may carry a counter (``object_count``/``object_counter``),
      and an optional ``adverb`` modifies the verb.
    - predicative-adjective sentence: ``pred_adj`` is set, ``verb`` is None.
      ``topic`` is required and only the ``time`` slot may accompany it.

    Every feature maps to exactly one token (or one spelled sequence for
    Unknown words), which keeps the grammar trivial to learn and the
    encoder/parser exactly inverse.
    """

    verb: str | None = None
    pred_adj: str | None = None
    mood: Mood = Mood.DECLARATIVE
    politeness: Politeness = Politeness.PLAIN
    tense: Tense = Tense.NONPAST
    polarity: Polarity = Polarity.AFFIRMATIVE
    time: Filler | None = None
    topic: Filler | None = None
    location: Filler | None = None
    goal: Filler | None = None
    partner: Filler | None = None
    object: Filler | None = None
    location_adj: str | None = None
    goal_adj: str | None = None
    partner_adj: str | None = None
    object_adj: str | None = None
    adverb: str | None = None
    object_count: int | None = None
    object_counter: str | None = None

    def __post_init__(self) -> None:
        # Exactly one sentence type: verb sentence or predicative sentence.
        if (self.verb is None) == (self.pred_adj is None):
            raise ValueError("exactly one of verb / pred_adj must be set")
        for name in ("verb", "pred_adj"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{name} must be a non-empty lexicon key")
        for name in ("time", "topic", "location", "goal", "partner", "object"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, (str, Unknown)):
                raise ValueError(f"{name} must be a lexicon key, Unknown, or None")
            if isinstance(value, str) and not value:
                raise ValueError(f"{name} must not be an empty string")
        for name in ("location_adj", "goal_adj", "partner_adj", "object_adj", "adverb"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{name} must be a non-empty lexicon key or None")

        if self.pred_adj is not None:
            # Predicative sentence: topic required, only time may accompany.
            if self.topic is None:
                raise ValueError("predicative sentence requires a topic")
            for name in (
                "location", "goal", "partner", "object",
                "location_adj", "goal_adj", "partner_adj", "object_adj",
                "adverb", "object_count", "object_counter",
            ):
                if getattr(self, name) is not None:
                    raise ValueError(f"predicative sentence does not allow {name}")
        else:
            # Verb sentence: no topic; counter requires an object.
            if self.topic is not None:
                raise ValueError("verb sentence does not allow a topic")
            if (self.object_count is None) != (self.object_counter is None):
                raise ValueError("object_count and object_counter must be set together")
            if self.object_count is not None:
                if self.object is None:
                    raise ValueError("a counter requires an object filler")
                if not isinstance(self.object_count, int) or not 1 <= self.object_count <= 10:
                    raise ValueError("object_count must be an int in 1..10")
