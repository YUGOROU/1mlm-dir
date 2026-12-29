"""Parser: artificial-language token sequence -> Meaning (v0.2).

The exact inverse of encoder.encode(). Malformed input raises ValueError;
the parser accepts only the canonical fixed-order grammar, so any token
sequence it accepts decodes to exactly one Meaning.

Two sentence types (see encoder.py for the full grammar):
- verb sentence: slots in fixed order, optional attributive adjectives,
  an optional object counter, an optional adverb, then @v v:<key> @end.
- predicative sentence: optional @time, then @topic filler @pred a:<key> @end.
"""

from __future__ import annotations

from .schema import Meaning, Mood, Polarity, Politeness, Tense, Unknown

_MOOD_FROM_TOKEN = {"@decl": Mood.DECLARATIVE, "@int": Mood.INTERROGATIVE}
_POLITENESS_FROM_TOKEN = {"@plain": Politeness.PLAIN, "@polite": Politeness.POLITE}
_TENSE_FROM_TOKEN = {"@past": Tense.PAST, "@nonpast": Tense.NONPAST}
_POLARITY_FROM_TOKEN = {"@pos": Polarity.AFFIRMATIVE, "@neg": Polarity.NEGATIVE}

_NOUN_SLOT_MARKERS = (
    ("@loc", "location"),
    ("@goal", "goal"),
    ("@with", "partner"),
    ("@obj", "object"),
)


class _Cursor:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def next(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None:
            raise ValueError("unexpected end of token sequence")
        if expected is not None and tok != expected:
            raise ValueError(f"expected {expected!r}, got {tok!r}")
        self.pos += 1
        return tok

    def expect_one_of(self, options: dict[str, object]) -> object:
        tok = self.peek()
        if tok not in options:
            raise ValueError(f"expected one of {sorted(options)}, got {tok!r}")
        self.pos += 1
        return options[tok]

    def at_end(self) -> bool:
        return self.pos >= len(self.tokens)


def _parse_filler(cursor: _Cursor, slot: str) -> str | Unknown:
    tok = cursor.next()
    if tok == "@x_beg":
        chars: list[str] = []
        while True:
            tok = cursor.next()
            if tok == "@x_end":
                break
            if not tok.startswith("uk:"):
                raise ValueError(f"expected uk:<char> or @x_end, got {tok!r}")
            chars.append(tok[3:])
        if not chars:
            raise ValueError("empty unknown word")
        return Unknown(katakana="".join(chars))
    prefix = "time:" if slot == "time" else "n:"
    if not tok.startswith(prefix):
        raise ValueError(f"expected a {slot} filler ({prefix}<key>), got {tok!r}")
    key = tok[len(prefix):]
    if not key:
        raise ValueError(f"empty {slot} filler key")
    return key


def _parse_key_token(cursor: _Cursor, prefix: str, what: str) -> str:
    tok = cursor.next()
    if not tok.startswith(prefix) or not tok[len(prefix):]:
        raise ValueError(f"expected {prefix}<key> ({what}), got {tok!r}")
    return tok[len(prefix):]


def parse(tokens: list[str]) -> Meaning:
    """Parse a token sequence back into a Meaning."""
    cursor = _Cursor(tokens)

    mood = cursor.expect_one_of(_MOOD_FROM_TOKEN)
    politeness = cursor.expect_one_of(_POLITENESS_FROM_TOKEN)
    tense = cursor.expect_one_of(_TENSE_FROM_TOKEN)
    polarity = cursor.expect_one_of(_POLARITY_FROM_TOKEN)

    common = {
        "mood": mood,
        "politeness": politeness,
        "tense": tense,
        "polarity": polarity,
    }

    # Optional time slot comes first in both sentence types.
    time: str | Unknown | None = None
    if cursor.peek() == "@time":
        cursor.next()
        time = _parse_filler(cursor, "time")

    if cursor.peek() == "@topic":
        # Predicative-adjective sentence.
        cursor.next()
        topic = _parse_filler(cursor, "topic")
        cursor.next("@pred")
        pred_adj = _parse_key_token(cursor, "a:", "predicative adjective")
        cursor.next("@end")
        if not cursor.at_end():
            raise ValueError(f"trailing tokens after @end: {cursor.tokens[cursor.pos:]}")
        return Meaning(
            pred_adj=pred_adj,
            topic=topic,
            time=time,
            **common,  # type: ignore[arg-type]
        )

    # Verb sentence: noun slots in fixed order, with optional modifiers.
    slots: dict[str, str | Unknown] = {}
    adjs: dict[str, str] = {}
    object_count: int | None = None
    object_counter: str | None = None
    for marker, slot in _NOUN_SLOT_MARKERS:
        if cursor.peek() != marker:
            continue
        cursor.next()
        if cursor.peek() is not None and cursor.peek().startswith("a:"):  # type: ignore[union-attr]
            adjs[slot] = _parse_key_token(cursor, "a:", "attributive adjective")
        slots[slot] = _parse_filler(cursor, slot)
        if slot == "object" and cursor.peek() is not None and cursor.peek().startswith("num:"):  # type: ignore[union-attr]
            num_token = cursor.next()
            try:
                object_count = int(num_token[4:])
            except ValueError:
                raise ValueError(f"invalid counter number token: {num_token!r}") from None
            if not 1 <= object_count <= 10:
                raise ValueError(f"counter number out of range 1..10: {num_token!r}")
            object_counter = _parse_key_token(cursor, "c:", "counter")

    adverb: str | None = None
    if cursor.peek() == "@adv":
        cursor.next()
        adverb = _parse_key_token(cursor, "adv:", "adverb")

    cursor.next("@v")
    verb = _parse_key_token(cursor, "v:", "verb")

    cursor.next("@end")
    if not cursor.at_end():
        raise ValueError(f"trailing tokens after @end: {cursor.tokens[cursor.pos:]}")

    return Meaning(
        verb=verb,
        time=time,
        location=slots.get("location"),
        goal=slots.get("goal"),
        partner=slots.get("partner"),
        object=slots.get("object"),
        location_adj=adjs.get("location"),
        goal_adj=adjs.get("goal"),
        partner_adj=adjs.get("partner"),
        object_adj=adjs.get("object"),
        adverb=adverb,
        object_count=object_count,
        object_counter=object_counter,
        **common,  # type: ignore[arg-type]
    )
