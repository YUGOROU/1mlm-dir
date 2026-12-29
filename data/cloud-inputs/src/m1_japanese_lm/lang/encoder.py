"""Encoder: Meaning -> artificial-language token sequence (v0.2).

The token grammar is fixed-order and fully explicit. Two sentence types:

    verb_sentence := mood politeness tense polarity slot* adv_slot? verb_slot @end
    pred_sentence := mood politeness tense polarity time_slot? topic_slot pred_slot @end
    mood       := @decl | @int
    politeness := @plain | @polite
    tense      := @past | @nonpast
    polarity   := @pos | @neg
    slot       := time_slot | loc_slot | goal_slot | with_slot | obj_slot
                  （動詞文ではこの順序に固定。parser は順序違反を拒否する）
    time_slot  := @time filler
    loc_slot   := @loc  modifier? filler
    goal_slot  := @goal modifier? filler
    with_slot  := @with modifier? filler
    obj_slot   := @obj  modifier? filler counter?
    modifier   := a:<adj-key>
    counter    := num:<n> c:<key>          (n = 1..10)
    adv_slot   := @adv adv:<key>
    topic_slot := @topic filler
    pred_slot  := @pred a:<adj-key>
    verb_slot  := @v v:<verb-key>
    filler     := time:<key> | n:<key> | @x_beg uk:<char>+ @x_end

Every feature of the Meaning maps to exactly one token (or one spelled
sequence for Unknown words), so encoding is lossless and parse() is its
exact inverse. The encoder is strict: contradiction auto-correction lives
in lang/validate.py (normalize), not here.
"""

from __future__ import annotations

from .lexicon import (
    ADJ_BY_KEY,
    ADVERB_BY_KEY,
    COUNTER_BY_KEY,
    NOUN_BY_KEY,
    TIME_BY_KEY,
    VERB_BY_KEY,
)
from .schema import Meaning, Unknown
from .vocabulary import KATAKANA_CHARS

_MOOD_TOKEN = {"declarative": "@decl", "interrogative": "@int"}
_POLITENESS_TOKEN = {"plain": "@plain", "polite": "@polite"}
_TENSE_TOKEN = {"past": "@past", "nonpast": "@nonpast"}
_POLARITY_TOKEN = {"affirmative": "@pos", "negative": "@neg"}

_KATAKANA_SET = frozenset(KATAKANA_CHARS)


def _encode_filler(filler: str | Unknown, slot: str) -> list[str]:
    if isinstance(filler, Unknown):
        tokens = ["@x_beg"]
        for char in filler.katakana:
            if char not in _KATAKANA_SET:
                raise ValueError(
                    f"character {char!r} is not in the katakana chart; "
                    "unknown words must be spelled with chart characters"
                )
            tokens.append(f"uk:{char}")
        tokens.append("@x_end")
        return tokens
    if slot == "time":
        if filler not in TIME_BY_KEY:
            raise ValueError(f"unknown time word key: {filler!r}")
        return [f"time:{filler}"]
    if filler not in NOUN_BY_KEY:
        raise ValueError(f"unknown noun key: {filler!r}")
    return [f"n:{filler}"]


def _encode_adj(adj_key: str) -> str:
    if adj_key not in ADJ_BY_KEY:
        raise ValueError(f"unknown adjective key: {adj_key!r}")
    return f"a:{adj_key}"


def encode(meaning: Meaning) -> list[str]:
    """Encode a Meaning as a token sequence."""
    tokens = [
        _MOOD_TOKEN[meaning.mood.value],
        _POLITENESS_TOKEN[meaning.politeness.value],
        _TENSE_TOKEN[meaning.tense.value],
        _POLARITY_TOKEN[meaning.polarity.value],
    ]

    if meaning.pred_adj is not None:
        # Predicative-adjective sentence: time? topic pred @end
        if meaning.time is not None:
            tokens.append("@time")
            tokens.extend(_encode_filler(meaning.time, "time"))
        tokens.append("@topic")
        tokens.extend(_encode_filler(meaning.topic, "topic"))  # type: ignore[arg-type]
        tokens.append("@pred")
        tokens.append(_encode_adj(meaning.pred_adj))
        tokens.append("@end")
        return tokens

    # Verb sentence.
    if meaning.verb not in VERB_BY_KEY:
        raise ValueError(f"unknown verb key: {meaning.verb!r}")
    for slot, marker in (
        ("time", "@time"),
        ("location", "@loc"),
        ("goal", "@goal"),
        ("partner", "@with"),
        ("object", "@obj"),
    ):
        filler = getattr(meaning, slot)
        if filler is None:
            continue
        tokens.append(marker)
        if slot != "time":
            adj = getattr(meaning, f"{slot}_adj")
            if adj is not None:
                tokens.append(_encode_adj(adj))
        tokens.extend(_encode_filler(filler, slot))
        if slot == "object" and meaning.object_count is not None:
            tokens.append(f"num:{meaning.object_count}")
            counter = meaning.object_counter
            if counter not in COUNTER_BY_KEY:
                raise ValueError(f"unknown counter key: {counter!r}")
            tokens.append(f"c:{counter}")
    if meaning.adverb is not None:
        if meaning.adverb not in ADVERB_BY_KEY:
            raise ValueError(f"unknown adverb key: {meaning.adverb!r}")
        tokens.append("@adv")
        tokens.append(f"adv:{meaning.adverb}")
    tokens.append("@v")
    tokens.append(f"v:{meaning.verb}")
    tokens.append("@end")
    return tokens
