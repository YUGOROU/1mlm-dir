"""Input-level contradiction auto-correction (v0.2).

This module implements the decided input policies on INPUT paths only
(chat frame building, future input APIs), before encoding:

- Tense vs time-word contradiction: the time word's orientation WINS and
  the frame tense is corrected (past-oriented word forces past tense,
  future-oriented forces non-past; neutral words never conflict).
- Slot violations (a slot the verb does not allow, a filler the slot does
  not allow, an unknown key): the offending slot/modifier is DROPPED and
  reported.

Every rewrite is reported as a Correction so the UI can notify what was
changed. encode() stays strict; this module is the only place that
rewrites a Meaning. Generation is never touched: the model's own output
is inspected by eval/constraints.check_meaning, not corrected here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .lexicon import (
    ADJ_BY_KEY,
    ADVERB_BY_KEY,
    COUNTER_BY_KEY,
    NOUN_BY_KEY,
    SLOT_FILLERS,
    TIME_BY_KEY,
    TIME_ORIENTATION,
    VERB_BY_KEY,
    VERB_OBJECT_FILLERS,
    VERB_SLOTS,
)
from .schema import Meaning, Tense, Unknown


@dataclass(frozen=True)
class Correction:
    """One automatic rewrite applied to an input Meaning."""

    field: str
    before: str
    after: str
    reason: str


def filler_known(slot: str, value: str) -> bool:
    """Whether a lexicon-key filler exists (used by partial input paths)."""
    table = TIME_BY_KEY if slot == "time" else NOUN_BY_KEY
    return value in table


def correct_tense_for_time(
    tense: Tense, time: str | Unknown | None
) -> tuple[Tense, Correction | None]:
    """Apply the decided policy: the time word's orientation wins."""
    if time is None or isinstance(time, Unknown):
        return tense, None
    orientation = TIME_ORIENTATION.get(time)
    if orientation == "past" and tense is not Tense.PAST:
        return Tense.PAST, Correction(
            field="tense",
            before=tense.value,
            after=Tense.PAST.value,
            reason=f"time word {time!r} is past-oriented; tense corrected to past",
        )
    if orientation == "future" and tense is not Tense.NONPAST:
        return Tense.NONPAST, Correction(
            field="tense",
            before=tense.value,
            after=Tense.NONPAST.value,
            reason=f"time word {time!r} is future-oriented; tense corrected to nonpast",
        )
    return tense, None


def normalize(meaning: Meaning) -> tuple[Meaning, list[Correction]]:
    """Auto-correct a complete input Meaning; return it with corrections."""
    corrections: list[Correction] = []
    m = meaning

    # Unknown time word: drop it (the encoder would reject it otherwise).
    if m.time is not None and not isinstance(m.time, Unknown) and m.time not in TIME_BY_KEY:
        corrections.append(
            Correction(
                field="time",
                before=str(m.time),
                after="",
                reason=f"unknown time word key {m.time!r}; time slot dropped",
            )
        )
        m = replace(m, time=None)

    # Tense vs time word: the time word wins.
    new_tense, corr = correct_tense_for_time(m.tense, m.time)
    if corr is not None:
        corrections.append(corr)
        m = replace(m, tense=new_tense)

    if m.pred_adj is not None:
        # Predicative sentence: the schema guarantees the shape; the only
        # correctable contradiction was tense/time, handled above.
        return m, corrections

    verb = m.verb
    if verb not in VERB_BY_KEY:
        # Unknown verb: not a contradiction; leave it for the encoder.
        return m, corrections

    allowed_slots = VERB_SLOTS.get(verb, ())
    updates: dict[str, Any] = {}
    for slot in ("location", "goal", "partner", "object"):
        filler = getattr(m, slot)
        if filler is None:
            continue
        drop_reason: str | None = None
        if slot not in allowed_slots:
            drop_reason = f"verb {verb!r} does not allow slot {slot!r}"
        elif not isinstance(filler, Unknown):
            if filler not in NOUN_BY_KEY:
                drop_reason = f"unknown {slot} key {filler!r}"
            else:
                allowed = SLOT_FILLERS[slot]
                if slot == "object":
                    allowed = VERB_OBJECT_FILLERS.get(verb, allowed)
                if filler not in allowed:
                    drop_reason = (
                        f"{filler!r} is not an allowed filler for slot {slot!r} "
                        f"of verb {verb!r}"
                    )
        if drop_reason is not None:
            corrections.append(
                Correction(
                    field=slot,
                    before=str(filler),
                    after="",
                    reason=f"{drop_reason}; slot dropped",
                )
            )
            updates[slot] = None
            updates[f"{slot}_adj"] = None
            if slot == "object":
                updates["object_count"] = None
                updates["object_counter"] = None
            continue
        adj = getattr(m, f"{slot}_adj")
        if adj is not None and adj not in ADJ_BY_KEY:
            corrections.append(
                Correction(
                    field=f"{slot}_adj",
                    before=adj,
                    after="",
                    reason=f"unknown adjective key {adj!r}; modifier dropped",
                )
            )
            updates[f"{slot}_adj"] = None

    # Object counter key check (only when the object slot survives).
    object_survives = updates.get("object", m.object) is not None
    if m.object_count is not None and object_survives:
        if m.object_counter not in COUNTER_BY_KEY:
            corrections.append(
                Correction(
                    field="object_counter",
                    before=str(m.object_counter),
                    after="",
                    reason=f"unknown counter key {m.object_counter!r}; counter dropped",
                )
            )
            updates["object_count"] = None
            updates["object_counter"] = None

    if m.adverb is not None and m.adverb not in ADVERB_BY_KEY:
        corrections.append(
            Correction(
                field="adverb",
                before=m.adverb,
                after="",
                reason=f"unknown adverb key {m.adverb!r}; adverb dropped",
            )
        )
        updates["adverb"] = None

    if updates:
        m = replace(m, **updates)
    return m, corrections
