"""Rule-based semantic constraint checker for the artificial language v0.1.

Every check is derived from the public lexicon tables (VERB_SLOTS,
SLOT_FILLERS, VERB_OBJECT_FILLERS, TIME_ORIENTATION) -- the same tables
the Track A sampler samples under. Consequently, sampler-generated data
must produce zero violations; a test enforces this. The checker adds no
knowledge beyond the lexicon: it measures whether a token sequence
(typically model-generated) respects the language's own semantic rules.

Unknown (spelled-out) fillers are part of the language -- the encoder
accepts them in any slot -- so they are exempt from filler-membership
checks but still subject to the slot-allowed check.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..lang.lexicon import (
    ADJ_BY_KEY,
    NOUN_BY_KEY,
    SLOT_FILLERS,
    TIME_BY_KEY,
    TIME_ORIENTATION,
    VERB_BY_KEY,
    VERB_OBJECT_FILLERS,
    VERB_SLOTS,
)
from ..lang.schema import Meaning, Tense, Unknown

CONSTRAINT_VERB_KNOWN = "verb_known"
CONSTRAINT_SLOT_ALLOWED = "slot_allowed"
CONSTRAINT_FILLER_KNOWN = "filler_known"
CONSTRAINT_FILLER_ALLOWED = "filler_allowed"
CONSTRAINT_TIME_TENSE = "time_tense_coherence"

CONSTRAINT_IDS: tuple[str, ...] = (
    CONSTRAINT_VERB_KNOWN,
    CONSTRAINT_SLOT_ALLOWED,
    CONSTRAINT_FILLER_KNOWN,
    CONSTRAINT_FILLER_ALLOWED,
    CONSTRAINT_TIME_TENSE,
)


@dataclass(frozen=True)
class Violation:
    """One breached semantic constraint of the artificial language."""

    constraint: str
    message: str


def _check_filler(slot: str, filler: str, verb: str) -> list[Violation]:
    """Membership checks for a lexicon-key filler (Unknown handled by caller)."""
    table = TIME_BY_KEY if slot == "time" else NOUN_BY_KEY
    if filler not in table:
        return [
            Violation(
                CONSTRAINT_FILLER_KNOWN,
                f"unknown {slot} key: {filler!r}",
            )
        ]
    allowed = SLOT_FILLERS[slot]
    if slot == "object":
        # Per-verb object fillers refine (override) the general slot table.
        allowed = VERB_OBJECT_FILLERS.get(verb, allowed)
    if filler not in allowed:
        return [
            Violation(
                CONSTRAINT_FILLER_ALLOWED,
                f"{filler!r} is not an allowed filler for slot {slot!r} "
                f"of verb {verb!r}",
            )
        ]
    return []


def _check_time_tense(meaning: Meaning, verb: str) -> list[Violation]:
    """Time-word/tense coherence (shared by both sentence types)."""
    violations: list[Violation] = []
    time = meaning.time
    if time is not None and not isinstance(time, Unknown):
        violations.extend(_check_filler("time", time, verb))
        orientation = TIME_ORIENTATION.get(time)
        if orientation == "past" and meaning.tense is not Tense.PAST:
            violations.append(
                Violation(
                    CONSTRAINT_TIME_TENSE,
                    f"time word {time!r} is past-oriented but tense is "
                    f"{meaning.tense.value}",
                )
            )
        elif orientation == "future" and meaning.tense is not Tense.NONPAST:
            violations.append(
                Violation(
                    CONSTRAINT_TIME_TENSE,
                    f"time word {time!r} is future-oriented but tense is "
                    f"{meaning.tense.value}",
                )
            )
    return violations


def check_meaning(meaning: Meaning) -> list[Violation]:
    """Return every semantic-constraint violation of a parsed Meaning."""
    violations: list[Violation] = []

    if meaning.pred_adj is not None:
        # Predicative-adjective sentence (v0.2): the schema guarantees the
        # shape; check key membership and time/tense coherence.
        if meaning.pred_adj not in ADJ_BY_KEY:
            violations.append(
                Violation(
                    CONSTRAINT_FILLER_KNOWN,
                    f"unknown adjective key: {meaning.pred_adj!r}",
                )
            )
        topic = meaning.topic
        if topic is not None and not isinstance(topic, Unknown) and topic not in NOUN_BY_KEY:
            violations.append(
                Violation(CONSTRAINT_FILLER_KNOWN, f"unknown topic key: {topic!r}")
            )
        violations.extend(_check_time_tense(meaning, verb=""))
        return violations

    verb = meaning.verb

    if verb not in VERB_BY_KEY:
        violations.append(
            Violation(CONSTRAINT_VERB_KNOWN, f"unknown verb key: {verb!r}")
        )
    allowed_slots = VERB_SLOTS.get(verb, ())

    for slot in ("location", "goal", "partner", "object"):
        filler = getattr(meaning, slot)
        if filler is None:
            continue
        if slot not in allowed_slots:
            violations.append(
                Violation(
                    CONSTRAINT_SLOT_ALLOWED,
                    f"verb {verb!r} does not allow slot {slot!r}",
                )
            )
        if isinstance(filler, Unknown):
            continue  # spelled-out words are exempt from membership checks
        violations.extend(_check_filler(slot, filler, verb))

    time = meaning.time
    violations.extend(_check_time_tense(meaning, verb))

    return violations
