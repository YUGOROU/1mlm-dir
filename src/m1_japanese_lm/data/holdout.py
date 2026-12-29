"""Compositional holdout split of the artificial-language meaning space.

The sampler's support is finite but large (v0.2: ~10^10 distinct meanings
with the optional modifiers), so training on hundreds of millions of
tokens repeats meanings many times and leaves no unseen compositions to
evaluate generalization on. This module enumerates every feature pair the
grammar allows and holds out a seeded random fraction of pairs per family.
Any meaning containing a held-out pair is excluded from training and
reserved for held-out (unseen-composition) evaluation.

Pair families (v0.2):
- per slot (time/location/goal/partner/object): (verb, filler)
- "noun_adj": (noun, adjective) for attributive modification
- "pred": (adjective, topic noun) for predicative sentences
- "noun_counter": (noun, counter) for object counters
- "verb_adverb": (verb, adverb)

All tokens still appear in training in *other* combinations, so
generation-based evaluation on held-out prefixes remains possible. The
split is deterministic given (fraction, seed) and is persisted as JSON so
that data generation, cloud training, and local evaluation all use exactly
the same split.

Because the full v0.2 support is too large to enumerate, iter_meaning_space
enumerates the CORE support (verb sentences without optional modifiers,
plus all predicative sentences), and count_meaning_space computes the full
support size and its held-out partition exactly, analytically.
"""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass
from math import prod
from pathlib import Path

from ..lang.lexicon import (
    ADJECTIVES,
    ADVERBS,
    NOUNS,
    SLOT_FILLERS,
    TIME_BY_KEY,
    TIME_ORIENTATION,
    VERB_OBJECT_FILLERS,
    VERB_SLOTS,
    adjs_for_noun,
    counters_for_noun,
    topic_nouns_for_adj,
)
from ..lang.schema import Meaning, Mood, Polarity, Politeness, Tense, Unknown

SLOT_NAMES: tuple[str, ...] = ("time", "location", "goal", "partner", "object")
_NOUN_SLOTS: tuple[str, ...] = ("location", "goal", "partner", "object")
_ADVERB_KEYS: tuple[str, ...] = tuple(sorted(a.key for a in ADVERBS))
_N_FEATURE_COMBOS = 8  # mood x politeness x polarity (tense couples to time)


def enumerate_pairs() -> dict[str, list[tuple[str, str]]]:
    """Every feature pair co-occurring in some meaning, per family.

    Mirrors the sampler exactly: time is allowed for every verb; other
    slots only for verbs listing them in VERB_SLOTS; object fillers use
    the per-verb table with the general slot table as fallback; v0.2
    families use the ADJ_COMPAT / COUNTER_COMPAT tables.
    """
    pairs: dict[str, list[tuple[str, str]]] = {slot: [] for slot in SLOT_NAMES}
    for verb, slots in VERB_SLOTS.items():
        for time_key in TIME_BY_KEY:
            pairs["time"].append((verb, time_key))
        for slot in slots:
            if slot == "object":
                fillers = VERB_OBJECT_FILLERS.get(verb, SLOT_FILLERS["object"])
            else:
                fillers = SLOT_FILLERS[slot]
            for filler in sorted(fillers):
                pairs[slot].append((verb, filler))
    # v0.2 families
    pairs["noun_adj"] = [
        (n.key, a) for n in NOUNS for a in adjs_for_noun(n.key)
    ]
    pairs["pred"] = [
        (a.key, t) for a in ADJECTIVES for t in topic_nouns_for_adj(a.key)
    ]
    pairs["noun_counter"] = [
        (n.key, c) for n in NOUNS for c in counters_for_noun(n.key)
    ]
    pairs["verb_adverb"] = [
        (v, a) for v in VERB_SLOTS for a in _ADVERB_KEYS
    ]
    return pairs


@dataclass(frozen=True)
class HoldoutSplit:
    """A persisted compositional holdout split."""

    fraction: float
    seed: int
    held_out: dict[str, frozenset[tuple[str, str]]]  # family -> pairs

    @classmethod
    def create(cls, fraction: float = 0.1, seed: int = 0) -> "HoldoutSplit":
        if not 0.0 < fraction < 1.0:
            raise ValueError(f"fraction must be in (0, 1), got {fraction}")
        rng = random.Random(seed)
        held_out: dict[str, frozenset[tuple[str, str]]] = {}
        for family, pairs in enumerate_pairs().items():
            shuffled = list(pairs)
            rng.shuffle(shuffled)
            n_holdout = round(len(shuffled) * fraction)
            held_out[family] = frozenset(shuffled[:n_holdout])
        return cls(fraction=fraction, seed=seed, held_out=held_out)

    def is_held_out(self, meaning: Meaning) -> bool:
        """True if any present feature fills a held-out pair."""
        for slot in SLOT_NAMES:
            filler = getattr(meaning, slot)
            if filler is None or isinstance(filler, Unknown):
                continue
            if (meaning.verb, filler) in self.held_out.get(slot, frozenset()):
                return True
        # v0.2 families
        for slot in _NOUN_SLOTS:
            filler = getattr(meaning, slot)
            adj = getattr(meaning, f"{slot}_adj")
            if (
                filler is not None
                and not isinstance(filler, Unknown)
                and adj is not None
                and (filler, adj) in self.held_out.get("noun_adj", frozenset())
            ):
                return True
        if (
            meaning.pred_adj is not None
            and meaning.topic is not None
            and not isinstance(meaning.topic, Unknown)
            and (meaning.pred_adj, meaning.topic)
            in self.held_out.get("pred", frozenset())
        ):
            return True
        if (
            meaning.object is not None
            and not isinstance(meaning.object, Unknown)
            and meaning.object_counter is not None
            and (meaning.object, meaning.object_counter)
            in self.held_out.get("noun_counter", frozenset())
        ):
            return True
        if (
            meaning.verb is not None
            and meaning.adverb is not None
            and (meaning.verb, meaning.adverb)
            in self.held_out.get("verb_adverb", frozenset())
        ):
            return True
        return False

    def num_held_out_pairs(self) -> int:
        return sum(len(pairs) for pairs in self.held_out.values())

    def to_dict(self) -> dict:
        return {
            "fraction": self.fraction,
            "seed": self.seed,
            "held_out": {
                family: sorted([list(pair) for pair in pairs])
                for family, pairs in self.held_out.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "HoldoutSplit":
        return cls(
            fraction=data["fraction"],
            seed=data["seed"],
            held_out={
                family: frozenset(tuple(pair) for pair in pairs)
                for family, pairs in data["held_out"].items()
            },
        )

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "HoldoutSplit":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _time_options() -> list[tuple[str | None, Tense]]:
    """(time word, tense) options, mirroring the sampler's coupling."""
    options: list[tuple[str | None, Tense]] = [
        (None, Tense.PAST),
        (None, Tense.NONPAST),
    ]
    for key, orientation in TIME_ORIENTATION.items():
        if orientation == "past":
            options.append((key, Tense.PAST))
        elif orientation == "future":
            options.append((key, Tense.NONPAST))
        else:
            options.append((key, Tense.PAST))
            options.append((key, Tense.NONPAST))
    return options


def _feature_combos():
    return itertools.product(
        (Mood.DECLARATIVE, Mood.INTERROGATIVE),
        (Politeness.PLAIN, Politeness.POLITE),
        (Polarity.AFFIRMATIVE, Polarity.NEGATIVE),
    )


def iter_meaning_space():
    """Yield every CORE Meaning in the sampler's support.

    Core = verb sentences WITHOUT the optional v0.2 modifiers
    (attributive adjectives, adverbs, object counters), plus ALL
    predicative-adjective sentences. The optional modifiers multiply the
    verb-sentence support to ~10^10, beyond feasible enumeration;
    count_meaning_space computes the full support exactly instead.
    """
    time_options = _time_options()
    for verb, slots in VERB_SLOTS.items():
        other = [s for s in slots if s != "time"]
        for r in range(len(other) + 1):
            for subset in itertools.combinations(other, r):
                filler_lists = []
                for slot in subset:
                    if slot == "object":
                        fillers = VERB_OBJECT_FILLERS.get(
                            verb, SLOT_FILLERS["object"]
                        )
                    else:
                        fillers = SLOT_FILLERS[slot]
                    filler_lists.append(sorted(fillers))
                for combo in itertools.product(*filler_lists):
                    slot_values = dict(zip(subset, combo))
                    for time_key, tense in time_options:
                        for mood, politeness, polarity in _feature_combos():
                            yield Meaning(
                                verb=verb,
                                mood=mood,
                                politeness=politeness,
                                tense=tense,
                                polarity=polarity,
                                time=time_key,
                                **slot_values,
                            )
    # predicative-adjective sentences (complete: they have no modifiers)
    for adj in ADJECTIVES:
        for topic in topic_nouns_for_adj(adj.key):
            for time_key, tense in time_options:
                for mood, politeness, polarity in _feature_combos():
                    yield Meaning(
                        pred_adj=adj.key,
                        topic=topic,
                        mood=mood,
                        politeness=politeness,
                        tense=tense,
                        polarity=polarity,
                        time=time_key,
                    )


def count_meaning_space(split: HoldoutSplit) -> dict[str, int]:
    """Exact size of the FULL sampler support and its held-out partition.

    The full support includes the optional v0.2 modifiers, which multiply
    the verb-sentence space beyond feasible enumeration. The count is
    computed exactly: for each core (verb, slot-fillers, time) signature,
    the modifier choices form independent groups (per-slot adjective,
    adverb, object counter), so the number of extensions and the number of
    non-held-out extensions are products over groups. Predicative
    sentences are counted directly (they have no modifiers).
    """
    held = split.held_out
    total = 0
    held_out = 0
    time_options = _time_options()

    # --- verb sentences ---
    for verb, slots in VERB_SLOTS.items():
        other = [s for s in slots if s != "time"]
        for r in range(len(other) + 1):
            for subset in itertools.combinations(other, r):
                filler_lists = []
                for slot in subset:
                    if slot == "object":
                        fillers = VERB_OBJECT_FILLERS.get(
                            verb, SLOT_FILLERS["object"]
                        )
                    else:
                        fillers = SLOT_FILLERS[slot]
                    filler_lists.append(sorted(fillers))
                for combo in itertools.product(*filler_lists):
                    slot_values = dict(zip(subset, combo))

                    # Independent modifier groups: (group size, held choices)
                    groups: list[tuple[int, int]] = []
                    for slot, filler in slot_values.items():
                        compat = adjs_for_noun(filler)
                        n_held = sum(
                            1
                            for a in compat
                            if (filler, a) in held.get("noun_adj", frozenset())
                        )
                        groups.append((1 + len(compat), n_held))
                    n_adv_held = sum(
                        1
                        for a in _ADVERB_KEYS
                        if (verb, a) in held.get("verb_adverb", frozenset())
                    )
                    groups.append((1 + len(_ADVERB_KEYS), n_adv_held))
                    obj = slot_values.get("object")
                    if obj is not None:
                        compat_c = counters_for_noun(obj)
                        n_c_held = sum(
                            1
                            for c in compat_c
                            if (obj, c) in held.get("noun_counter", frozenset())
                        )
                        groups.append((1 + 10 * len(compat_c), 10 * n_c_held))

                    ext_total = prod(g[0] for g in groups)
                    ext_nonheld = prod(g[0] - g[1] for g in groups)
                    core_slot_held = any(
                        (verb, f) in held.get(s, frozenset())
                        for s, f in slot_values.items()
                    )
                    for time_key, _tense in time_options:
                        time_held = time_key is not None and (
                            (verb, time_key) in held.get("time", frozenset())
                        )
                        total += ext_total * _N_FEATURE_COMBOS
                        if core_slot_held or time_held:
                            held_out += ext_total * _N_FEATURE_COMBOS
                        else:
                            held_out += (
                                (ext_total - ext_nonheld) * _N_FEATURE_COMBOS
                            )

    # --- predicative-adjective sentences ---
    for adj in ADJECTIVES:
        for topic in topic_nouns_for_adj(adj.key):
            pair_held = (adj.key, topic) in held.get("pred", frozenset())
            n = len(time_options) * _N_FEATURE_COMBOS
            total += n
            if pair_held:
                held_out += n

    return {"total": total, "held_out": held_out, "train": total - held_out}
