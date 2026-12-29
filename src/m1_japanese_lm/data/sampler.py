"""Meaning sampler: controlled sampling of Meaning data (v0.2).

Samples plausible Meanings from the lexicon under the explicit constraints
of lexicon.VERB_SLOTS / SLOT_FILLERS / ADJ_COMPAT / COUNTER_COMPAT
(see docs/data-design-v0.1.md section 4 and docs/artificial-language-v0.2.md).
Fully deterministic given a seed.

v0.2 additions: predicative-adjective sentences (sampled with probability
p_pred), attributive adjectives on filled noun slots (p_adj), adverbs
(p_adverb), and object counters (p_counter). All compatibility constraints
come from the public lexicon tables, so sampled Japanese stays plausible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from ..lang.lexicon import (
    ADJECTIVES,
    ADVERBS,
    SLOT_FILLERS,
    TIME_ORIENTATION,
    VERB_BY_KEY,
    VERB_OBJECT_FILLERS,
    VERB_SLOTS,
    adjs_for_noun,
    counters_for_noun,
    topic_nouns_for_adj,
)
from ..lang.schema import Meaning, Mood, Polarity, Politeness, Tense
from .frequency import LexiconWeights


@dataclass(frozen=True)
class SamplerConfig:
    """Feature and slot-presence probabilities for the sampler."""

    p_interrogative: float = 0.1
    p_polite: float = 0.5
    p_past: float = 0.3
    p_negative: float = 0.2
    p_time: float = 0.4
    p_location: float = 0.3
    p_goal: float = 0.3
    p_partner: float = 0.25
    p_object: float = 0.5
    # v0.2 features
    p_pred: float = 0.15  # predicative-adjective sentence instead of verb sentence
    p_adj: float = 0.25  # attributive adjective on a filled noun slot
    p_adverb: float = 0.15  # adverb on a verb sentence
    p_counter: float = 0.15  # counter on a filled object slot

    def __post_init__(self) -> None:
        for name in (
            "p_interrogative", "p_polite", "p_past", "p_negative",
            "p_time", "p_location", "p_goal", "p_partner", "p_object",
            "p_pred", "p_adj", "p_adverb", "p_counter",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")


class MeaningSampler:
    def __init__(
        self,
        config: SamplerConfig | None = None,
        seed: int = 0,
        weights: LexiconWeights | None = None,
    ) -> None:
        self.config = config or SamplerConfig()
        self.rng = random.Random(seed)
        self.weights = weights
        self._verbs = sorted(VERB_SLOTS)
        for verb in self._verbs:
            if verb not in VERB_BY_KEY:
                raise ValueError(f"VERB_SLOTS references unknown verb: {verb!r}")
        self._adjs = sorted(a.key for a in ADJECTIVES)
        self._adverbs = sorted(a.key for a in ADVERBS)

    def _pick(self, keys: list[str], kind: str) -> str:
        """Pick a key, uniformly or reweighted by corpus frequencies (B2)."""
        keys = sorted(keys)
        if self.weights is None:
            return self.rng.choice(keys)
        return self.rng.choices(
            keys, weights=[self.weights.weight(kind, k) for k in keys]
        )[0]

    def _tense_for_time(self, time_value: str | None) -> Tense:
        """Tense coupled to the time word's temporal orientation."""
        cfg = self.config
        orientation = (
            TIME_ORIENTATION.get(time_value, "neutral") if time_value else "neutral"
        )
        if orientation == "past":
            return Tense.PAST
        if orientation == "future":
            return Tense.NONPAST
        return Tense.PAST if self.rng.random() < cfg.p_past else Tense.NONPAST

    def _features(self) -> dict:
        cfg = self.config
        rng = self.rng
        return {
            "mood": Mood.INTERROGATIVE if rng.random() < cfg.p_interrogative else Mood.DECLARATIVE,
            "politeness": Politeness.POLITE if rng.random() < cfg.p_polite else Politeness.PLAIN,
            "polarity": Polarity.NEGATIVE if rng.random() < cfg.p_negative else Polarity.AFFIRMATIVE,
        }

    def sample(self) -> Meaning:
        if self.rng.random() < self.config.p_pred:
            return self._sample_pred()
        return self._sample_verb()

    def _sample_verb(self) -> Meaning:
        cfg = self.config
        rng = self.rng
        verb = self._pick(self._verbs, "verb")
        allowed = VERB_SLOTS[verb]

        slots: dict[str, str] = {}
        for slot in ("time", "location", "goal", "partner", "object"):
            if slot != "time" and slot not in allowed:
                continue
            probability = getattr(cfg, f"p_{slot}")
            if rng.random() < probability:
                fillers = SLOT_FILLERS[slot]
                if slot == "object":
                    fillers = VERB_OBJECT_FILLERS.get(verb, fillers)
                kind = "time" if slot == "time" else "noun"
                slots[slot] = self._pick(list(fillers), kind)

        # v0.2: attributive adjective on each filled noun slot.
        adjs: dict[str, str] = {}
        for slot in ("location", "goal", "partner", "object"):
            filler = slots.get(slot)
            if filler is None:
                continue
            if rng.random() < cfg.p_adj:
                compatible = adjs_for_noun(filler)
                if compatible:
                    adjs[slot] = rng.choice(compatible)

        # v0.2: optional adverb.
        adverb = None
        if rng.random() < cfg.p_adverb:
            adverb = rng.choice(self._adverbs)

        # v0.2: optional counter on the object slot.
        object_count = None
        object_counter = None
        obj = slots.get("object")
        if obj is not None and rng.random() < cfg.p_counter:
            compatible = counters_for_noun(obj)
            if compatible:
                object_counter = rng.choice(compatible)
                object_count = rng.randint(1, 10)

        return Meaning(
            verb=verb,
            **self._features(),
            tense=self._tense_for_time(slots.get("time")),
            time=slots.get("time"),
            location=slots.get("location"),
            goal=slots.get("goal"),
            partner=slots.get("partner"),
            object=obj,
            location_adj=adjs.get("location"),
            goal_adj=adjs.get("goal"),
            partner_adj=adjs.get("partner"),
            object_adj=adjs.get("object"),
            adverb=adverb,
            object_count=object_count,
            object_counter=object_counter,
        )

    def _sample_pred(self) -> Meaning:
        """Sample a predicative-adjective sentence (v0.2)."""
        cfg = self.config
        rng = self.rng
        adj = rng.choice(self._adjs)
        topics = topic_nouns_for_adj(adj)
        if not topics:
            # No compatible topic (should not happen with the current
            # lexicon); fall back to a verb sentence.
            return self._sample_verb()
        topic = self._pick(topics, "noun")

        time_value = None
        if rng.random() < cfg.p_time:
            time_value = self._pick(list(SLOT_FILLERS["time"]), "time")

        return Meaning(
            pred_adj=adj,
            topic=topic,
            **self._features(),
            tense=self._tense_for_time(time_value),
            time=time_value,
        )
