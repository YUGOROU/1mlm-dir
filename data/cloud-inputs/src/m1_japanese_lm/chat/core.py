"""Core logic for interactive utterance generation.

The user selects a speech frame (mood/politeness/tense/polarity) and
optionally fixes some slot fillers (time/location/verb). These form a
token prefix in the artificial language. The model continues the sequence,
deciding the remaining content. The full sequence is realized to Japanese.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch

from ..eval.generate import load_checkpoint
from ..lang.lexicon import NOUNS, TIME_WORDS, VERBS
from ..lang.realizer import realize
from ..lang.schema import Meaning, Mood, Polarity, Politeness, Tense
from ..lang.validate import Correction, correct_tense_for_time, filler_known, normalize
from ..lang.vocabulary import ID_TO_TOKEN, TOKEN_TO_ID
from ..model import LoopedTransformer

# --- Frame option values (map to artificial language tokens) ---

MOOD_OPTIONS = {"declarative": "@decl", "interrogative": "@int"}
POLITENESS_OPTIONS = {"plain": "@plain", "polite": "@polite"}
TENSE_OPTIONS = {"nonpast": "@nonpast", "past": "@past"}
POLARITY_OPTIONS = {"affirmative": "@pos", "negative": "@neg"}

# Slot marker tokens in fixed order
_SLOT_MARKERS = {
    "time": "@time",
    "location": "@loc",
    "goal": "@goal",
    "partner": "@with",
    "object": "@obj",
}

# Content token prefix per slot type
_SLOT_CONTENT_PREFIX = {
    "time": "time:",
    "location": "n:",
    "goal": "n:",
    "partner": "n:",
    "object": "n:",
}


@dataclass(frozen=True)
class Frame:
    """Speech-act frame: the 4 grammatical feature tokens."""

    mood: str = "declarative"
    politeness: str = "plain"
    tense: str = "nonpast"
    polarity: str = "affirmative"

    def tokens(self) -> list[str]:
        return [
            MOOD_OPTIONS[self.mood],
            POLITENESS_OPTIONS[self.politeness],
            TENSE_OPTIONS[self.tense],
            POLARITY_OPTIONS[self.polarity],
        ]


@dataclass(frozen=True)
class GenerationResult:
    """Result of one utterance generation."""

    prefix_tokens: list[str]
    full_tokens: list[str]
    japanese: str | None
    continuation_tokens: list[str]


def build_prefix(
    frame: Frame,
    *,
    time: str | None = None,
    location: str | None = None,
    goal: str | None = None,
    partner: str | None = None,
    object: str | None = None,
    verb: str | None = None,
) -> tuple[list[str], list[Correction]]:
    """Build an artificial-language token prefix from user selections.

    Input contradictions are auto-corrected on this input path (decided
    policy): the time word's orientation wins over the frame tense, and
    slots/fillers that violate the lexicon tables are dropped. Every
    rewrite is returned as a Correction for the UI to notify.

    The 4 frame tokens always come first. Slot fillers follow in the
    fixed order (time, location, goal, partner, object). If a verb is
    specified, `@v v:<key>` is appended last and the full normalize()
    policy runs. The model continues from wherever this prefix ends.
    """
    corrections: list[Correction] = []

    # 1. Tense vs time word: the time word wins.
    new_tense, corr = correct_tense_for_time(Tense(frame.tense), time)
    if corr is not None:
        corrections.append(corr)
        frame = replace(frame, tense=new_tense.value)

    # 2. Known-filler checks (independent of the verb).
    slots: dict[str, str | None] = {
        "time": time,
        "location": location,
        "goal": goal,
        "partner": partner,
        "object": object,
    }
    for slot, value in slots.items():
        if value is not None and not filler_known(slot, value):
            corrections.append(
                Correction(
                    field=slot,
                    before=value,
                    after="",
                    reason=f"unknown {slot} key {value!r}; slot dropped",
                )
            )
            slots[slot] = None

    if verb is not None:
        # 3. With a verb, run the full normalize() policy on a complete
        #    Meaning, then rebuild the prefix from the corrected meaning.
        meaning = Meaning(
            verb=verb,
            mood=Mood(frame.mood),
            politeness=Politeness(frame.politeness),
            tense=Tense(frame.tense),
            polarity=Polarity(frame.polarity),
            **slots,  # type: ignore[arg-type]
        )
        meaning, more = normalize(meaning)
        corrections.extend(more)
        tokens = [
            MOOD_OPTIONS[meaning.mood.value],
            POLITENESS_OPTIONS[meaning.politeness.value],
            TENSE_OPTIONS[meaning.tense.value],
            POLARITY_OPTIONS[meaning.polarity.value],
        ]
        for slot, marker in _SLOT_MARKERS.items():
            value = getattr(meaning, slot)
            if value is not None:
                tokens.append(marker)
                tokens.append(f"{_SLOT_CONTENT_PREFIX[slot]}{value}")
        tokens.append("@v")
        tokens.append(f"v:{meaning.verb}")
        return tokens, corrections

    tokens = frame.tokens()
    for slot, marker in _SLOT_MARKERS.items():
        value = slots[slot]
        if value is not None:
            tokens.append(marker)
            tokens.append(f"{_SLOT_CONTENT_PREFIX[slot]}{value}")
    return tokens, corrections


def generate_utterance(
    model: LoopedTransformer,
    prefix_tokens: list[str],
    *,
    temperature: float = 1.0,
    max_new_tokens: int = 40,
    device: torch.device | str = "cpu",
) -> GenerationResult:
    """Generate one utterance continuation from a prefix.

    Returns the full token sequence, the realized Japanese sentence,
    and the continuation tokens (prefix excluded).
    """
    device = torch.device(device)
    prefix_ids = [TOKEN_TO_ID[t] for t in prefix_tokens]
    idx = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    eos_id = TOKEN_TO_ID["@end"]
    full_ids = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        eos_token_id=eos_id,
    )[0].tolist()
    full_tokens = [ID_TO_TOKEN[i] for i in full_ids]
    continuation = full_tokens[len(prefix_tokens):]
    try:
        japanese = realize(full_tokens)
    except (ValueError, KeyError):
        japanese = None  # model produced an invalid sequence (expected for random init)
    return GenerationResult(
        prefix_tokens=prefix_tokens,
        full_tokens=full_tokens,
        japanese=japanese,
        continuation_tokens=continuation,
    )


def load_model(checkpoint_path: Path, device: str = "auto") -> tuple[LoopedTransformer, torch.device]:
    """Load a checkpoint for interactive generation."""
    if device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    dev = torch.device(device)
    model, _config, _ckpt = load_checkpoint(checkpoint_path, dev)
    return model, dev


def lexicon_options() -> dict:
    """Return all lexicon entries grouped for UI dropdowns."""
    return {
        "verbs": [{"key": v.key, "japanese": v.japanese} for v in VERBS],
        "nouns": [
            {"key": n.key, "japanese": n.japanese, "category": n.category}
            for n in NOUNS
        ],
        "time_words": [{"key": t.key, "japanese": t.japanese} for t in TIME_WORDS],
        "moods": list(MOOD_OPTIONS.keys()),
        "politeness_levels": list(POLITENESS_OPTIONS.keys()),
        "tenses": list(TENSE_OPTIONS.keys()),
        "polarities": list(POLARITY_OPTIONS.keys()),
    }
