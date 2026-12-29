"""Token vocabulary for the artificial language v0.2.

Token naming scheme (human-readable symbol tokens; each maps to one vocab ID):
- Function tokens carry grammatical features, one token per feature value:
  @decl/@int (mood), @plain/@polite, @past/@nonpast, @pos/@neg,
  role markers @time/@loc/@goal/@with/@obj/@v/@topic/@pred/@adv,
  sentence end @end, unknown-word delimiters @x_beg/@x_end.
- Content tokens: time:<key>, v:<key>, n:<key>, a:<key> (adjective),
  adv:<key> (adverb), c:<key> (counter), num:<1..10> for lexicon entries.
- Unknown-word characters: uk:<katakana char>, spelled between @x_beg/@x_end.

The vocabulary is deliberately far below the 2,048 budget of the 1M model
(design doc section 2); the budget is a ceiling, not a target to fill.
"""

from __future__ import annotations

from .lexicon import ADJECTIVES, ADVERBS, COUNTERS, NOUNS, TIME_WORDS, VERBS

#: Katakana chart usable for spelling unknown words (seion, dakuten,
#: handakuten, small kana, long vowel mark).
KATAKANA_CHARS: tuple[str, ...] = tuple(
    "アイウエオ"
    "カキクケコ"
    "サシスセソ"
    "タチツテト"
    "ナニヌネノ"
    "ハヒフヘホ"
    "マミムメモ"
    "ヤユヨ"
    "ラリルレロ"
    "ワヲン"
    "ガギグゲゴ"
    "ザジズゼゾ"
    "ダヂヅデド"
    "バビブベボ"
    "パピプペポ"
    "ァィゥェォッャュョヮ"
    "ー"
)

FUNCTION_TOKENS: tuple[str, ...] = (
    "@decl",
    "@int",
    "@plain",
    "@polite",
    "@past",
    "@nonpast",
    "@pos",
    "@neg",
    "@time",
    "@loc",
    "@goal",
    "@with",
    "@obj",
    "@v",
    "@topic",
    "@pred",
    "@adv",
    "@end",
    "@x_beg",
    "@x_end",
)

CONTENT_TOKENS: tuple[str, ...] = (
    tuple(f"time:{t.key}" for t in TIME_WORDS)
    + tuple(f"v:{v.key}" for v in VERBS)
    + tuple(f"n:{n.key}" for n in NOUNS)
    + tuple(f"a:{a.key}" for a in ADJECTIVES)
    + tuple(f"adv:{a.key}" for a in ADVERBS)
    + tuple(f"c:{c.key}" for c in COUNTERS)
    + tuple(f"num:{i}" for i in range(1, 11))
    + tuple(f"uk:{c}" for c in KATAKANA_CHARS)
)

#: All tokens, sorted for a deterministic token->id assignment.
TOKENS: tuple[str, ...] = tuple(sorted(FUNCTION_TOKENS + CONTENT_TOKENS))

TOKEN_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(TOKENS)}
ID_TO_TOKEN: dict[int, str] = {i: tok for tok, i in TOKEN_TO_ID.items()}

VOCAB_SIZE: int = len(TOKENS)

#: Ceiling from the design doc (section 2).
VOCAB_BUDGET: int = 2048


def encode_ids(tokens: list[str]) -> list[int]:
    """Map symbol tokens to vocabulary IDs."""
    return [TOKEN_TO_ID[t] for t in tokens]


def decode_ids(ids: list[int]) -> list[str]:
    """Map vocabulary IDs back to symbol tokens."""
    return [ID_TO_TOKEN[i] for i in ids]
