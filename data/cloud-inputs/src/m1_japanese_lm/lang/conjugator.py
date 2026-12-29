"""Japanese verb conjugation: explicit rules only (v0.1).

Implements the standard written-language conjugation of godan, ichidan,
する, 来る and noun+する compounds for the 8 combinations of
{plain, polite} x {nonpast, past} x {affirmative, negative}.

Godan sound changes are derived from the final kana of the dictionary form
(う/く/ぐ/す/つ/ぬ/ぶ/む/る); 行く is irregular (past 行った) and listed as
its own class in the lexicon.
"""

from __future__ import annotations

from .lexicon import ADJ_BY_KEY, VERB_BY_KEY, AdjectiveEntry, VerbEntry
from .schema import Polarity, Politeness, Tense

# godan kana rows, indexed by the final kana of the dictionary form.
_GODAN_A_ROW = {
    "う": "わ", "く": "か", "ぐ": "が", "す": "さ", "つ": "た",
    "ぬ": "な", "ぶ": "ば", "む": "ま", "る": "ら",
}
_GODAN_I_ROW = {
    "う": "い", "く": "き", "ぐ": "ぎ", "す": "し", "つ": "ち",
    "ぬ": "に", "ぶ": "び", "む": "み", "る": "り",
}
_GODAN_PAST = {
    "う": "った", "く": "いた", "ぐ": "いだ", "す": "した", "つ": "った",
    "ぬ": "んだ", "ぶ": "んだ", "む": "んだ", "る": "った",
}


def _godan_stems(entry: VerbEntry) -> tuple[str, str, str]:
    """Return (a-stem, i-stem, past-stem) for a godan verb."""
    dictionary = entry.japanese
    final = dictionary[-1]
    base = dictionary[:-1]
    if final not in _GODAN_A_ROW:
        raise ValueError(f"{dictionary} is not a godan dictionary form")
    return (
        base + _GODAN_A_ROW[final],
        base + _GODAN_I_ROW[final],
        base + _GODAN_PAST[final],
    )


def _stems(entry: VerbEntry) -> tuple[str, str, str, str]:
    """Return (a-stem, i-stem, past-stem, dictionary-form) for any class.

    a-stem: base of the negative (ない) forms
    i-stem: base of the polite (ます) forms
    past-stem: base of the past affirmative plain form
    """
    cls = entry.conjugation
    dictionary = entry.japanese
    if cls == "godan":
        a, i, past = _godan_stems(entry)
        return a, i, past, dictionary
    if cls == "iku":
        # 行く: regular except the past form 行った.
        a, i, _ = _godan_stems(VerbEntry(entry.key, dictionary, "godan"))
        return a, i, dictionary[:-1] + "った", dictionary
    if cls == "ichidan":
        stem = dictionary[:-1]  # minus る
        return stem, stem, stem + "た", dictionary
    if cls == "suru":
        return "し", "し", "した", dictionary
    if cls == "kuru":
        # 来る(くる), written in kana: き- stem for polite/past, こ- for negative.
        return "こ", "き", "きた", dictionary
    if cls == "suru_compound":
        stem = dictionary[:-2]  # minus する
        return stem + "し", stem + "し", stem + "した", dictionary
    raise ValueError(f"unknown conjugation class: {cls!r}")


def conjugate(
    verb_key: str,
    tense: Tense,
    polarity: Polarity,
    politeness: Politeness,
) -> str:
    """Conjugate a lexicon verb for the given feature combination."""
    entry = VERB_BY_KEY.get(verb_key)
    if entry is None:
        raise ValueError(f"unknown verb key: {verb_key!r}")
    a_stem, i_stem, past_stem, dictionary = _stems(entry)

    if politeness is Politeness.POLITE:
        if polarity is Polarity.AFFIRMATIVE:
            suffix = "ました" if tense is Tense.PAST else "ます"
        else:
            suffix = "ませんでした" if tense is Tense.PAST else "ません"
        return i_stem + suffix

    # plain
    if polarity is Polarity.AFFIRMATIVE:
        return past_stem if tense is Tense.PAST else dictionary
    neg_stem = a_stem
    return neg_stem + ("なかった" if tense is Tense.PAST else "ない")


def conjugate_adjective(
    adj_key: str,
    tense: Tense,
    polarity: Polarity,
    politeness: Politeness,
) -> str:
    """Conjugate a lexicon adjective for predicative use (v0.2).

    Explicit tables (design doc artificial-language-v0.2 section 1.1):
    - i-adjective: plain forms are おいしい / おいしくない / おいしかった /
      おいしくなかった; polite forms append です to each plain form.
    - na-adjective: plain 静かだ / 静かではない / 静かだった / 静かではなかった;
      polite 静かです / 静かではありません / 静かでした / 静かではありませんでした.
    """
    entry = ADJ_BY_KEY.get(adj_key)
    if entry is None:
        raise ValueError(f"unknown adjective key: {adj_key!r}")
    return _conjugate_adjective_entry(entry, tense, polarity, politeness)


def _conjugate_adjective_entry(
    entry: AdjectiveEntry,
    tense: Tense,
    polarity: Polarity,
    politeness: Politeness,
) -> str:
    if entry.conjugation == "i":
        dictionary = entry.japanese
        stem = dictionary[:-1]  # minus final い
        if polarity is Polarity.AFFIRMATIVE:
            plain = (stem + "かった") if tense is Tense.PAST else dictionary
        else:
            plain = (stem + "くなかった") if tense is Tense.PAST else (stem + "くない")
        return plain + "です" if politeness is Politeness.POLITE else plain
    if entry.conjugation == "na":
        stem = entry.japanese
        if politeness is Politeness.POLITE:
            if polarity is Polarity.AFFIRMATIVE:
                return stem + ("でした" if tense is Tense.PAST else "です")
            return stem + ("ではありませんでした" if tense is Tense.PAST else "ではありません")
        if polarity is Polarity.AFFIRMATIVE:
            return stem + ("だった" if tense is Tense.PAST else "だ")
        return stem + ("ではなかった" if tense is Tense.PAST else "ではない")
    raise ValueError(f"unknown adjective conjugation class: {entry.conjugation!r}")
