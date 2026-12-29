"""Lexicon for the artificial language v0.1 (daily-conversation domain).

Every content word is a dictionary entry: a stable key, its Japanese surface
form, and (for verbs) its conjugation class. The realizer may look up only
this dictionary plus the explicit rules in conjugator.py / realizer.py; it
must not contain any other knowledge.

Verb conjugation classes:
- "godan":   godan (consonant-stem) verb; the sub-class is derived from the
             final kana of the dictionary form (explicit rule), except
             行く which has an irregular past form (class "iku").
- "ichidan": ichidan (vowel-stem) verb; stem = dictionary form minus る.
- "suru":    する itself.
- "kuru":    来る(くる) itself.
- "suru_compound": noun + する compound (勉強する etc.); stem = dictionary
             form minus する, conjugates like する after the stem.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VerbEntry:
    key: str
    japanese: str  # dictionary form
    conjugation: str  # godan | iku | ichidan | suru | kuru | suru_compound
    aliases: tuple[str, ...] = ()  # orthographic variants (e.g. 来る for くる)


@dataclass(frozen=True)
class NounEntry:
    key: str
    japanese: str
    category: str  # food | place | person


@dataclass(frozen=True)
class TimeEntry:
    key: str
    japanese: str


@dataclass(frozen=True)
class AdjectiveEntry:
    key: str
    japanese: str  # i-adj: dictionary form (おいしい); na-adj: stem (静か)
    conjugation: str  # "i" | "na"


@dataclass(frozen=True)
class AdverbEntry:
    key: str
    japanese: str
    takes_to: bool  # whether と attaches between the adverb and the verb


@dataclass(frozen=True)
class CounterEntry:
    key: str
    japanese: str  # written counter form, e.g. 杯; realized as <digit><counter>


VERBS: tuple[VerbEntry, ...] = (
    # --- food/drink ---
    VerbEntry("drink", "飲む", "godan"),
    VerbEntry("eat", "食べる", "ichidan"),
    VerbEntry("cook", "料理する", "suru_compound"),
    VerbEntry("order", "注文する", "suru_compound"),
    # --- movement / schedule ---
    VerbEntry("go", "行く", "iku"),
    VerbEntry("come", "くる", "kuru", aliases=("来る",)),
    VerbEntry("return", "帰る", "godan"),
    VerbEntry("meet", "会う", "godan"),
    VerbEntry("wait", "待つ", "godan"),
    VerbEntry("shop", "買い物する", "suru_compound"),
    VerbEntry("walk", "散歩する", "suru_compound"),
    VerbEntry("work", "働く", "godan"),
    VerbEntry("rest", "休む", "godan"),
    VerbEntry("study", "勉強する", "suru_compound"),
    VerbEntry("sleep", "寝る", "ichidan"),
    VerbEntry("wake_up", "起きる", "ichidan"),
    # --- perception / action ---
    VerbEntry("see", "見る", "ichidan"),
    VerbEntry("hear", "聞く", "godan"),
    VerbEntry("read", "読む", "godan"),
    VerbEntry("write", "書く", "godan"),
    VerbEntry("buy", "買う", "godan"),
    VerbEntry("make", "作る", "godan"),
    VerbEntry("speak", "話す", "godan"),
    VerbEntry("do", "する", "suru", aliases=("為る",)),
    VerbEntry("play", "遊ぶ", "godan"),
    VerbEntry("take_photo", "撮る", "godan"),
    # --- hobbies (v0.2) ---
    VerbEntry("sing", "歌う", "godan"),
    VerbEntry("swim", "泳ぐ", "godan"),
    VerbEntry("climb", "登る", "godan"),
    VerbEntry("play_instrument", "弾く", "godan"),
    VerbEntry("fish", "釣る", "godan"),
    # --- travel (v0.2) ---
    VerbEntry("travel", "旅行する", "suru_compound"),
    VerbEntry("stay", "泊まる", "godan"),
    VerbEntry("ride", "乗る", "godan"),
    VerbEntry("get_off", "降りる", "ichidan"),
    # --- family / pets (v0.2) ---
    VerbEntry("keep_pet", "飼う", "godan"),
    VerbEntry("scold", "叱る", "godan"),
    VerbEntry("praise", "褒める", "ichidan"),
)

NOUNS: tuple[NounEntry, ...] = (
    # --- food/drink ---
    NounEntry("coffee", "コーヒー", "food"),
    NounEntry("tea", "紅茶", "food"),
    NounEntry("water", "水", "food"),
    NounEntry("milk", "牛乳", "food"),
    NounEntry("juice", "ジュース", "food"),
    NounEntry("beer", "ビール", "food"),
    NounEntry("wine", "ワイン", "food"),
    NounEntry("rice", "ご飯", "food"),
    NounEntry("bread", "パン", "food"),
    NounEntry("fish", "魚", "food"),
    NounEntry("meat", "肉", "food"),
    NounEntry("vegetable", "野菜", "food"),
    NounEntry("fruit", "果物", "food"),
    NounEntry("cake", "ケーキ", "food"),
    NounEntry("ramen", "ラーメン", "food"),
    NounEntry("soba", "そば", "food"),
    NounEntry("curry", "カレー", "food"),
    NounEntry("sushi", "寿司", "food"),
    NounEntry("salad", "サラダ", "food"),
    NounEntry("soup", "スープ", "food"),
    NounEntry("egg", "卵", "food"),
    NounEntry("cheese", "チーズ", "food"),
    # --- places ---
    NounEntry("home", "家", "place"),
    NounEntry("school", "学校", "place"),
    NounEntry("office", "会社", "place"),
    NounEntry("station", "駅", "place"),
    NounEntry("restaurant", "レストラン", "place"),
    NounEntry("cafe", "カフェ", "place"),
    NounEntry("shop", "店", "place"),
    NounEntry("park", "公園", "place"),
    NounEntry("library", "図書館", "place"),
    NounEntry("hospital", "病院", "place"),
    NounEntry("department_store", "デパート", "place"),
    NounEntry("gym", "ジム", "place"),
    # --- people ---
    NounEntry("friend", "友達", "person"),
    NounEntry("family", "家族", "person"),
    NounEntry("mother", "母", "person"),
    NounEntry("father", "父", "person"),
    NounEntry("older_brother", "兄", "person"),
    NounEntry("older_sister", "姉", "person"),
    NounEntry("teacher", "先生", "person"),
    NounEntry("colleague", "同僚", "person"),
    NounEntry("boss", "部長", "person"),
    # --- items (objects for specific verbs only; see VERB_OBJECT_FILLERS) ---
    NounEntry("book", "本", "item"),
    NounEntry("movie", "映画", "item"),
    NounEntry("music", "音楽", "item"),
    NounEntry("photo", "写真", "item"),
    NounEntry("letter", "手紙", "item"),
    NounEntry("homework", "宿題", "item"),
    # --- hobbies (v0.2) ---
    NounEntry("song", "歌", "item"),
    NounEntry("guitar", "ギター", "item"),
    NounEntry("mountain", "山", "place"),
    NounEntry("sea", "海", "place"),
    NounEntry("game", "ゲーム", "item"),
    NounEntry("sports", "スポーツ", "item"),
    # --- travel (v0.2) ---
    NounEntry("hotel", "ホテル", "place"),
    NounEntry("airport", "空港", "place"),
    NounEntry("train", "電車", "place"),
    NounEntry("airplane", "飛行機", "place"),
    NounEntry("ticket", "切符", "item"),
    NounEntry("luggage", "荷物", "item"),
    # --- family / pets (v0.2) ---
    NounEntry("child", "子供", "person"),
    NounEntry("dog", "犬", "person"),
    NounEntry("cat", "猫", "person"),
    NounEntry("garden", "庭", "place"),
)

TIME_WORDS: tuple[TimeEntry, ...] = (
    TimeEntry("today", "今日"),
    TimeEntry("tomorrow", "明日"),
    TimeEntry("yesterday", "昨日"),
    TimeEntry("this_morning", "今朝"),
    TimeEntry("tonight", "今晩"),
    TimeEntry("this_week", "今週"),
    TimeEntry("last_week", "先週"),
    TimeEntry("next_week", "来週"),
    TimeEntry("this_month", "今月"),
    TimeEntry("last_month", "先月"),
    TimeEntry("next_month", "来月"),
    TimeEntry("this_year", "今年"),
    TimeEntry("last_year", "去年"),
    TimeEntry("next_year", "来年"),
    TimeEntry("just_now", "さっき"),
    TimeEntry("later", "あとで"),
    TimeEntry("every_day", "毎日"),
    TimeEntry("every_morning", "毎朝"),
    TimeEntry("weekend", "週末"),
    TimeEntry("midnight", "夜中"),
    TimeEntry("dawn", "明け方"),
    TimeEntry("lunch_break", "昼休み"),
)

ADJECTIVES: tuple[AdjectiveEntry, ...] = (
    # --- i-adjectives (v0.2) ---
    AdjectiveEntry("tasty", "おいしい", "i"),
    AdjectiveEntry("bad_taste", "まずい", "i"),
    AdjectiveEntry("big", "大きい", "i"),
    AdjectiveEntry("small", "小さい", "i"),
    AdjectiveEntry("new", "新しい", "i"),
    AdjectiveEntry("old", "古い", "i"),
    AdjectiveEntry("expensive", "高い", "i"),
    AdjectiveEntry("cheap", "安い", "i"),
    AdjectiveEntry("fast", "早い", "i"),
    AdjectiveEntry("slow", "遅い", "i"),
    AdjectiveEntry("hot", "暑い", "i"),
    AdjectiveEntry("cold", "寒い", "i"),
    AdjectiveEntry("warm", "暖かい", "i"),
    AdjectiveEntry("cool", "涼しい", "i"),
    AdjectiveEntry("busy", "忙しい", "i"),
    AdjectiveEntry("interesting", "おもしろい", "i"),
    # --- na-adjectives (v0.2) ---
    AdjectiveEntry("quiet", "静か", "na"),
    AdjectiveEntry("lively", "にぎやか", "na"),
    AdjectiveEntry("convenient", "便利", "na"),
    AdjectiveEntry("famous", "有名", "na"),
    AdjectiveEntry("healthy", "元気", "na"),
    AdjectiveEntry("beautiful", "きれい", "na"),
)

ADVERBS: tuple[AdverbEntry, ...] = (
    AdverbEntry("soon", "すぐに", False),
    AdverbEntry("often", "よく", False),
    AdverbEntry("slowly", "ゆっくり", True),
    AdverbEntry("sometimes", "ときどき", False),
    AdverbEntry("straight", "まっすぐ", False),
    AdverbEntry("definitely", "ぜひ", False),
    AdverbEntry("maybe", "たぶん", False),
    AdverbEntry("a_little", "ちょっと", False),
    AdverbEntry("firmly", "しっかり", False),
    AdverbEntry("clearly", "はっきり", True),
)

COUNTERS: tuple[CounterEntry, ...] = (
    CounterEntry("cup", "杯"),
    CounterEntry("book", "冊"),
    CounterEntry("person", "人"),
    CounterEntry("piece", "個"),
    CounterEntry("sheet", "枚"),
    CounterEntry("round", "回"),
    CounterEntry("night", "泊"),
    CounterEntry("hour", "時間"),
    CounterEntry("minute", "分"),
    CounterEntry("km", "キロ"),
)

VERB_BY_KEY: dict[str, VerbEntry] = {v.key: v for v in VERBS}
NOUN_BY_KEY: dict[str, NounEntry] = {n.key: n for n in NOUNS}
TIME_BY_KEY: dict[str, TimeEntry] = {t.key: t for t in TIME_WORDS}
ADJ_BY_KEY: dict[str, AdjectiveEntry] = {a.key: a for a in ADJECTIVES}
ADVERB_BY_KEY: dict[str, AdverbEntry] = {a.key: a for a in ADVERBS}
COUNTER_BY_KEY: dict[str, CounterEntry] = {c.key: c for c in COUNTERS}

#: Keys that may fill the object slot (food nouns; v0.1 keeps this permissive
#: list explicit rather than inferred).
OBJECT_KEYS: frozenset[str] = frozenset(
    n.key for n in NOUNS if n.category == "food"
)

#: Keys that may fill the location slot.
LOCATION_KEYS: frozenset[str] = frozenset(
    n.key for n in NOUNS if n.category == "place"
)

#: Keys that may fill the partner slot.
PARTNER_KEYS: frozenset[str] = frozenset(
    n.key for n in NOUNS if n.category == "person"
)

#: Allowed optional slots per verb (approximate valency, v0.1).
#: "time" is allowed for every verb and therefore not listed.
#: This table is dictionary data: public, versioned, and revisitable
#: during the language-design search (Phase D).
VERB_SLOTS: dict[str, tuple[str, ...]] = {
    "drink": ("location", "partner", "object"),
    "eat": ("location", "partner", "object"),
    "cook": ("location", "object"),
    "order": ("location", "object"),
    "go": ("goal", "partner"),
    "come": ("goal", "partner"),
    "return": ("goal", "partner"),
    "meet": ("location", "partner"),
    "wait": ("location", "partner"),
    "shop": ("location", "partner"),
    "walk": ("location", "partner"),
    "work": ("location",),
    "rest": ("location",),
    "study": ("location",),
    "sleep": ("location",),
    "wake_up": ("location",),
    "see": ("location", "object"),
    "hear": ("location", "object"),
    "read": ("location", "object"),
    "write": ("location", "object"),
    "buy": ("location", "object"),
    "make": ("location", "object"),
    "speak": ("location", "partner"),
    "do": ("location", "object"),
    "play": ("location", "partner"),
    "take_photo": ("location", "object"),
    # --- v0.2 additions ---
    "sing": ("location", "partner", "object"),
    "swim": ("location", "partner"),
    "climb": ("goal", "partner"),
    "play_instrument": ("location", "object"),
    "fish": ("location", "object"),
    "travel": ("goal", "partner"),
    "stay": ("goal", "partner"),
    "ride": ("goal", "partner"),
    "get_off": ("location", "partner"),
    "keep_pet": ("location", "object"),
    "scold": ("location", "object"),
    "praise": ("location", "object"),
}

#: Slot -> lexicon keys allowed to fill it.
SLOT_FILLERS: dict[str, frozenset[str]] = {
    "time": frozenset(TIME_BY_KEY),
    "location": LOCATION_KEYS,
    "goal": LOCATION_KEYS,
    "partner": PARTNER_KEYS,
    "object": OBJECT_KEYS,
}

_DRINK_KEYS = frozenset(
    ["coffee", "tea", "water", "milk", "juice", "beer", "wine", "soup"]
)
_FOOD_KEYS = OBJECT_KEYS - _DRINK_KEYS
_ITEM_KEYS = frozenset(
    n.key for n in NOUNS if n.category == "item"
)

#: Per-verb object fillers, refining SLOT_FILLERS["object"] so that sampled
#: meanings stay plausible (e.g. read takes 本/手紙, not スープ).
#: Verbs not listed here use SLOT_FILLERS["object"] (food nouns).
VERB_OBJECT_FILLERS: dict[str, frozenset[str]] = {
    "drink": _DRINK_KEYS,
    "eat": _FOOD_KEYS,
    "cook": _FOOD_KEYS,
    "order": _DRINK_KEYS | _FOOD_KEYS,
    "buy": OBJECT_KEYS | (_ITEM_KEYS - {"homework"}),
    "make": _FOOD_KEYS,
    "see": frozenset(["movie", "photo"]),
    "hear": frozenset(["music"]),
    "read": frozenset(["book", "letter"]),
    "write": frozenset(["book", "letter"]),
    "take_photo": frozenset(["photo"]),
    "do": frozenset(["homework", "game", "sports"]),
    # --- v0.2 additions ---
    "sing": frozenset(["song"]),
    "play_instrument": frozenset(["guitar"]),
    "fish": frozenset(["fish"]),
    "keep_pet": frozenset(["dog", "cat"]),
    "scold": frozenset(["child"]),
    "praise": frozenset(["child"]),
}

#: Temporal orientation of each time word, used to keep sampled meanings
#: coherent (昨日に行く / 明日に行った are not produced).
#: "past" forces past tense, "future" forces non-past, "neutral" allows both.
TIME_ORIENTATION: dict[str, str] = {
    "yesterday": "past",
    "last_week": "past",
    "last_month": "past",
    "last_year": "past",
    "just_now": "past",
    "tomorrow": "future",
    "next_week": "future",
    "next_month": "future",
    "next_year": "future",
    "later": "future",
    "today": "neutral",
    "this_morning": "neutral",
    "tonight": "neutral",
    "this_week": "neutral",
    "this_month": "neutral",
    "this_year": "neutral",
    "every_day": "neutral",
    "every_morning": "neutral",
    "weekend": "neutral",
    "midnight": "neutral",
    "dawn": "neutral",
    "lunch_break": "neutral",
}

#: Adjective -> noun categories it can plausibly modify (v0.2).
#: Used both for attributive modification (おいしいラーメン) and for
#: predicative topics (ラーメンはおいしい). Explicit dictionary data,
#: same role as VERB_OBJECT_FILLERS: keeps sampled Japanese plausible.
ADJ_COMPAT: dict[str, frozenset[str]] = {
    "tasty": frozenset(["food"]),
    "bad_taste": frozenset(["food"]),
    "big": frozenset(["place", "item"]),
    "small": frozenset(["place", "item"]),
    "new": frozenset(["place", "item"]),
    "old": frozenset(["place", "item"]),
    "expensive": frozenset(["food", "item"]),
    "cheap": frozenset(["food", "item"]),
    "fast": frozenset(["place"]),
    "slow": frozenset(["place"]),
    "hot": frozenset(["place"]),
    "cold": frozenset(["place"]),
    "warm": frozenset(["place"]),
    "cool": frozenset(["place"]),
    "busy": frozenset(["person"]),
    "interesting": frozenset(["place", "item"]),
    "quiet": frozenset(["place"]),
    "lively": frozenset(["place"]),
    "convenient": frozenset(["place"]),
    "famous": frozenset(["place", "person"]),
    "healthy": frozenset(["person"]),
    "beautiful": frozenset(["place", "person"]),
}

#: Counter -> noun keys it can plausibly count on the object slot (v0.2).
#: Counters with no compatible noun yet (night, km) are reserved for
#: future domain extensions and are never sampled in v0.2.
COUNTER_COMPAT: dict[str, frozenset[str]] = {
    "cup": frozenset(["coffee", "tea", "water", "milk", "juice", "beer", "wine", "soup"]),
    "book": frozenset(["book", "letter"]),
    "person": frozenset(["child"]),
    "piece": frozenset(["egg", "cake", "bread"]),
    "sheet": frozenset(["photo", "ticket", "letter"]),
    "round": OBJECT_KEYS,
    "hour": frozenset(["homework", "game", "sports"]),
    "minute": frozenset(["homework", "game", "sports"]),
    "night": frozenset(),
    "km": frozenset(),
}


def adjs_for_noun(noun_key: str) -> list[str]:
    """Adjective keys compatible with a noun (by the noun's category)."""
    entry = NOUN_BY_KEY.get(noun_key)
    if entry is None:
        return []
    return sorted(
        a.key for a in ADJECTIVES if entry.category in ADJ_COMPAT[a.key]
    )


def counters_for_noun(noun_key: str) -> list[str]:
    """Counter keys compatible with a noun on the object slot."""
    return sorted(
        c.key for c in COUNTERS if noun_key in COUNTER_COMPAT[c.key]
    )


def topic_nouns_for_adj(adj_key: str) -> list[str]:
    """Noun keys that can be the topic of a predicative adjective."""
    categories = ADJ_COMPAT.get(adj_key, frozenset())
    return sorted(
        n.key for n in NOUNS if n.category in categories
    )
