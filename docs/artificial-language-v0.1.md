# 人工言語 v0.1 仕様書

2026-12-28　[設計ドキュメント](1m-japanese-lm-design-v0.1.md) §3 および
[実装計画](plan-v0.1.md) Phase A の成果物。対象ドメインは日常会話（飲食・予定等）。

本仕様は v0.1 であり、言語設計の原則自体が Phase D（RL探索）の探索対象である。
したがって本仕様は「人間が固定した原則」ではなく、探索空間を定義するための
最初の一点にすぎない。

## 1. 設計原則（v0.1 で採用したもの）

1. **1特徴1トークン**: 意味の各特徴（ムード・敬意・時制・極性・各スロット）は
   ちょうど1つのトークン（未知語のみ文字列の連接）に対応する。
2. **固定語順**: スロットは time → location → goal → partner → object → verb
   の固定順。並べ替えによる意味の変化を持たない。
3. **完全な可逆性**: encoder（意味→トークン）と parser（トークン→意味）は
   厳密な逆関数である（テストで網羅的に検証済み）。
4. **変換器は辞書と明示規則のみ**: realizer は lexicon（辞書）と
   conjugator/realizer 内の明示規則以外に知識を持たず、トークン列に無い
   意味（時制・否定・語調・話題など）を補わない。
5. **表層化に必要な情報はトークン側が持つ**: 日本語の表層で区別されるもの
   （例: 場所の「で」と目的地の「に」）は、人工言語側でも別スロットと
   して符号化する。

## 2. 意味表現（Meaning）

発話の意味はフレーム中心の構造化データ `Meaning`（`schema.py`）で表す。
これが Phase C/D で「全候補が損失なく表現できなければならない共通の意味データ」
となる。

| フィールド | 値 | 備考 |
| --- | --- | --- |
| `verb` | 動詞キー（必須） | 辞書 `VERBS` のキー |
| `mood` | `declarative` / `interrogative` | v0.1 の疑問文は yes/no 疑問のみ |
| `politeness` | `plain` / `polite` | 常体／敬体 |
| `tense` | `past` / `nonpast` | 日本語の文法時制に合わせる。未来は時間副詞＋nonpast で表す |
| `polarity` | `affirmative` / `negative` | |
| `time` | 時間語キー / `Unknown` / None | 省略可 |
| `location` | 名詞キー / `Unknown` / None | 動作の場所（「で」） |
| `goal` | 名詞キー / `Unknown` / None | 目的地（「に」） |
| `partner` | 名詞キー / `Unknown` / None | 共に動作する相手（「と」） |
| `object` | 名詞キー / `Unknown` / None | 対象（「を」） |

`Unknown(katakana)` は辞書外の語（固有名詞等）をカタカナ表記で保持する
可逆な未知語表現である（§5 参照）。

## 3. トークン文法

```text
sentence   := mood politeness tense polarity slot* verb_slot @end
mood       := @decl | @int
politeness := @plain | @polite
tense      := @past | @nonpast
polarity   := @pos | @neg
slot       := time_slot | loc_slot | goal_slot | with_slot | obj_slot
               （この順序に固定。parser は順序違反を拒否する）
time_slot  := @time filler
loc_slot   := @loc  filler
goal_slot  := @goal filler
with_slot  := @with filler
obj_slot   := @obj  filler
verb_slot  := @v v:<verb-key>
filler     := time:<key> | n:<key> | @x_beg uk:<char>+ @x_end
```

例（設計ドキュメント §3 の暫定例に対応する意味）:

```text
意味: {verb: drink, politeness: polite, tense: past, polarity: negative,
       time: yesterday, object: coffee}

トークン列:
@decl @polite @past @neg @time time:yesterday @obj n:coffee @v v:drink @end

日本語（realizer の出力）:
昨日コーヒーを飲みませんでした。
```

設計ドキュメントの暫定例 `<DECL> <POLITE> <PAST> <NEG> <TIME> YESTERDAY
<OBJ> COFFEE <V> DRINK <END>` と同じ構造である（あれは人間向けラベルであり、
本仕様が実際の言語仕様を初めて固定したものになる）。

## 4. 語彙

`vocabulary.py` が全トークンと token↔id の対応を定義する。

- 機能トークン: 17（ムード2・敬意2・時制2・極性2・スロットマーカー5・
  `@end`・未知語区切り2）
- 内容トークン: `time:<key>` 19・`v:<key>` 26・`n:<key>` 49・
  `uk:<char>` 82（カタカナ chart）
- **語彙サイズ合計: 193**（モデル側の予算 2,048 の上限内。予算は
  埋める目標ではなく上限である）

辞書（`lexicon.py`）の規模はそのまま公開できる：
動詞26（活用クラス tagged）、名詞49（food/place/person/item）、時間語19。

## 5. 未知語の表現

辞書に無い語は `@x_beg` と `@x_end` の間にカタカナ chart の文字トークン
（`uk:ア` … `uk:ー`）を並べて綴る。encoder・parser・realizer のいずれも
文字列をそのまま往復させるため、固有名詞等が情報損失なく表現できる。
chart 外の文字は encoder が拒否する。

```text
{verb: meet, partner: Unknown("スミス"), politeness: polite}
→ @decl @polite @nonpast @pos @with @x_beg uk:ス uk:ミ uk:ス @x_end @v v:meet @end
→ スミスと会います。
```

## 6. 日本語の表層化規則（realizer）

realizer（`realizer.py`）はトークン列を parse し、以下のみで日本語文を組み立てる。

1. 語順: time → location → goal → partner → object → verb（固定）
2. 助詞: location+で、goal+に、partner+と、object+を。時間副詞は無助詞
   （主題の「は」は v0.1 ではトークンを持たないため付与しない）
3. 動詞: `conjugator.py` の明示規則で活用
   - 五段: 辞書形の末尾仮名からあ段・い段・過去語尾を導出（う/く/ぐ/す/つ/ぬ/ぶ/む/る）
   - 一段: 辞書形から「る」を除いた語幹＋る/ない/た/なかった/ます/…
   - する・くる・名詞+する: それぞれの不規則規則
   - 行く: 過去形「行った」のみ不規則（辞書でクラス指定）
4. 文末: 平叙文は「。」、yes/no 疑問文は「か。」
5. 未知語: カタカナ表記をそのまま出力

活用は {plain, polite} × {nonpast, past} × {affirmative, negative} の
8組み合わせを全動詞についてテーブルテストで検証済み（`tests/test_conjugator.py`）。

## 7. 検証済みの性質

`uv run pytest`（8883 tests）が以下を保証する：

- 8,640 通りの意味の組み合わせについて `parse(encode(m)) == m`（完全な往復変換）
- token↔id 変換の往復変換
- 未知語（濁点含む）の往復変換と実現
- 不正なトークン列（順序違反・欠損・末尾余剰・スロットと filler の不整合・
  空の未知語）を parser が拒否すること
- 全動詞×8活用形のテーブルテスト、および設計ドキュメント例を含む
  実現文の期待値テスト
- 語彙サイズが 2,048 予算内であること

## 8. v0.1 の限界と今後の拡張（探索対象）

以下は意図的に v0.1 のスコープ外とし、Phase D の RL 探索の対象とする：

- wh疑問文（何を・誰と・いつ）— 疑問詞スロットが必要
- 主題「は」、比較、可能・受身・使役などのヴォイス
- 係り受け・照応・入れ子構造（設計ドキュメント §3）
- 複文・連接（そして・だから）
- 語彙の粒度・複合語の構成、Tokenizer の分割・融合規則
- スロット順序やマーカー位置そのものの設計（現在は人間が固定）

## 9. ファイル対応

| ファイル | 役割 |
| --- | --- |
| `src/m1_japanese_lm/lang/schema.py` | 意味表現 `Meaning` |
| `src/m1_japanese_lm/lang/lexicon.py` | 辞書（動詞・名詞・時間語） |
| `src/m1_japanese_lm/lang/vocabulary.py` | トークン語彙と id対応 |
| `src/m1_japanese_lm/lang/encoder.py` | 意味→トークン |
| `src/m1_japanese_lm/lang/parser.py` | トークン→意味 |
| `src/m1_japanese_lm/lang/conjugator.py` | 日本語動詞活用の明示規則 |
| `src/m1_japanese_lm/lang/realizer.py` | トークン→日本語 |
| `tests/test_lang_roundtrip.py` | 往復変換・不正入力のテスト |
| `tests/test_conjugator.py` | 活用テーブルテスト |
| `tests/test_realizer.py` | 実現文の期待値テスト |
