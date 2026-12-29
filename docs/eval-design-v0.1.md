# 評価基盤 v0.1 設計記録

2026-12-28、ユーザーとの相談で確定した評価基盤の設計。実装は
`src/m1_japanese_lm/eval/`（CLI: `uv run python -m m1_japanese_lm.eval`）。

## 1. 評価の3層構造

無条件生成には「正解」がない（モデル自身が内容を決めるため）。因此評価は3層に分離する：

1. **形式の層**: parser が受理するか（valid 率）、realizer で日本語に実現できるか
2. **内部整合の層**: 生成トークン列*自身の中*で意味制約が矛盾していないか
   （ルールベース、lexicon の制約表から導出）
3. **条件付きの層**: prefix を与えた続き生成が prefix と矛盾しないか
   （「モデル自身が内容を決める」ことの証明に最も近い）

これに **LLM-as-a-judge**（パイプライン全体の評価）を加える。

## 2. 確定した測定軸

| 軸 | 内容 |
| --- | --- |
| 文法valid率 | parser が受理する割合 |
| 意味制約違反率 | 制約ごとの内訳つき（§3） |
| 条件付き生成の一貫性 | Prefix継続方式（§4） |
| 生成多様性 | distinct-1 / distinct-2（縮退検知） |
| LLM-as-a-judge | §5 |

ホールドアウトNLLは今回は採用しない（必要になれば追加）。

## 3. ルールベース制約チェッカー（`eval/constraints.py`）

lexicon の公開テーブル（`VERB_SLOTS` / `SLOT_FILLERS` /
`VERB_OBJECT_FILLERS` / `TIME_ORIENTATION`）から導出する5制約：

- `verb_known`: 動詞キーが lexicon に存在するか
- `slot_allowed`: その動詞がそのスロットを取れるか（time は全動詞で可）
- `filler_known`: フィラーのキーが lexicon に存在するか
- `filler_allowed`: フィラーがそのスロット（object は動詞ごとの表）で許されるか
- `time_tense_coherence`: 時間表現の向き（past/future）と時制の整合

重要な性質：**sampler が生成するデータは違反0でなければならない**（テストで保証）。
チェッカーは lexicon 以上の知識を持たない。

Unknown（`@x_beg uk:... @x_end` で綴る未知語）は言語の一部なので
フィラー所属チェックからは免除するが、`slot_allowed` には従う。

## 4. 条件付き評価：Prefix継続方式（段階的に Meaning往復方式を追加予定）

検証データのトークン列をランダムな位置で切り、prefix として続き生成させる。
カット位置は最低4トークン（mood/politeness/tense/polarity を必ず prefix 内に残す）
とし、時制×時間表現の整合が境界をまたいで genuinely テストされるようにする。

- clean: 完成した列が parse でき、制約違反0
- constraint_violation: parse できるが制約違反あり（内訳を集計）
- invalid / no_end: parse 失敗 / `@end` 未生成

prefix は sampler 生成のクリーンデータなので、違反は必ずモデル生成トークンに
関わる。Meaning往復方式（意味→encode→マスク→モデルが埋める→元の意味と比較）は
後から追加する。

## 5. LLM-as-a-judge（`eval/judge.py`）

- **API**: Mistral Chat Completions（`https://api.mistral.ai/v1/chat/completions`、
  OpenAI互換）。モデル名はCLI引数、キーは環境変数 `MISTRAL_API_KEY`。
  transport は注入可能にしてあり、テストは偽 transport で行う。
- **入力**: 人工言語の簡易仕様（トークン文法＋動詞26・名詞49・時間表現19の
  一覧＋意味制約）＋トークン列＋実現された日本語文の**両方**をプロンプトに載せる。
- **評価基準**（各1–5＋自由コメント、JSONモードで返させる）:
  - `naturalness`: 日常会話の日本語として自然か
  - `meaning_correspondence`: トークン列の意味を仕様に照らして正しく表現しているか
  - `domain_appropriateness`: 対象ドメイン（食べ物・飲み物・予定）として妥当か
- **解釈の割り切り**: judge スコアは**パイプライン全体**
  （言語設計＋モデルの学習＋realizer）の評価であり、モデル単体の評価ではない。
  モデル単体の学習度合いはルールベース指標が担う。
- **再現性**: レポートに judge のモデル名・エンドポイント・温度・
  システムプロンプト全文を必ず記録する。
- **reasoning_effort**: `--judge-reasoning-effort` で chat completions の
  `reasoning_effort` パラメータをパススルーできる（例: `low`）。
- **フォールバック**: `--judge-fallback-model` を指定すると、primary の
  全サンプルが失敗した場合に限りフォールバックモデルで再試行する
  （部分成功では切り替えない）。レポートは `fallback_used` と
  `primary_attempt` でどちらのモデルが採点したかを記録する。
- **秘密の扱い**: APIキーは実行時に `op run` で環境変数へ動的注入し,
  エージェントのコンテキスト・ログ・レポートに平文で現れないようにする。
  レポートに記録されるエラーメッセージからはキーを除去（redaction）する。

## 6. レポート

`--out` ディレクトリに `report.json`（全詳細：設定・seed・サンプルごとの
トークン列/日本語/違反・judge の生スコア）と `summary.md`（トップラインの数値）を
出力する。チェックポイントは学習と独立に何度でも再評価できる。

## 7. Phase B スモークckptでの初回測定（2026-12-28）

`data/phaseB-smoke/ckpt`（500ステップ・29Kトークン）に対して
`--generate 128 --prefix-samples 64`:

| 指標 | 値 |
| --- | --- |
| valid 率 | 0.906 |
| constraint-clean 率 | 0.695 |
| 制約違反（計32） | time_tense_coherence 19 / filler_allowed 7 / slot_allowed 6 |
| distinct-1 / distinct-2 | 0.082 / 0.225 |
| Prefix継続 clean 率 | 0.750（64サンプル中 clean 48・違反 10・invalid 6） |

Phase B で目視していた「時制×時間表現の不整合」が最大の違反源であることが
定量化された。29Kトークンのスモーク学習としては想定内の結果。

同じckptに対する LLM-as-a-judge 初回測定（`deepseek-v4-1-flash-1017`,
reasoning_effort=low, 16サンプル中15成功）:

| 基準 | 平均 |
| --- | --- |
| naturalness | 3.27 |
| meaning_correspondence | 4.13 |
| domain_appropriateness | 3.40 |

judge のコメントはルールベース指標とよく一致した（時制×時間表現の矛盾や
`drink` にgoalスロット・本を目的語にする仕様違反を指摘）。実装上の注意:
reasoning モデルは `message.content` をthinking+textのチャンクリストで
返すため、テキストチャンクのみを抽出する処理が必要（`judge.py`）。

## 8. 本番300M ckptでの測定（2026-12-28）

HF Jobs (l4x1) で300Mトークン・195,313ステップ学習した最終ckpt
（`data/cloud-outputs/prod/checkpoint.pt`、最終loss 1.0495）に対して
`--generate 64 --prefix-samples 32`（ルールベース指標）と
`--judge-samples 16`（`deepseek-v4-1-flash-1017`, reasoning_effort=low）:

| 指標 | 10Mスモークckpt | **300M本番ckpt** |
| --- | --- | --- |
| valid 率 | 1.000 | **1.000** |
| constraint-clean 率 | 1.000 | **1.000**（違反0） |
| distinct-1 / distinct-2 | — | **0.124 / 0.290** |
| Prefix継続 clean（train分布） | 1.000 | **1.000** |
| Prefix継続 clean（未見組み合わせholdout） | 1.000 | **1.000** |
| generalization gap | 0.000 | **+0.000** |
| judge naturalness | — | **3.94** |
| judge meaning_correspondence | — | **5.00** |
| judge domain_appropriateness | — | **3.50** |

（10Mスモークckptのjudgeスコアは §7 の Phase B スモークckptのものとは別測定。
Phase B比の改善: naturalness 3.27→3.94, meaning_correspondence 4.13→5.00,
domain_appropriateness 3.40→3.50。）

ポイント:
- **未見の意味組み合わせ（ペアホールドアウト26.4%）でも制約違反ゼロ**
  ― 人工言語の文法とスロット制約が組み合わせ的に般化していることを確認。
- meaning_correspondence が満点（5.00）― 生成文の意味が入力の意味データと
  完全に対応しているとjudgeが判定。
- naturalness（3.94）とdomain_appropriateness（3.50）はまだ伸びしろあり。
  人工言語v0.1の語彙・ドメインが限定的（26動詞・49名詞・日常会話）であることが
  主因と考えられる。語彙拡張やドメイン拡大は今後の設計判断。

## 9. v0.2本番500M ckptでの測定（2026-12-29）

HF Jobs (rtx-pro-6000) で500Mトークン・244,141ステップ学習した
v0.2最終ckpt（`data/cloud-outputs/prod-v02/checkpoint.pt`、
最終loss 1.2266）に対して `--generate 128 --prefix-samples 64`
（ルールベース指標）と `--judge-samples 16`
（`deepseek-v4-1-flash-1017`, reasoning_effort=low）:

| 指標 | v0.1本番300M | **v0.2本番500M** |
| --- | --- | --- |
| valid 率 | 1.000 | **1.000** |
| constraint-clean 率 | 1.000 | **1.000**（違反0/128） |
| distinct-1 / distinct-2 | 0.124 / 0.290 | **0.111 / 0.304** |
| Prefix継続 clean（train分布） | 1.000 | **1.000** |
| Prefix継続 clean（未見組み合わせholdout） | 1.000 | **0.984** |
| generalization gap | +0.000 | **+0.016** |
| judge naturalness | 3.94 | **3.94** |
| judge meaning_correspondence | 5.00 | **4.88** |
| judge domain_appropriateness | 3.50 | **4.50** |
| judge 成功率 | — | **16/16** |

ポイント:
- 語彙193→279・意味空間が約120億倍に拡大したv0.2でも、
  無条件生成の制約違反ゼロを維持。学習可能性が規模で崩れないことを確認。
- holdout clean が 1.000→0.984（1/64がinvalid）に低下。
  意味空間拡大に伴い未見組み合わせの難易度が上がった可能性がある
  （v0.2のホールドアウト率は55.2%とv0.1の26.4%より遥かに大きい）。
- domain_appropriateness が 3.50→4.50 に改善 ― ドメイン拡張
  （趣味・旅行・家族/ペット）がジャッジ評価でも確認された。

### 9.1 ジャッジプロンプトのv0.2対応（2026-12-29）

初回測定で `eval/judge.py` の `render_language_spec()` /
`build_system_prompt()` がv0.1の仕様のまま（文法は動詞文のみ、
ドメイン定義は「食べ物・飲み物・予定」）であることが判明。
v0.2の正当な生成が「ドメイン外」「仕様外」として減点され、
また reasoningモデルのJSON壊れが5/16件発生していた
（domain_appropriateness 3.00、成功率 0.688）。

プロンプトをv0.2仕様に更新（2文型の文法・修飾語・助数詞・副詞
スロット・形容詞/副詞/助数詞の語彙リスト・互換テーブル・ドメイン定義を
「食べ物・飲み物・日常の動作・趣味・旅行・家族やペット」に拡張）して
再測定：成功率 1.000（16/16）、domain_appropriateness 4.50、
meaning_correspondence 4.88。以後のジャッジ評価はv0.2プロンプトを
使用する（レポートの `system_prompt` フィールドで再現性を担保）。
