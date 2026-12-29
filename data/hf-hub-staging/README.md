---
license: mit
tags:
  - japanese
  - artificial-language
  - looped-transformer
  - small-lm
  - research
language:
  - ja
library_name: pytorch
---

# 1M Japanese LM (artificial language v0.1, 300M tokens)

100万パラメータの日本語言語モデル。人工言語を学習させ、ルールベースの変換器が日本語の表層形のみを担当する設計の実証実験です。

A 1M-parameter Japanese language model. An experimental proof-of-concept where the model learns a designed artificial language and a rule-based converter handles only Japanese surface realization.

## モデル概要 / Model Overview

| 項目 / Item | 値 / Value |
| --- | --- |
| パラメータ数 / Parameters | 682,240 (vocab 193) |
| アーキテクチャ / Architecture | Looped Transformer (prelude 1 + recurrent 2 × 8 iterations + coda 1) |
| 隠れ次元 / Hidden size | 128 |
| FFN次元 / FFN size | 256 |
| ヘッド数 / Attention heads | 4 |
| 語彙サイズ / Vocab size | 193 |
| 学習トークン数 / Training tokens | 300M |
| 学習ステップ / Training steps | 195,313 |
| 最終loss / Final loss | 1.0495 |
| 学習ハードウェア / Training hardware | NVIDIA L4 (HF Jobs) |
| 学習時間 / Training time | 2h10m54s |

## 設計 / Design

このモデルは**人工言語v0.1**を学習しています。人工言語のトークン列と意味データ・日本語文の間は、情報損失なく往復できます。

This model learns **artificial language v0.1**. The token sequences, meaning data, and Japanese sentences are losslessly interconvertible.

```
意味 (Meaning) ←→ 人工言語トークン列 (tokens) ←→ 日本語文 (Japanese)
     encoder/parser が完全な逆変換      realizer がルールベースで表層形のみ担当
     encoder/parser: exact inverses      realizer: dictionary + explicit rules only
```

人工言語のトークン文法 / Token grammar:
```
@decl|@int  @plain|@polite  @past|@nonpast  @pos|@neg
[@time time:X] [@loc n:X] [@goal n:X] [@with n:X] [@obj n:X]
@v v:<key> @end
```

語彙 / Lexicon: 動詞26 / 名詞49 / 時間表現19（日常会話ドメイン: 飲食・予定など）
26 verbs / 49 nouns / 19 time words (daily conversation domain: food, schedules, etc.)

## 評価結果 / Evaluation

300Mトークン学習済みチェックポイントの評価 / Evaluation of the 300M-token checkpoint:

| 指標 / Metric | 値 / Value |
| --- | --- |
| 文法valid率 / Valid rate | 1.000 |
| 制約clean率 / Constraint-clean rate | 1.000 (違反0 / 0 violations) |
| Prefix継続clean（学習分布）/ Prefix clean (train) | 1.000 |
| Prefix継続clean（未見組み合わせ）/ Prefix clean (unseen compositions) | **1.000** |
| 汎化ギャップ / Generalization gap | +0.000 |
| LLM judge: naturalness | 3.94 / 5.00 |
| LLM judge: meaning_correspondence | **5.00 / 5.00** |
| LLM judge: domain_appropriateness | 3.50 / 5.00 |

**未見の意味組み合わせ（ホールドアウト26.4%）でも制約違反ゼロ** — 人工言語の文法が組み合わせ的に汎化していることを確認。

**Zero constraint violations on unseen meaning combinations (26.4% held out)** — confirming combinatorial generalization of the artificial language grammar.

## 使い方 / Usage

### 前提 / Prerequisites

```bash
# リポジトリをクローン / Clone the repository
git clone https://github.com/YUGOROU/1m-lm.git
cd 1m-lm
uv sync
```

### CLIで対話 / Interactive CLI

```bash
uv run python -m m1_japanese_lm.chat --ckpt checkpoint.pt
```

### Web UIで対話 / Web UI

```bash
uv run python -m m1_japanese_lm.chat --ckpt checkpoint.pt --serve --port 8000
# ブラウザで http://127.0.0.1:8000 を開く / Open http://127.0.0.1:8000
```

### Pythonから使用 / Python API

```python
from pathlib import Path
from m1_japanese_lm.chat.core import Frame, build_prefix, generate_utterance, load_model

model, device = load_model(Path("checkpoint.pt"))

# 話枠だけ指定 — 内容はモデルが決める
# Specify only the speech frame — the model decides the content
prefix = build_prefix(Frame(politeness="polite"))
result = generate_utterance(model, prefix, device=device)
print(result.japanese)       # 例: 「来年ジムで音楽を聞きます。」
print(result.full_tokens)    # [@decl, @polite, @nonpast, @pos, @time, time:next_year, ...]

# 時間と場所を指定 — 動詞など残りはモデルが決める
# Specify time and location — the model decides the rest
prefix = build_prefix(Frame(), time="today", location="gym")
result = generate_utterance(model, prefix, device=device)
print(result.japanese)       # 例: 「今日ジムで散歩する。」
```

## ファイル / Files

| ファイル / File | 説明 / Description |
| --- | --- |
| `checkpoint.pt` | 学習済みモデルの重み（PyTorch state_dict + config）|
| `config.json` | モデル設定（ModelConfig）|

## ライセンス / License

MIT License. 詳細はリポジトリのLICENSEファイルを参照。
See the LICENSE file in the repository for details.

## 著者 / Author

Yugo Ito — build@yugoito.dev

## 関連リンク / Links

- GitHub: https://github.com/YUGOROU/1m-lm
- 設計ドキュメント / Design doc: `docs/1m-japanese-lm-design-v0.1.md`
- 評価設計 / Eval design: `docs/eval-design-v0.1.md`
