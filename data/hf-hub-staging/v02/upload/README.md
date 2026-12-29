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

# 1M Japanese LM (artificial language v0.1 / v0.2)

100万パラメータの日本語言語モデル。人工言語を学習させ、ルールベースの変換器が日本語の表層形のみを担当する設計の実証実験です。v0.1（300Mトークン）とv0.2（500Mトークン、語彙・ドメイン拡張版）の2つのチェックポイントを公開しています。

A 1M-parameter Japanese language model. An experimental proof-of-concept where the model learns a designed artificial language and a rule-based converter handles only Japanese surface realization. Two checkpoints are published: v0.1 (300M tokens) and v0.2 (500M tokens, expanded vocabulary and domains).

## モデル概要 / Model Overview

### v0.1（`checkpoint.pt`）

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

### v0.2（`checkpoint-v02.pt`）

| 項目 / Item | 値 / Value |
| --- | --- |
| パラメータ数 / Parameters | 693,248 (vocab 279) |
| アーキテクチャ / Architecture | Looped Transformer (prelude 1 + recurrent 2 × 8 iterations + coda 1) |
| 隠れ次元 / Hidden size | 128 |
| FFN次元 / FFN size | 256 |
| ヘッド数 / Attention heads | 4 |
| 語彙サイズ / Vocab size | 279 |
| 学習トークン数 / Training tokens | 500M |
| 学習ステップ / Training steps | 244,141 |
| 最終loss / Final loss | 1.2266 |
| 学習ハードウェア / Training hardware | RTX Pro 6000 (HF Jobs) |
| 学習時間 / Training time | ~1h52m |

## 設計 / Design

これらのモデルは**人工言語**（v0.1 / v0.2）を学習しています。人工言語のトークン列と意味データ・日本語文の間は、情報損失なく往復できます。

These models learn a **designed artificial language** (v0.1 / v0.2). The token sequences, meaning data, and Japanese sentences are losslessly interconvertible.

```
意味 (Meaning) ←→ 人工言語トークン列 (tokens) ←→ 日本語文 (Japanese)
     encoder/parser が完全な逆変換      realizer がルールベースで表層形のみ担当
     encoder/parser: exact inverses      realizer: dictionary + explicit rules only
```

### 人工言語v0.1のトークン文法 / v0.1 token grammar

```
@decl|@int  @plain|@polite  @past|@nonpast  @pos|@neg
[@time time:X] [@loc n:X] [@goal n:X] [@with n:X] [@obj n:X]
@v v:<key> @end
```

語彙 / Lexicon: 動詞26 / 名詞49 / 時間表現19（日常会話ドメイン: 飲食・予定など）
26 verbs / 49 nouns / 19 time words (daily conversation domain: food, schedules, etc.)

### 人工言語v0.2の拡張 / v0.2 extensions

v0.2 adds two sentence types, adjective modification, adverb slots, counters, and new domains (hobbies, travel, family/pets):

```
動詞文 / verb sentence:
@decl|@int  @plain|@polite  @past|@nonpast  @pos|@neg
[@time time:X] [@loc [a:X] n:X] [@goal [a:X] n:X] [@with [a:X] n:X]
[@obj [a:X] n:X [num:N c:X]] [@adv adv:X]
@v v:<key> @end

述語文 / predicative sentence:
@decl|@int  @plain|@polite  @past|@nonpast  @pos|@neg
[@time time:X] @topic n:X @pred a:<key> @end
```

語彙 / Lexicon: 動詞38 / 名詞65 / 時間表現22 / 形容詞22 / 副詞10 / 助数詞10（ドメイン: 飲食・日常動作・趣味・旅行・家族/ペット）
38 verbs / 65 nouns / 22 time words / 22 adjectives / 10 adverbs / 10 counters (domains: food, daily actions, hobbies, travel, family/pets)

入力時の矛盾は `normalize()` が自動修正します（時間表現の向きが話枠の時制より優先、スロット違反は除外して通知）。
Input contradictions are auto-corrected by `normalize()` (time-word orientation wins over frame tense; slot violations are dropped with notification).

## 評価結果 / Evaluation

### v0.1（300Mトークン）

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

### v0.2（500Mトークン）

| 指標 / Metric | 値 / Value |
| --- | --- |
| 文法valid率 / Valid rate | 1.000 |
| 制約clean率 / Constraint-clean rate | **1.000 (違反0/128 / 0 violations)** |
| Prefix継続clean（学習分布）/ Prefix clean (train) | 1.000 |
| Prefix継続clean（未見組み合わせ）/ Prefix clean (unseen compositions) | **0.984** |
| 汎化ギャップ / Generalization gap | +0.016 |
| LLM judge: naturalness | 3.94 / 5.00 |
| LLM judge: meaning_correspondence | **4.88 / 5.00** |
| LLM judge: domain_appropriateness | **4.50 / 5.00** |

**v0.2は語彙193→279・意味空間が約120億倍に拡大しても、無条件生成の制約違反ゼロを維持** — 学習可能性が規模と語彙拡張で崩れないことを確認。ドメイン拡張により domain_appropriateness も 3.50→4.50 に改善。

**v0.2 maintains zero constraint violations in unconditional generation despite vocab 193→279 and a ~12-billion-fold larger meaning space** — learnability holds at scale. Domain expansion also improved domain_appropriateness from 3.50 to 4.50.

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
# v0.1 / v0.2 either checkpoint works
uv run python -m m1_japanese_lm.chat --ckpt checkpoint.pt
uv run python -m m1_japanese_lm.chat --ckpt checkpoint-v02.pt
```

### Web UIで対話 / Web UI

```bash
uv run python -m m1_japanese_lm.chat --ckpt checkpoint-v02.pt --serve --port 8000
# ブラウザで http://127.0.0.1:8000 を開く / Open http://127.0.0.1:8000
```

### Pythonから使用 / Python API

```python
from pathlib import Path
from m1_japanese_lm.chat.core import Frame, build_prefix, generate_utterance, load_model

model, device = load_model(Path("checkpoint-v02.pt"))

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
| `checkpoint.pt` | v0.1 学習済みモデルの重み（PyTorch state_dict + config）|
| `config.json` | v0.1 モデル設定（ModelConfig）|
| `checkpoint-v02.pt` | v0.2 学習済みモデルの重み（PyTorch state_dict + config）|
| `config-v02.json` | v0.2 モデル設定（ModelConfig）|

## ライセンス / License

MIT License. 詳細はリポジトリのLICENSEファイルを参照。
See the LICENSE file in the repository for details.

## 著者 / Author

Yugo Ito — build@yugoito.dev

## 関連リンク / Links

- GitHub: https://github.com/YUGOROU/1m-lm
- 設計ドキュメント / Design doc: `docs/1m-japanese-lm-design-v0.1.md`
- 人工言語v0.2設計 / Artificial language v0.2: `docs/artificial-language-v0.2.md`
- 評価設計 / Eval design: `docs/eval-design-v0.1.md`
