# 1m-japanese-lm

1Mパラメータの言語モデルに自然な日本語を話させる研究プロジェクト。

小型Transformerが効率よく獲得できる**人工言語**を設計し、モデル本体が意味の理解と
内容の生成を担い、規則ベースの変換器（realizer）が日本語の表層化のみを担当する。
realizer は辞書と明示的な規則のみを使い、外部知識を持たない。

- 公開モデル（v0.1 / v0.2 のチェックポイント）: https://huggingface.co/YUGOROU/1m-japanese-lm

## 現状

- 人工言語 v0.1 / v0.2 を設計・実装済み。エンコーダとパーサが完全な逆変換であることをテストで検証
- v0.1: 300Mトークンの本番学習済み（最終loss 1.0495、制約クリーン率 1.000）
- v0.2: 語彙・ドメイン拡張版（語彙279トークン）。500Mトークンの本番学習済み（最終loss 1.2266、制約クリーン率 1.000）
- 評価基盤: 制約充足率・Prefix継続一貫性・distinct-n に加え、LLM-as-a-judge による自然さ・意味対応・ドメイン適切性の評価
- チャットUI（CLI / Web）あり
- WSP（固定重みマーカー方式）を設計・検証し、現設計では学習を阻害することを確認して無効化済み（経緯は docs/wsp-design-v0.1.md）

## ドキュメント

- 研究設計: [docs/1m-japanese-lm-design-v0.1.md](docs/1m-japanese-lm-design-v0.1.md)
- 実装計画: [docs/plan-v0.1.md](docs/plan-v0.1.md)
- 人工言語仕様: [v0.1](docs/artificial-language-v0.1.md) / [v0.2](docs/artificial-language-v0.2.md)
- 学習データ設計: [docs/data-design-v0.1.md](docs/data-design-v0.1.md)
- 評価基盤設計: [docs/eval-design-v0.1.md](docs/eval-design-v0.1.md)
- WSP設計と検証結果: [docs/wsp-design-v0.1.md](docs/wsp-design-v0.1.md)

## 開発

```bash
uv sync          # 依存関係のインストール
uv run pytest    # テスト（約10,700件）
```

## 使い方

### データ生成

```bash
# 小規模データ（jsonl）
uv run python -m m1_japanese_lm.data \
    --out-dir data/v02-smoke --train 10000 --valid 1000 --test 1000 --seed 0

# 大規模データ（バイナリ + holdout分割）
uv run python -m m1_japanese_lm.data.scale \
    --out-dir data/scale-v02 --train-tokens 500000000 \
    --holdout data/holdout-v0.2.json --create-holdout --holdout-fraction 0.1
```

### 学習

```bash
uv run python -m m1_japanese_lm.train.pretrain \
    --data-bin data/scale-v02/train.bin --target-tokens 500000000 \
    --batch-size 64 --seq-len 32 --out data/ckpt
```

本番学習は HF Jobs で実行する（`hf jobs uv run`）。

### 評価

```bash
# 生成モデルの評価（valid率・制約違反内訳・Prefix継続一貫性・distinct-n）
uv run python -m m1_japanese_lm.eval \
    --ckpt data/ckpt/checkpoint.pt \
    --data data/scale-v02/valid.jsonl --holdout-data data/scale-v02/holdout.jsonl \
    --out data/eval --generate 128 --prefix-samples 64

# LLM-as-a-judge を追加（MISTRAL_API_KEY が必要。注入方法は AGENTS.md 参照）
uv run python -m m1_japanese_lm.eval ... --judge-model <model> --judge-samples 16
```

### チャット

```bash
# CLI
uv run python -m m1_japanese_lm.chat --ckpt data/ckpt/checkpoint.pt

# Web UI
uv run python -m m1_japanese_lm.chat --ckpt data/ckpt/checkpoint.pt --serve --port 8000
```

## ライセンス

未定（LICENSE ファイルはまだありません）。
