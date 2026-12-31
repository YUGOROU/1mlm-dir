# 100万係数の対話モデル研究

[実験報告](REPORT.md) ｜ [試験の設定](notes/) ｜ [再現コマンド](run.sh) ｜ [測定結果](results/)

**2026年12月31日、途中経過。** 公開版 v0.2 の検証、独自の小型モデル、人工言語の探索を分けている。既存の本番学習や推論の実装には変更を加えない。作業ブランチではこの下のファイルのみを更新する。評価が終わった項目から数値を追加する。新しい数値は [集計処理](scripts/aggregate_only.py) によって出力例、文字列、個別の配列を省いた。完全な評価記録が必要な場合は手元で該当の実験を再実行する。

- 公開モデルの重みを変えずに、制約を通る生成に保留関係が現れる頻度を調べた。元の評価の読み方は報告書 §1～2 にある。
- 生成前にモデルが7記号の計画を書いておくと、3件の生活相談を6文にまとめる試験で全往復成功が97/120から120/120へ上がった。条件変更と却下には追加の工夫が必要だった。
- 計画に含める案と説明の詳しさを別々に決めると、詳細な説明は2段落までしか教えていないモデルでも、3段落18文に広げられた。未見の依頼で短文になった例を §13 に示す。
- 既に出た記号を使う確率の補正を、休日の再提案から趣味相談に移すと、6往復全正解が27/96から96/96に改善した。手書きの相談の結果は1/20だった。§14 に成功と失敗の分かれ目がある。
- 手書きの言い換えでは、既知の分布に比べて解釈や話題の切り替えが弱い。自由な日常会話の成立はまだ示せていない。複数の実験の最高値を一台のモデルの成績として扱わないでほしい。

## まず動かす

このディレクトリで Bash と Python 3.12 を使う。検証環境は Linux の CPU、PyTorch 2.16.0+cpu。推論・学習用のデータや重みは `work/` に作り、GitHubには入れない。公開版を使わない単体試験にはアカウントやネットワーク接続は要らない。

```bash
cd research/one-million  # GitHubのブランチのルートから
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests
python scripts/validate_research_contract.py research-contract.yaml
DRY_RUN=1 bash run.sh sources release wsp
```

公開物を使う場合、`sources` で別の固定版作業ツリー、HFの重みと設定、500万トークン版の列を揃える。ダウンロード後にSHA-256とリビジョンを検証する。既に持っていれば `M1_UPSTREAM` と `M1_HF` に対応するディレクトリの絶対パスを入れる。`sources` の実行前に手元の作業ツリーを切り替える必要はない。実行コマンドは同一パスの集計を再生成するので、元の結果を比較に残す場合は別のコピーで実行する。

```bash
bash run.sh sources release
bash run.sh wsp
bash run.sh small history
bash run.sh search transfer marking
```

日本語の実験では `bash run.sh corpus` でデータを取得する。人間の対話は RealPersonaChat の CC BY-SA 4.0、合成の Meguru 2資料は提供元の CC0 表記を参照。出典、分割と除外条件は [報告書 §8](REPORT.md) と [取得処理](lab/corpora.py) に記載。人間の対話本文、公開版の重み、取得したコーパスそのもの、人間の会話で学習した重みを再配布しない。GitHubに個別の数値配列（`.npz`）は置かない。集計済みの結果はJSONで確認できる。対話別の配列が必要な場合は各評価を実行すると再生成される。

```bash
# 先に small を実行する。独立の日本語統合版と確認用の会話
bash run.sh corpus joint japanese
python -m lab.chat --model work/joint/shared.pt --trace

# 7記号の計画、再提案、未知の名前、長文、習慣の相談
bash run.sh days revisions followup names topics wording paragraphs outline activities gain

# 日本語への転移と追加実験
bash run.sh compare-proxy compare compare-views
bash run.sh mixed
# 人間会話の独立比較には先に spoken が必要
bash run.sh spoken bits
```

`/reset` で対話内だけの辞書と履歴を消去し、`/quit` で終了する。全探索・全再学習には長いCPU時間がかかる。現在の作業ブランチでは評価途中の項目、最終試作の重み、配布確認の一部は未収録。途中の計画と最終的な選択は分けて読む。
