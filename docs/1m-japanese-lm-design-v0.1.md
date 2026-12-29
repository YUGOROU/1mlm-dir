# 1M日本語言語モデル：研究設計 v0.1

2026-12-28　研究構想段階（具体的な数値・構成は検証候補）

## 1. 研究目標

**1Mパラメータの言語モデルが、自然な日本語を話す。**

人間向けの自然言語をそのまま学習するのではなく、小型Transformerが効率よく獲得できる人工言語を設計する。モデル本体は意味理解・内容生成・対話を担い、規則ベースの変換器は日本語の表層化のみを担当する。入力変換も意味や答えを新たに供給しない。

研究者の方針は、Tokenizer設計と事前学習から行い、1Mのパラメータ制約を保ったまま大規模・高品質なデータで学習すること。WSPやLooped Transformerなどの技術と人工言語を組み合わせ、固定パラメータ数での能力向上を検証する。

## 2. モデルアーキテクチャ

候補：Weight-Space Programming（WSP）＋ Looped Transformer。

```text
人工言語トークン
  ↓
Prelude 1層
  ↓
Recurrent Block 2層 × R回
  ↓
Coda 1層
  ↓
人工言語トークン
```

暫定的な構成候補：

| 項目 | 候補 |
| --- | --- |
| 語彙サイズ | 2,048 |
| Hidden size | 128 |
| FFN intermediate size | 256 |
| Attention heads | 4 |
| Position encoding | RoPE |
| Activation | SwiGLU |
| Normalization | RMSNorm |
| Embedding | 入出力共有 |
| 独立ブロック | Prelude 1 + Recurrent 2 + Coda 1 |
| パラメータ数 | 約92万（追加回路・反復条件付け等によって変動） |

R=8の場合は18層分の計算を実行するが、18層の独立した重みと同等の表現力を保証するものではない。反復数、学習時の反復条件付け、WSPに割り当てる回路は未決定。

WSPで規則的な計算を重みに直接埋め込むことを検討し、事前学習によって言語能力を獲得する。WSPで追加する固定重みも1M予算に算入する。

## 3. 人工言語の設計

人間向けの読みやすさよりもモデルの学習容易性を優先する。具体的な原則は人間が固定せず、探索の対象とする。

- 語順、構文、意味役割の表現
- 時制・否定・敬意・語調の符号化
- 語彙の粒度、形態素、複合語の構成
- 係り受け、照応、入れ子構造
- Tokenizerの分割・融合規則
- 固有名詞等の可逆な未知語表現

暫定例：「昨日はコーヒーを飲みませんでした。」

```text
<DECL> <POLITE> <PAST> <NEG>
<TIME> YESTERDAY <OBJ> COFFEE <V> DRINK <END>
```

上記は人間向けのトークンラベルであり、実際の言語仕様ではない。日本語の表層化に必要な情報を残し、意味・時制・否定・語調を変換器側が勝手に補わないことを重視する。

## 4. RLによる言語設計の自動探索

研究者の方針：実際の言語モデルのアーキテクチャを模倣した軽量Transformerと人工言語の原則設計Policyを用意し、RLでTransformerが学びやすい言語設計を探索・最適化する。RLはランダム初期化から開始する。設計Policy自体は言語モデルである必要はない。

```text
言語設計Policy（ランダム初期化）
  ↓ 原則・規則をサンプリング
Grammar + Tokenizer
  ↓ 共通の意味データを符号化
Proxy Transformer（毎回新規初期化）
  ↓ 固定計算予算で事前学習
未見データで評価 → Reward
  ↓
PolicyをRL更新
```

### 探索・評価の候補

- 離散Actionを選択する小型MLPやGRU等のPolicy。具体的なRLアルゴリズムは未決定。
- 全候補が同一の意味データを損失なく表現できることを制約とし、情報を落とす言語や答えを先に供給する変換器を排除する。
- Proxyを候補ごとに初期化し、モデル容量・訓練計算量を揃える。
- Reward候補：意味内容あたりのNLL（異なるTokenizer間でトークン単位のPPLを直接比較しない）、未見の概念の組み合わせ・対話の正答率、トークン数・辞書サイズ。
- 同一の探索予算でランダム探索をベースラインにする。上位候補とランダム候補を本番1Mモデルで再評価し、Proxyの順位が本番性能を予測できるかを検証する。
- Policyの探索用評価セットとは独立した最終評価セットを用意する。

## 5. 本学習

探索で得た言語とTokenizerを用い、1Mモデルを事前学習する。高品質かつ多様なデータを大量に用意し、Chinchillaの計算最適点に拘束されず、固定パラメータ数での学習量を拡大する。過学習や収穫逓減にも留意し、未見評価で改善を確認する。データ生成方式・学習量・カリキュラムは未決定。

## 6. 検証と成功条件

- 通常の日本語で学習した同規模モデルとの比較
- ランダム設計言語 vs RL探索言語
- Looped Transformer・WSPの有無の比較
- Proxy評価と本番1Mモデルの順位相関
- 未見語彙の組み合わせ、多ターン対話、意味の正確性、日本語の自然さを評価
- 変換器は辞書・明示規則に限定し、その規模も公開してモデル外の知識や推論による見かけの性能向上を排除する

最終的に日本語の自然さだけでなく、**発話内容を決めているのが1Mモデル自身であること**を実証する。

## 7. 未決定事項

人工言語の探索空間の厳密な定義、Proxyのサイズ、Rewardの重み、RLアルゴリズム、WSPの適用箇所、事前学習データの規模・生成方式。研究者が決定するまでは候補として扱う。

## 参考文献

- [Towards Looped Models Done Right, Part I: Topology, Input Injection, Recurrent-State Design](https://arxiv.org/abs/2610.23036)
- [WeightCode: Installing New Capabilities into Neural Networks via Weight-Space Programming](https://arxiv.org/abs/2611.25476)
- [Examining the Inductive Bias of Neural Language Models with Artificial Languages](https://aclanthology.org/2021.acl-long.38/)
- [Assessing the Cross-linguistic Utility of Abstract Meaning Representation](https://aclanthology.org/2024.cl-2.1/)
- [Compositional Languages Emerge in a Neural Iterated Learning Model](https://arxiv.org/abs/2002.01365)
- [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759)
