# KCIA v151.10 — Local ANNA (default ON)

v151.9 をベースに、Activation Nearest-Neighbour Alignment (ANNA, https://github.com/the-puzzler/ANNA) の数式を独立実装。D-ANNA、ピア間活性化交換、通信プロトコル変更は一切なし。教師モデルも追加しない。

- Causal LM の PT（Qwen3.5 chunked head を含む）、SFT、PPO Actor、GRPO Actor の学習損失へ追加。SFT preference の追加 forward、PPO reference auxiliary、Critic、推論、rollout 生成には適用しない。GRPO の報酬差がないグループは従来どおりスキップ。
- デフォルト ON、係数 0.05、4 microstep ごと（step 0 を含む）。CLI `--no-anna`、`--anna-weight 0` または環境変数 `KCIA_ANNA=0` で無効化。`--anna-weight` は 0〜1 の範囲。GUI/Colab は既存の学習コードを通じてデフォルト ON（専用 GUI 設定は未追加）。
- 既知の Transformer ModuleList（layers/h/blocks/block）から約25%、最大4層のブロック出力を使用。128有効トークンまで等間隔サンプル、パディング除外、深さに応じ k=32→4、候補数に応じ縮小。3トークン未満、未対応形状・構造、勾配なしではスキップ。保持するブロック出力の論理容量は合計64MiBまで（全体の追加ピークメモリ上限を意味しない）。
- FP32 のバッチ方向標準化と L2 正規化、勾配なしの近傍選択、Gram 行列経由の二乗距離。近傍とアンカーの両方に勾配。元リポジトリのハイパーパラメータ・対象表現とは異なる LLM 向け軽量版。ウォームアップなし。
- フックは対象 forward だけに設置し例外時も除去。補助損失は checkpoint 内部で作らず forward 後に計算。従来の reentrant checkpoint で勾配なしの出力しか見えない場合はスキップ。PPO stale rollout の補助グラフは再収集前に破棄。
- 既存の optimizer、LoHA/LoRA、署名、room manifest、wire 形式は変更なし。既存ルームにも適用可能。学習 loss には正則化項が加わるため従来の training loss と直接比較しないこと（評価損失は不変）。

## 検証

`OMP_NUM_THREADS=1 PYTHONPATH=. python -m pytest -q tests/test_v15110_anna.py tests/test_mixed_learning_v65.py tests/test_v15064_grpo_chat.py --disable-warnings --maxfail=1` — CPU 20件成功。ANNA数式・勾配の直接計算との一致、非reentrant checkpoint、無効化、短い有効トークン、例外時フック解放、定数行の有限性、KCIA run_step 上の LoHA 勾配変化、従来の混合学習・GRPO の回帰。実HFモデル、CUDA/MPS、WAN、長期収束・性能、全テストは未検証。ANNAによるLLM汎化改善は未確立。
