# KCIA v150.79 — 混合学習・LoHA 静的監査

v150.78 からの変更。ユーザーの方針に従い、学習、推論、pytest、ベンチマークは未実行。

- `local_training_v110.py`: PT backward 後に精度計測を済ませ、outputs/loss を解放してから SFT/RL に移る。精度処理は関数化してロジットの別名も保持しない。SFT loss も backward 後に解放。PPO/GRPO の Actor 勾配ノルムを読み取り専用でデバイスごとに集約。GRPO の inf clip を除去し、PPO の異なるデバイス間のテンソル加算を回避。
- `mixed_learning_v65.py`, `mixed_kernels_v110.py`: stale PPO 軌跡再取得前に古い Actor グラフを解放。entropy 係数ゼロでは診断値だけを計算し、autograd グラフを作らない。Critic 特徴量の log-softmax と entropy を再利用（detach）。受信 trajectory の Critic 学習でも log-softmax を再利用し、Actor ロジットと更新済み Critic 勾配を早期解放。PPO の device 引数を正規化。
- `core.py`: LoHA rank^2 展開の経路選択で両因子の合計バイト数を使う。係数が 1 の乗算・ピア数ゼロの除算を省略。署名済み因子形式や数式は不変。浮動小数点の演算順序・ノルムの実装差による丸めの違いはあり得る。
- `tests/test_v15079_mixed_compute_static.py`: 7 ケースの回帰テストを追加、未実行。

制限: 32 MiB は因子展開経路の選択閾値であり、GPU メモリ全体の上限ではない。ハイブリッド経路の einsum は実装依存の中間領域を持ち得る。LoHA の専用融合カーネル、PT/SFT/RL の一括 forward、Optimizer/重み統合の完全なロールバックは未実装。実機での性能・収束・数値一致は未確認。旧版からの全体テストの失敗も未解消。通信形式、Journal schema、Checkpoint 保存形式は変更なし。
