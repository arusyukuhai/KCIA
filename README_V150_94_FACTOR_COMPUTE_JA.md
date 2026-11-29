# KCIA v150.94 — LoHA 因子演算の静的監査

v150.93 を基準にした変更。署名・通信・Journal・Checkpoint の形式や物理ランクは変更しない。

- 通常 Embedding: FP32/FP64、非 autocast、rank >= 2 で、2 個の token×hidden 出力が rank² の展開領域以下の場合、選択済み A,C から二つの rank-r 行列積を計算し Hadamard 積を取る。長いバッチ・低精度・autocast では既存経路を維持する。数学的に等価だが丸め順序は異なる。負の padding_idx を正規化して出力側の勾配も遮断する。
- Disk Embedding: dense FrozenDelta は part0 を参照する。F.embedding で範囲検査を維持する。
- Disk Linear: 小規模 LoHA FrozenDelta で既存の version-aware キャッシュを再利用する。大型・多数トークンの hybrid 経路は維持。Disk Linear/Conv1D/Embedding の remote が空の場合の除算を省略。
- Factor Ledger: 行列積で新規確保された一時テンソルに Hadamard 積とスケールをインプレース適用する。因子自体は変更しない。gather_rows は全行を同一ロック内で取得し、空入力でも poisoned 状態を検査する。行単位の既存演算順序は維持。

制約: 実行・性能試験を省略した静的監査。演算の数値一致、MPS/CUDA 互換性、学習収束、既存テストの失敗は未検証。Embedding の経路選択は中間テンソルの要素数による保守的なヒューリスティックであり、ピークメモリを保証しない。Ledger のロック範囲拡大により並行更新が待つ場合がある。専用融合カーネルや全密行列の回避は未実装。

回帰テスト: tests/test_v15094_factor_compute.py (9 ケース、未実行)。
