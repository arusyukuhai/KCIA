# KCIA v150.75 — 勾配蓄積・OOM・保存終了の静的監査

ベース: v150.74。学習、推論、pytest、実機通信、速度計測は未実施。

- `accumulation.py`: Actorのoptimizer境界を共通化。Backwardは設定された `grad_accum` で割るため、途中flushでは実際の完了microbatch数に合わせて再正規化する。Elastic、単体CLI、旧P2P CLIの終了flushが対象。固定幅で学習率相当を下げる旧挙動からの意図的な変更。clipを無効にした場合もoptimizer更新前に有限勾配を検査する（デバイス単位の同期が増える）。失敗したoptimizer.stepを自動再試行する機能ではない。
- `mps_memory_v15031.py`: replayのresetで旧optimizer参照を解放。新規batch記録前のOOMを過去windowの成功として数えない。最小contextでの失敗・replay試行枯渇でも勾配とallocator cacheの解放を試みてからheadroom holdへ移る。
- `local_training_v110.py`: 逐次更新のPPO Critic勾配を更新直後に解放。Actorの蓄積はそのまま。
- `localprogress.py` / `paired_checkpoint_v75.py`: writerのdrainでキャンセルされても実行中の書き込みを待つ。SQLite tipをcaller側で取得してからworkerに渡す。elastic finallyで通常working writerの例外により後続cleanupが省略される経路を緩和。

## 検証境界
回帰テスト7ケース（うち2件はパラメータ化された同じテスト）を追加、未実行。静的構文・差分適用・ZIP・provenanceのみ確認。数値挙動と速度、GPU、全体テストの失敗は未検証。OOM途中のoptimizer.stepの原子的rollback、混合RLの再実行、強制kill中の保存は保証しない。既存の通信・Journal・Checkpoint形式は変更なし。
