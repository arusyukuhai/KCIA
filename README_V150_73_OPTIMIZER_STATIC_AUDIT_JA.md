# KCIA v150.73 — Optimizer / worker static audit

v150.72からの静的監査。学習・推論・pytest・実機ベンチマークは実行していません。

- 通常のworking checkpoint: AdamWのstep・モーメントの完全性、範囲外のパラメータ番号、非有限・負・非整数step、負の二次モーメントを復元前に拒否。未初期化stateを保存時に生成しない。復元時にはモーメントを独立コピーし、対応するデバイスに直接配置。
- paired checkpoint: stepおよび二次モーメントの検証強化、clone後の転送を単一のto(copy=True)に変更。Actor/Critic両方の事前ステージングは維持。
- DiskAdamW: FP32パラメータとCPU mmapの自己コピーを省略。GPUからmmapへの直接copy_で明示的なCPU中間テンソルを省略。ディスク版の復元はパラメータ形状から導いたファイル長を検査し、復元途中の失敗後はoptimizerをpoisonedとして使用禁止。
- model_task: キャンセルが起きてもCPU/MPSのworkerが終了し、MPSの既存同期が完了するまでは呼び出し元にキャンセルを返さない。run_step_offloopもデータ取得・学習workerを回収。ブロッキングI/OやGPUカーネルを強制停止するものではなく、停止まで長くなる場合がある。未確定更新の永続化を保証する変更ではない。
- 通常working checkpointの復元をmodel workerに移動。SQLite tipは所有スレッドで先に取得。
- Criticの有限勾配チェックはデバイスごとに集約してホスト同期を削減。Critic基準重みのコピーを一回のto(copy=True)にする。

既存の通信プロトコル・Journalスキーマ・checkpointフォーマットは維持。破損状態は拒否される。性能改善は静的推定で、実測なし。MPSの同期境界は維持。追加回帰ケースは未実行。以前の全体テスト失敗は未解決。
