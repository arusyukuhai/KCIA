# KCIA v151.1 — ロック順序の静的監査

- Critic/Trajectory の受信・旧Epoch排出・未処理Rollout適用・Live Evalでは、Critic gate → Actor ingress gate → Adapter lock の順に取得。Actorの受信確定処理はCritic gateを要求しない。学習中のCritic gateは維持し、ローカル署名処理の直前にActor gateを取得する。
- SQLiteの所有スレッドを変更しない。ローカルBehavior checkpointのForward検証のみモデルワーカーに移動し、検証から署名までの両gateを保持する。
- Live Evalの反復キャンセルでは協調停止フラグを設定し、ワーカー終了までgateを維持する。
- 分散Criticのデータ取得をキャンセル保護付きにする。外部データ取得がハングした場合、終了待機が長引く。

## 制約

同期的なCritic/TrajectoryのSQLite・モデル処理はイベントループ上に残るため、処理自体の実行時間による停止は解消しない。受信確定を待つ区間が増え、通信・学習スループットへの影響は未計測。外部プラグインや全ロックのデッドロック不在は保証しない。学習・推論・pytest・ネットワーク試験は未実施。新規回帰テスト4件を用意。
