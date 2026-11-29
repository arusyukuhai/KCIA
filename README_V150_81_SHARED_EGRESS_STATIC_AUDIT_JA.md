# KCIA v150.81 — 共有送信帯域の静的監査

- ElasticNode の更新・Critic・Trajectory（既存の更新キュー）、LiveSnapshotLink の Manifest/Shard、所有者証明付き Genesis ファイル送信を同一の FIFO 予約スケジューラに接続。各経路の AIMD / SCTP フロー制御は維持する。
- `KCIA_EGRESS_TOTAL_MIB` (0.25〜256 MiB/s、既定32) が新しい総ペイロード速度設定。未設定なら旧 `KCIA_GOSSIP_TOTAL_MIB` を使用。旧設定は Snapshot/Genesis にも適用される点に注意。各経路の `KCIA_PATCH_RATE_MIB` / `KCIA_SNAPSHOT_RATE_MIB` は独立した上限として残る。
- Snapshot 同期中の更新キュー停止とフレーム間の全面停止を廃止。`--snapshot-priority snapshot` のローカル optimizer 停止は変更しない。Snapshot 単独の速度は低下する場合がある。
- 帯域の予約を同期的に計上してから待つ。既に計上したバーストの待機キャンセルは速度予算を返却しない。共有 Snapshot のペーシング閾値を256 KiBへ縮小（フレーム分の超過あり）。Genesis も256 KiB毎にペース制御する。
- 大型 Manifest の SHA-256 をワーカーへ移す。Manifest 圧縮ジェネレータの終了を明示し、Shard 先読みスレッドが終了する前にファイルを閉じないよう反復キャンセルに対応。各ストリームの開始ヘッダにもフロー制御を追加。
- 既存 `gossip_charged_mib` は更新系だけの値。`egress_charged_mib` / `snapshot_charged_mib` / `genesis_charged_mib` を追加。

総予算はローカルの単一 Trainer 内、ペース制御に到達したエンコード済みペイロードの持続的な送信速度を対象とする。送信前の厳密なトークンバケットではなく、初回バーストや送信途中で失敗した未計上端数、制御フレーム、世代切替の制御キャリア、SCTP再送、TURN/DTLSのオーバーヘッド、別プロセス、単独CLI転送は対象外。TURN全体の帯域推定・優先度付き厳密QoSではない。極低速かつ多数の接続では従来の受信・Snapshot停滞タイムアウトに達する可能性がある。Critic/TrajectoryのNEED読み出しRAM管理も今回の対象外。

ワイヤ形式・Journalスキーマ・署名形式は不変。静的監査のみ。追加回帰テスト5件は未実行、実学習・推論・WAN・pytest・性能測定は未実施。
