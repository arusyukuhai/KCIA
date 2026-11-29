# KCIA v151.2 — イベントループ上の I/O 静的監査

- Snapshot offer の読込・解析・canonical JSON 化・SHA-256・Shard map 生成を worker に移動。検証した送信データと signed boundary の digest を一致させる。正常な再利用経路では manifest/shard の再検証を繰り返さない。
- Certified snapshot / compact snapshot は送信する canonical bytes の digest と semantic identity を検証してから公開する。接続・session の交代後は旧 prepare 結果を公開しない。
- Delta carrier 生成・import・検証と受信識別をキャンセル保護付き worker に移動。生成中に pin が外れないようにする。
- KCP82/KTR82 の署名検証を off-loop 化し、同じ header を index に使う。EventJournal の既存 thread-owned append worker を利用し、SQLite index は所有スレッドで更新する。呼び出し側の auxiliary fences は維持する。
- 同期 offer/ingest API は維持。通信・保存形式は変更しない。

制約: read_peer_events は個々の準備・受信の完了を待つため、同一受信ループ内の後続処理は遅延し得る。Critic tensor 演算、local trajectory 生成、inventory 全走査、SQLite index commit、受信側 manifest parse は今回の対象外。完全な非同期化ではない。準備済み manifest のメモリ保持時間が延びる場合がある。実行試験なし。回帰テストは追加のみ。
