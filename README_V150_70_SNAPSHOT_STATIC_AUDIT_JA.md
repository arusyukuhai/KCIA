# KCIA v150.70 — Snapshot・通信ライフサイクルの静的監査

v150.69を基準にコードを読んで修正。学習・推論・通信の実行試験を省略するという今回の方針に従い、回帰テストは追加のみ。実機の正常動作・性能改善率を保証するものではない。

## 修正

- `snapshot_live.py`: 新規送信のACKを初期化し、受信リセットが送信ACKを壊さないようにする。重複offer・満杯のoutboxによる状態の部分更新を防ぐ。検証中/キャッシュ調査中の受信リセットを拒否。切断したchannelからの遅延通知を無視する。
- `snapshot_live.py`, `shardp2p.py`: Live Snapshotの既存Shard検証を1要求ウィンドウずつワーカースレッドで行う。RTCイベントループ上では要求状態を更新するだけ。ハッシュ検査・最終検証・署名検証は維持。旧CLIの同期型ShardSessionは従来どおり。再接続後に古い調査結果を新しい接続へ反映しない。
- `shardp2p.py`: 部分Manifestを切断時に解放。BytesIOで全体コピーを避ける。型不正のNEEDを明示拒否。完了後のNEEDも拒否。圧縮先読みのキャンセル時は実際の読み取りの終了を待ってファイルを閉じる。開通済みone-shot DataChannelも開始する。
- `p2p.py`, `shardp2p.py`: one-shot転送の終了・タイムアウト時に待機タスクを取り消し、回収する。ローカルpatchの読み直し/二度目のデコードを省く。読み込み前にサイズを検査する。
- `async_ingest.py`: 終了後に処理されない受信キューの大型wire参照を解放。未受信・未コミットイベントは既存の署名付きinventory/NEEDで再取得する設計のまま。Journalの内容は削除しない。

## 境界

既存ルーム、Journal、署名、通信wire formatを変更しない。学習中のモデルやデータセットには変更なし。今回の対象回帰テストは `tests/test_v15070_snapshot_static_audit.py`。実行は後日可能。

```
python -m pytest -q tests/test_v15070_snapshot_static_audit.py tests/test_live_snapshot.py tests/test_snapshot_reconnect_regression.py tests/test_shards.py tests/test_v15016_snapshot_bulk.py tests/test_v15069_inbound_memory.py
```

未実施: pytest、学習/推論、Mac/MPS、CUDA、実WAN、耐久試験、実測ベンチマーク。既存全体テストの失敗は未解決。スレッドへの移動はハッシュ計算そのものの削減ではなく、RTC応答性改善を目的とする。
