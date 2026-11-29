# KCIA v150.49 — Qwen MPS OOM / 署名イベント追記時のディスク不足による異常終了を防ぐ

## 実ログで確認した2種類の異常終了

2026-11-24に提供されたログでは、Qwen3.5-0.8B、Mac MPS、LoHA物理rank 8、grad_accum 4、context 1024の環境で次の異常を確認しました。

- **MPS OOM**: MPS上限約4.27 GiB、約4.46–4.48 GiBを割り当てようとして失敗。1024→768→576→432→324→243トークンに縮小して再計算してもOOMが持続し、従来は `RuntimeError: MPS OOM persists even after PT microbatch replay` でワーカーが終了していました。5回のリプレイを実施してもMPS割り当ては後処理で約3.1 GiB残っています。
- **ディスク不足**: 署名付きイベント1件はログで約94.7 MB。`DiskPressureError: signed event append: free=212 MiB, required=610 MiB` がエンジンのローカルSeal処理から伝播してワーカーを終了させていました。従来の「ステップ開始前の512 MiB予約」だけでは、大きな署名イベントを保存できるとは限りません。

最後の再起動時には `recovered=10 events`、fast-resumeもevent=10に復元しています。ログ上、問題の失敗時に未署名の追加アップデートは発行されていません。

## 実装内容

1. `mps_memory_v15031.py` は5回の再試行後にのみ特定の `MpsOOMExhausted` を送出し、他の無関係なRuntimeErrorやNonfiniteエラーは従来どおり扱います。
2. `elasticnet.py` はこの例外だけを捕捉。全未確定勾配がゼロ化されたことを前提に **同じoptimizer accumulation window内のmicrobatchステップ数も巻き戻して破棄**し、署名済みジャーナル・最後のAdamW stepを維持したまま `mps-pressure` 状態で学習のみ保留します。その他のP2P・Epoch処理はイベントループ上で継続します。
3. `mps_capacity_hold_v15049.py` はMPS driver allocationsと推奨GPUメモリを使って空き容量を測定します。**30秒以上、かつデフォルト1024 MiB以上のheadroom**ができた場合だけ既に縮小したコンテキストで訓練を再試行します。数値は `KCIA_MPS_RESUME_HEADROOM_MIB` で上書き可能ですが、単純に下げると再OOMし得ます。
4. `signed_append_wait_v15049.py` と `elasticnet.py` で、ローカル署名イベントのSQLite書き込み前に発生した `DiskPressureError` をワーカー終了にせず、**実際に不足した追加必要バイト数**を用いて容量回復を待ち、同じ未確定アップデートを再Sealします。待機中は新しいoptimizer stepを開始しません。RTCや署名付きの既存履歴は維持します。
5. `disk_health_v86.py` に追加容量・予約容量を示す例外属性を追加し、少なすぎる見積もりでSealを何度も繰り返すビジーループを防ぎます。
6. `live_telemetry.py` と `training_health_v15041.py` はMPS容量待機を **「MPSメモリ不足で学習保留中」** として表示します。既存のディスク待機表示も維持します。

## 重要な制限

- **MPSの物理メモリ不足そのものを解消する修正ではありません**。空き容量が戻らなければ学習は安全な保留状態に留まります。実機でQwenを確実に走らせたい場合は、競合アプリ/EVALを閉じる、対応するGPUメモリの多いMacを使う、CPU学習を選ぶ、より小さいモデルに変更する等が必要になる可能性があります。
- PyTorchの `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` はシステム全体のメモリ枯渇を引き起こし得るため推奨しません。MPS fraction 0.8もそのままです。
- 例外発生時の **未確定 microbatch 勾配は安全上破棄します**。既に署名済みのイベントは保護されます。十分なディスク容量がないままユーザーが停止すると、最後の未署名ブロックを保存できない場合があります。
- 512 MiBの固定reserveに加え、署名イベントの実際のサイズ（ログでは約98 MiB）だけの空きが必要です。ディスク満杯そのものの自動清掃や共有Shardの危険な削除は行いません。
- CPU上の模擬MPS障害・ディスク不足・既存Epoch/GUI/Qwenの回帰テストは実施していますが、**当方ではMac MPS実機での長期間再現検証はできていません**。本番の無停止保証ではありません。

## テスト

```
PYTHONPATH=. pytest -q tests/test_v15049_mps_disk_holds.py \
  tests/test_v15031_mps_oom_recovery.py tests/test_v15038_qwen_oom_recovery.py \
  tests/test_v15039_qwen_nonfinite_replay.py tests/test_v15043_disk_progress.py
```

他にv150.48以前の通信、差分・Epoch、Shard、Qwen、GUIテストをまとめて実行し、関連192件が通過しました。
