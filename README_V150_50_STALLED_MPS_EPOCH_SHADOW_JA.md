# KCIA v150.50 — MPS長期保留・失敗したEpoch shadowの解放

## 2026-11-24の提供ログの結論

最新ログでは16:24まで `KCIA MPS CAPACITY STILL HELD: free_headroom_mib=791 needed_mib=1024` を繰り返しており、現在のルームは**学習していません**。前回までに復元された署名済み更新は10件ですが、保留中は新しいoptimizer更新も署名イベントも増えていません。また、14:41過ぎに `carry event exceeds configured byte cap` で、未公開の新Epochの `StreamingCertifiedRebase` がpoison化し、それ以降 `poisoned shadow` が繰り返し表示されます。これは安全上の失敗隔離ですが、未公開の別モデルを保持することでMetalの空き領域まで減らす可能性があります。

## 改修

- `patchlib/epoch_shadow_cleanup_v15050.py`：**公開前・移行フェンス前の失敗した世代だけ**、参照とメモリを解放。未公開モデルのOptimizer/SQLiteハンドルを閉じ、残存する署名済みsource journal、証明書、carryの**ディスク内容**、Checkpointを保持。移行中や既公開の世代は削除拒否。
- `patchlib/elasticnet.py`：`poisoned shadow`、イベントサイズ超過、MPSのprewarm OOMを検出すると、完了したprewarmタスクの参照を解放して未公開shadowを閉じる。MPS待機中は第二のGPUモデルを作るprewarmを抑止し、認証済みだが未公開のshadowもメモリ保護のため解放可。解放後は専用Metal workerでGC/キャッシュ解放を実施。最大サイズを超える署名済みイベントには、15秒ごとに繰り返しメモリ確保せず30分待機（履歴を破棄しない）。
- `patchlib/epoch_live_rebase_v52.py`：1回のcarry処理のデフォルトバイト上限を16→64 MiBへ。実際に許可された署名付きLoHA更新が16 MiBを超える部屋でも過度な拒否を減らす。最大256 MiBの絶対制約はそのまま。ソースの署名・ダイジェスト検証、1回の上限を超える通信は引き続き拒否。
- `patchlib/mps_capacity_hold_v15049.py`：保留再開基準は1,024 MiBから512 MiBに変更。低メモリでの短いテキストに再挑戦できる余地を確保するが、OOM時のretryは30秒から60秒、120秒、240秒…最大30分へ拡張。 `KCIA_MPS_RESUME_HEADROOM_MIB` で任意に戻せる。
- `patchlib/training_health_v15041.py`：GUIには利用可能なMetal空き容量と再開基準を表示し、WebRTCの生存を「学習進捗」と誤表示しない。

## 限界・安全条件

- これは**不足した物理GPU容量を作り出す修正ではありません**。MPS空きが戻らずQwen3.5-0.8Bのforward/backwardが実際に入り切らない場合には、再試行後にまた安全保留します。現在のMacの空きGPU容量を実測できないため継続学習の成功は保証できません。
- すでに使用中の学習プロセスにこのファイルを後から上書きしても反映されません。KCIAを完全停止し、v150.50へ更新し、**同じルームを再起動**してください。GPUが他アプリに使われている場合は、GPUを使うアプリを停止すると改善することがあります。32〜128トークンの小さい文脈で最初から試すと初回OOMを減らせる可能性があります（ただし既存学習の品質・効率は変わります）。
- 低VRAMのMacではCPU選択、より小さいモデル、または訓練用計算資源を増やす必要が生じ得ます。`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` はMac本体をメモリ不足にする可能性があるため推奨しません。
- WANの `signal.kcia.tech` keepalive timeout は別問題であり、今回の修正対象ではありません。
- ディスク容量不足が残る場合は**別途**容量を確保する必要があります。今回の修正では署名付きジャーナルを削除しません。

## 検証

Python CPU/mocked MPS関連回帰テスト162件成功。未公開shadowのクリーンアップ、公開中/フェンス中の拒否、MPS再開基準・指数バックオフ、GUI状態、前世代のP2P認証/Epoch/Shard復元など。実機Mac MPS長期稼働、WAN切断復帰は未検証です。
