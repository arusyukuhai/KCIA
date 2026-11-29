# KCIA v150.44 — 認証済みジャーナル統合のShard書き込み高速化・クラッシュ回収

## この変更が解決する部分

従来からKCIAには、署名付きイベントを含むモデル状態を凍結し、Content-Addressed Shardで新しいモデルを作り、クォーラムの承認後に旧世代のジャーナルを認証済みCarryへ安全に引き継いで退役させる仕組みがあります（Certified Epoch Compaction）。これを無条件のインプレース上書きへ置き換えると、クラッシュやP2P再参加時に一意な正しい状態へ復元できなくなります。

今回のv150.44では **そのプロトコルと重み計算方法は変えず**、最も大きなI/Oの一つである **新Epochのチェックポイント書き出し**を改善しました。

1. `patchlib/epoch_shard_stage_v15044.py`：認証前の生成Shardを専用 `.compact-export-staging/stage-<UUID>` にだけ書く。既にCanonical Storeへ保存済みでSHA-256検証可能なShardはコピーしない。新ShardはCPU上でハッシュを求め、最大2スレッド、未完了3Shardまでの**有界パイプライン**で生成する。
2. `patchlib/shards.py`：現行フォーマットと通常のAPI互換性を保ちつつ、Certified ExportだけShard保存コールバックを受け付ける。公開する `.fmanifest` とSemantic SHA-256、行列の数値データ・Shardハッシュは従来と同じ。
3. `patchlib/epoch_export_v57.py`：まずFreeze済み重みをStagingへ書き、**署名付き切断点とベース不変性を先に検証**。正常なときだけShardを**同一ボリューム内のハードリンク**でCanonical Storeへ公開し、従来の全Shard SHA-256検証・fsync・署名付きReceipt発行へ進む。容量不足や改ざんによる失敗はStage削除で戻せる。
4. `patchlib/elasticnet.py`：起動時に、前回プロセス異常終了で放置されたStagingだけを回収。現在稼働中のStageはアドバイザリロックで保護。**署名済みイベント・正規のモデル・既存の認証済みShardは削除しない**。
5. `patchlib/disk_health_v86.py`：`python kcia.py disk-reclaim --journal <path>`（停止中専用）でも未使用Staging領域を回収できる。

## ベンチマーク（CPU・一時ディスク）

約32 MiB / 1 MiB Shardの合成チェックポイント保存＋SHA検証。1Shard書き込みごとに5 msを模擬した場合、旧経路0.258〜0.297秒、新経路0.148〜0.157秒でした。ファイルが十分速い通常の一時ディスクでは旧経路0.08〜0.12秒、新経路0.12〜0.14秒程度で、**若干遅くなる場合もありました**。この数値は合成テストであり、Qwenの実際のモデル統合が何倍速くなるかを示すものではありません。

## 復元とディスク空間に関する重要事項

- **認証後の旧ジャーナル退役ルールは一切緩和していません。** Quorum Certificate、全Shard検証、新Epochポインタ、Carry等が揃うまでは署名付きイベントを削除できません。
- Stagingは最大3Shard分のキュー以外にモデル全体の二重コピーを持ちません。ただし、実際に変更される重みを新しい完全チェックポイントとして保存するための物理空き容量は依然必要です。**モデルが約2 GiBなら、新Epoch認証前には相応の追加空き容量が必要**です。
- 既に前版で共通オブジェクトストアに書かれた、参照関係不明なShardや正常なチェックポイントを無条件削除しません。今回の回収対象は専用Staging領域に限定します。
- 完全な「既存重みのページ単位COW差分だけをP2P証明する」方式は、チェックポイント形式・同期プロトコル・再参加認証の変更が必要な**別の設計課題**です。今回実装したと偽ってはいません。
- Windowsの保存ロックは `msvcrt`、macOS/Linuxでは `fcntl` を利用。実機Windows・macOSの長時間負荷試験、P2P実ネットワークの中断試験は未実施です。

## 検証

- Python：Epoch凍結、署名付きExport、ジャーナルGC、復元、Shard、ディスク保護など関連 **128件成功**。
- 新規：同一モデル・同一パラメータで旧保存とManifest/Shardバイト一致、ENOSPC途中失敗時に未認証Shardを公開しない、異常終了したStageの回収、稼働中のStage保護、ハッシュ不一致拒否、シンボリックリンク拒否。
- 検証はローカルCPU/ファイルシステムで実施。特に実際の大規模QwenをMac/MPS上で最後まで学習できたと示すものではありません。

## ディスクが既に満杯のとき

学習・KCIA GUIを完全停止した後、対象ルームの `events.sqlite3` を使って次を実行してください。

```bash
python kcia.py disk-report --journal "/Users/al/Library/Application Support/KCIA/.kcia-gui/rooms/<ROOM>/peers/<PROFILE>/events.sqlite3"
python kcia.py disk-reclaim --journal "/Users/al/Library/Application Support/KCIA/.kcia-gui/rooms/<ROOM>/peers/<PROFILE>/events.sqlite3"
```

作業中のフォルダ削除や、`events.sqlite3`, `.fplog`, Epoch Checkpointの手動削除は避けてください。容量が回復しない場合は、`disk-report`で物理容量の内訳を調べる必要があります。
