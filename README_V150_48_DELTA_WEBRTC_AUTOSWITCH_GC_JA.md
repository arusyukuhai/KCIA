# KCIA v150.48 — Delta-first WebRTC 配信、認証済み自動切替、限定安全GC（実験的）

## 主な実装

- **実際の WebRTC DataChannel に差分候補を接続**：v150.47の親Checkpoint＋差分候補を、既存の署名付き `generation-compact-delta-request` によって要求。元の圧縮済みDeltaを `kcia-sharded-state` 型の **transport-only carrier** に詰め、既存 `LiveSnapshotLink`/`ShardSession` のSCTP DataChannel、フレームバックプレッシャー、SHA-256とコンテンツアドレス再利用を使用。通信専用carrierはモデルCheckpointとして認証しない。
- **途中参加・切断復帰**：v2署名済み親EpochのManifest/Shardが不足していれば、従来の `generation-compact-snapshot-request` で正確な認証済み親を要求。親・差分候補・署名付きcutを揃え、受信者自身が全復元ハッシュを再検証してからv2クォーラム投票へ進む。再接続時は受信済みコンテンツアドレスShardを再利用する。
- **既存の認証済み自動Epoch切替に接続**：差分候補が多数決で認証されるまではモデルを変更しない。クォーラム証明書が既存のv2 Ledgerに永続化された後にのみ、通常の完全ManifestとCanonical Shardを再構成して検証し、既存の `stage_verified_local_view`、`LiveEpochSwitchService`、Carry引き継ぎ・書込境界へ渡す。単独の安全性の弱い「差分切替」を作らない。
- **旧候補の参照安全GC**：現行Epochの完全なCheckpointハッシュが全件検証済み、認証連鎖が存在し、該当データを使用中のDataChannel送信・復元がなく、候補の認証済みEpochが現行から2世代以上前のときだけ、KCIA専用の旧Delta候補ディレクトリを削除。未知のファイル/フォルダ、symlinkは拒否または保留する。
- **旧端末互換性**：`delta_first_v15048` の署名付きHELLO能力が一致するピアとのみ差分要求を行う。異なる能力のピアには既存の完全Checkpoint経路を残す。Epoch 1も従来の完全Checkpointのまま。
- **容量安全**：送信用carrierを作る前に圧縮済み候補の概算サイズと512 MiBの予約を確認。署名済みイベント削除、認証条件緩和、LoHAランク変更は行わない。

## 有効化

**既定は無効です**。従来のルームが暗黙に新しいWireプロトコルへ切り替わることを避けるため、GUIを以下のように起動した場合のみv2 TrainerとDelta-firstを追加します。

```bash
KCIA_DELTA_FIRST_LIVE=1 python kcia.py
```

CLIで明示的に学習プロセスを起動する場合は、従来の世代v2署名・委員会・モデル・データセット引数に加えて `--generation-v2-trainer --generation-v2-delta-first` を指定できます。委員会が署名済みでない場合は fail-closed となります。アダプターの元となるGenesis/モデルハッシュは不変です。

## 検証

- CPU上の合成データで、実際に同じバイト列を転送用のManifest/Shardへ分け、受信後に候補へ戻して全SHAと元の認証済み親Checkpointを検証する試験。
- signed controlバリデーション、親の認証が欠ける場合の拒否、私的Delta候補のpin/GC・未知ファイル保護、v150.47からのクォーラム投票/復元テストを含む。
- **制限**：この環境ではWebRTC WAN実機通信、Mac/MPS長時間実行、複数実ノードの自動切替・長期容量推移をまだ測定していません。静的に統合した経路とテストであって、実ネットワークのE2E成功を示すものではありません。

## まだ今回のGC対象外のもの

**共有Canonial Shardストアの旧オブジェクトを横断的に削除する処理は含まれていません。** 共有Shardは、復帰待ちピア、EVAL、親Deltaや署名済みCarryに参照される可能性があるためです。既存の証明済みJournal GCおよび独立したShard管理は維持しています。完全な共有Shard GCには、ピアごとのactive lease、全子孫Deltaの参照追跡、offline retentionポリシーを組み込む必要があります。今回「旧Shardを完全自動削除できる」と解釈しないでください。

差分候補の一部が破損した場合は拒否し、旧モデルの破壊的上書きはしません。初回Genesis/初回Epochや古いピアとの互換経路では、以前と同じく完全Checkpointに必要な容量を確保する必要があります。
