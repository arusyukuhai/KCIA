# KCIA v150.45 — 署名済みEpochに紐付くロスレス差分チェックポイント（実験的・オフライン）

## 目的と位置付け

v150.44 は完全モデルの Content-Addressed Shard を保存してから、Quorum Certificate によって新しいEpochを承認していました。モデルが大きい場合、全Shard保存と古い世代の退役を完了するまでの空き容量が問題になります。

今回のv150.45は **既存のv2 Quorum Certificateと完全Manifestのハッシュを一切変更せず**、すでに双方が認証済みの連続Epochに対し、次のEpochのShardを親Epochからの圧縮差分として保管できるロスレスなアーカイブ形式を導入します。**実際の稼働中モデル・P2P転送・世代移行をこの形式へ自動変更するものではありません。**

- `patchlib/epoch_delta_archive_v15045.py`: 認証済み親・子Manifest/Shardと署名付きQuorum Certificateを照合。内容が一致するShardは参照のみ、他は `xor-zlib`（親ShardとXOR差分）または `zlib`（新規データ）を選び、認証済み完全Manifestをそのまま同梱する。
- 親Shardの参照は必ず `(tensor name, shard index)` かハッシュが一致するShardに限定し、再構成後のすべてのSHA-256を検証する。パスとしてShardのハッシュ以外を受け付けない。ペイロード解凍にはサイズ上限を付ける。
- 生成時は独立した一時ディレクトリに書き、Shardをfsyncしてからディレクトリ名を原子的に公開。途中失敗は元Checkpointに影響しない。
- NumPyのベクトルXORを使用。4 MiBのXOR単体では当環境のPython逐次処理約156 msに対し約1.3 ms（約120倍）だった。**差分アーカイブ全体の速度・学習速度ではない**。
- `patchlib/epoch_delta_cli_v15045.py`: 公開鍵を明示的に指定した *read-only* SQLite認証Ledgerで、過去の署名付き全Epoch鎖を検証してからPack/Verify/Hydrateを実行。認証済みManifestに紐付かないDeltaは学習に適用しない。
- 復元は従来の`kcia-sharded-state` Manifestと、ハッシュ検証済みShardストアを作る。**復元が完了するまでは出力Manifestを公開しない。**

## 手順（オフライン）

**既存の認証済みEpoch 1、Epoch 2と各完全Checkpointが存在することが前提です。** v150.44の通常ジャーナルだけでは実行できません。学習停止中の検証用途を想定しています。実在する署名検証用公開鍵ファイルのパスと、Ledgerに固定されたルームID・Genesisハッシュを使って `trust.json` を作成します。

```json
{
  "room": "ROOM_ID",
  "genesis": "ORIGINAL_GENESIS_SHA256_64_HEX",
  "public_keys": {
    "PEER_ID": "/absolute/path/to/pinned-public-key.pem"
  }
}
```

例（パスは実際の認証済みファイルへ置換してください。未認証・別世代のチェックポイントを混ぜると拒否します）：

```bash
python kcia.py epoch-delta-pack \
  --ledger /path/to/compact-ledger.sqlite3 --trust /path/to/trust.json \
  --epoch 2 --parent-manifest /path/to/epoch1.fmanifest \
  --parent-store /path/to/epoch1-store \
  --target-manifest /path/to/epoch2.fmanifest \
  --target-store /path/to/epoch2-store \
  --archive /path/to/external-volume/epoch2-delta

python kcia.py epoch-delta-verify \
  --ledger /path/to/compact-ledger.sqlite3 --trust /path/to/trust.json \
  --epoch 2 --parent-manifest /path/to/epoch1.fmanifest \
  --parent-store /path/to/epoch1-store \
  --archive /path/to/external-volume/epoch2-delta

python kcia.py epoch-delta-hydrate \
  --ledger /path/to/compact-ledger.sqlite3 --trust /path/to/trust.json \
  --epoch 2 --parent-manifest /path/to/epoch1.fmanifest \
  --parent-store /path/to/epoch1-store \
  --archive /path/to/external-volume/epoch2-delta \
  --output-store /path/to/recovered-shards \
  --output-manifest /path/to/recovered.fmanifest
```

### 安全上の注意と制限

1. **v150.45は過去の認証済みCheckpointのアーカイブ基盤であり、「既存ルームがディスクを使い切る」問題を完全解決する版ではありません。** アーカイブ作成後も元のモデルのShardは残ります。アーカイブを外部ボリュームへ保存することは可能ですが、デフォルトで原本は削除しません。
2. 親EpochのShardがないとXOR差分を復元できません。アーカイブは自立した完全Checkpointではありません。親・子の署名付き認証連鎖と、親Shardへのアクセスが必要です。
3. 稼働中のHead/EVAL/別ピアへ必要なShardまで自動削除する処理はありません。**古い完全Checkpointや署名付きジャーナルを手動削除しないでください**。世代移行と旧ジャーナルGCは従来の独立した認証済み手順を継続します。
4. 真の低容量稼働モード（**完全Shardを書かず、差分Checkpointだけを生成してv2投票し、P2PやEVALが親＋差分から直接読み込む方式**）には、Export・投票・Shard配布・オンデマンド復元・保持参照・GCの整合的な変更がさらに必要です。今回それを実装・有効化したとは主張しません。v150.44の「統合前にモデル全体の空き容量が必要」という制約も引き続き残ります。
5. 署名済み領域の自動削除、ランク変更、アダプター通信プロトコルの変更はありません。

## 検証

- 自己署名した2世代のCompactEpochLedger、完全Manifestを使用し、圧縮・アーカイブ復元後に**全Shard SHA-256とManifestバイトが一致**。認証チェーン・既存アーカイブの上書き防止・親欠損・差分改ざん・シンボリックリンク・読み取り専用Ledger・失敗時Manifest非公開をテスト。
- 既存のEpoch / Shard / Journal GC / ディスク保護系テストも実行（ログに記録）。
- 実際のQwen/MPS、複数Mac間の差分配布、過酷なENOSPCとクラッシュの実機試験は未実施。
