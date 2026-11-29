# KCIA v150.59 — Checkpoint Retention GC（段階的・復元可能・オフライン限定）

## 今回の監査について

既存の読み取り専用監査では、13件の `effective-*.shards.json` のうち最新3件を保持し、古い10件を除外する WHAT-IF で **10,431個、論理9.809 GiB** が新規未参照候補となりました。**この値は実際の安全削除可能量・解放容量ではありません。** 保護対象や外部参照の有無により、より少なくなります。v150.59 はこの候補を、署名済み履歴や認証済みEpochに触れずに、実際のローカルManifest参照グラフに従って隔離するための仕組みです。

## 安全設計

- **オフライン限定**: GUI、EVAL、全トレーナー、外部のShard利用プロセスを停止した後だけ変更できます。Roomの排他ロックと全Peerの基底/認証済みEpochの `.train.lock`、オンラインGC能力ロックも検査します。ただし、協調ロックを使わない外部プロセスまでは自動検知できません。
- **保持ポリシー**: ジャーナルの指定Peerについて、最新 `--keep-latest 3` 個の `effective-*.shards.json` を保持します。ユーザーが明示的にピン留めしたもの、ルーム内JSON制御メタデータから参照されるものも保持します。`room/checkpoints/<peer>/` 配下以外のManifestはすべて参照ルートとして保持します。`checkpoint.fmanifest`、Live Epoch、Fast Resume、認証済み証明書、P2P Snapshot、署名済みジャーナルそのものは**削除・移動しません**。
- **参照追跡**: ルーム全体の `.shards.json` / `.fmanifest` を厳格に解析します。退役するManifest以外から参照されたShardは残します。複数ハードリンクを持つShardも消しません。候補ShardのSHA-256、サイズ、inode、mtimeを検証します。
- **残存チェックポイントの検証**: 隔離の前に保持するGUI CheckpointをすべてSHA-256で検証します。破損・欠損があれば失敗します。これは**ファイルのローカル整合性検証**であって、モデル推論の成功、署名済みEpochの完全復旧、外部に存在するすべての参照の不存在まで保証するものではありません。
- **復元可能な隔離**: 退役Manifestと新規未参照の独占Shardは、同一ボリューム内の `.kcia-retention-quarantine/<peer>/<run_id>/` へ `rename` します。隔離した段階では**物理容量は戻りません**。途中終了した隔離も `--restore` で復元できます。
- **明示的な削除確定**: `--purge` には `--offline-confirmed` と `--backup-verified` が必要です。ユーザーが**独立した外部バックアップを実際に取得し復旧可能と確認した**ことを要求します。KCIAがそのバックアップを自動検証するわけではありません。削除を開始した後は `--restore` できません。削除途中で終了した場合、同じ `--purge` を再実行して残りを処理できます。
- **不完全な隔離は学習を禁止**: 隔離中に学習やオンラインGCを動かさないよう、起動チェックとオンラインGCの拒否処理を追加しました。

**自動削除は、この版では意図的に有効化していません。** 外部EVAL/復旧参照とオフライン署名済みピアの保持要件が完全には特定できない段階で、学習中に古いManifestを自動退役させるのは危険です。まず手動の安全検証で実測し、その後にオンライン対応を検討してください。

## 使用手順

以下の実際のジャーナルパスを設定します。元の `events.sqlite3` が認証済みEpochの切替で退役している場合でも、v150.58と同様に現行の認証済みジャーナルを特定します。

```bash
cd ~/Documents/GitHub/Fedpara
JOURNAL="$HOME/Library/Application Support/KCIA/.kcia-gui/rooms/rKIUmAOQLtTysnTBa-9-louIcctGmPbi/peers/peer-478909845a563d47/events.sqlite3"
python kcia.py checkpoint-retention --journal "$JOURNAL" --keep-latest 3
```

プレビューの `candidate_gib` は**推定値**。隔離前に、Macや外部ストレージに必要なチェックポイント・署名済みDB・関連Epochデータをバックアップしてください。Mac上のKCIA関連の全GUI/Trainer/EVAL/外部Readerを終了した後に実行します。

```bash
python kcia.py checkpoint-retention --journal "$JOURNAL" \
  --keep-latest 3 --min-age-hours 1 --quarantine --offline-confirmed
```

出力された **本当の** `run_id` （例: `gc-<24桁の16進数>`）を控えます。隔離時点ではまだデータは元に戻せるため、**ここで一度復元手順を確認**することを強く勧めます。

```bash
# 隔離を取り消す（削除確定前なら安全に元の位置へ戻せる）
python kcia.py checkpoint-retention --journal "$JOURNAL" \
  --restore "$RUN_ID" --offline-confirmed
```

独立バックアップが実在し、復元可能であると確認できた場合に限り、**もう一度新しく隔離**して、その新しい `RUN_ID` で削除確定します。

```bash
python kcia.py checkpoint-retention --journal "$JOURNAL" \
  --purge "$RUN_ID" --offline-confirmed --backup-verified
```

`--purge` は復元不能な実削除です。ディスク容量はAPFS cloneやTime Machineローカルスナップショットの影響を受けます。実際に増えた空き容量は `df -h` や `disk-report` で確認してください。

### 特別なCheckpointを保護する

ルーム直下に `.kcia-retention-pins.json` を用意できます。例:

```json
{"version": 1, "keep": ["peer-478909845a563d47/effective-20261123T102716942413Z-24be40f8.shards.json"]}
```

ピン対象Manifestが実在しなければGCは失敗します。手動保存・共有中・EVALで再利用予定のCheckpointは必ずピン留めしてください。

## 検証境界

自動テストは小規模な合成Manifest/Shardで実行します。**今回のMacにある実際の9.809 GiBを操作してはいません**。Mac/APFS上での実機削除・復元、Mac+Colab二機連続学習・最新3件からのモデル完全復元は未検証です。まず読み取り専用プレビューを確認してください。機密情報を含む署名済みDBやモデル本体はこのパッチのためにチャットへアップロードする必要はありません。
