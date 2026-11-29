# KCIA v150.57 — Online Reference-Aware Storage GC / Budget Manager

## 目的

v150.53の停止中限定GUI-Shard GCを補完し、**v150.57同士の協調プロセスで稼働するルーム**に限って、学習中の空き容量が危険域に近づいた際に不要なGUIモデルストアのShardを少量ずつ回収する。署名済みジャーナル、Fast Resume、Live Epoch、認証済み証明書、P2P Snapshotを無条件削除しない。

重要: **この版のGCは万能なオンライン削除ではない。** すべてのPythonプログラム・旧版のEVAL・外部ストア利用者を追跡できるわけではない。未対応のアクティブトレーナーがいれば削除を拒否する。全KCIAプロセスをv150.57へ更新したうえで使用すること。外部ツールがShardを独自に参照する場合はオンラインGCを使わず、必要なら読み取り専用プレビューまたは従来のオフラインGCを使うこと。

## 主な変更

- `patchlib/online_storage_gc_v15057.py`: GUIルーム単位のPOSIX flockによる共有/排他バリア。完全なCheckpoint書き込みと読み出しを共有ロック、GCを排他ロックで保護。v150.57トレーナーはrootジャーナルのロックとheartbeatを維持。旧版など協調不能なトレーナーがいるとGCはfail-closed。
- 全ルームの `.shards.json` と `.fmanifest` を参照ルートにし、ハードリンク、怪しいファイル、シンボリックリンク、不正なManifestを対象外またはエラーとする。削除前にSHA-256、inode、サイズ、mtimeを照合する。**最短作成後1時間、既定24時間経過した未参照オブジェクトのみ**。１回のGCで最大128ファイル/128MiB（CLI手動なら最大512MiB）。書き込み中にGCロックが取れなければスキップ。
- `patchlib/storage_budget_v15057.py`: 署名済みイベントの実測サイズを追跡し、空き容量と512MiBなど設定済みreserveに加え、次の署名イベント＋SQLite headroomを見込んで不足を予測。低容量時はバックグラウンドスレッドでGCを試行。失敗・対象なしなら**従来の安全保留**へ移行。`seal_if_needed()`のイベント保存待ちでもGCを再試行。通常学習ループでの試行間隔は90秒以上。
- `patchlib/shards.py`: GUI Checkpoint書き出し、インポート、検証を協調バリアで囲む。Fast ResumeがGUIモデルストアの**全く同じSHA-256 Shard**を持つ場合のみ、内容確認後にハードリンクを作り二重保存を回避。Tensorのシャード境界が異なる場合やボリュームが異なる場合は従来通り保存する。
- `patchlib/snapshot_safetensors.py`: EVALの長時間safetensors変換処理でも、Shardを読む間ずっと共有バリアを保持。

## 使用方法

GC予定の**読み取り専用プレビュー**（ルームの全Manifestを検査）:

```bash
cd ~/Documents/GitHub/Fedpara
JOURNAL="$HOME/Library/Application Support/KCIA/.kcia-gui/rooms/<room_id>/peers/<peer-profile>/events.sqlite3"
python kcia.py online-storage-gc --journal "$JOURNAL"
```

手動実行（ルームの全トレーナーがv150.57で協調し、外部の未対応Shard利用者がいないことを確認）:

```bash
python kcia.py online-storage-gc --journal "$JOURNAL" --sweep
```

既定の保護期間は24時間。少なくとも1時間経過したオブジェクトのみを対象とするオプション:

```bash
python kcia.py online-storage-gc --journal "$JOURNAL" --sweep --min-age-hours 1 --max-mib 128
```

これは**破壊的削除**。従来の `gui-shard-gc --quarantine` → `--purge` と異なり、隔離・復元期間を設けない。事前にバックアップを取ること。CLIの `--sweep` を省略すればファイルは変更しないが、共有ロックファイル等の制御用ファイルが作成されることはある。

従来の完全オフラインの隔離/復元可能なGCは引き続き利用できる。手動実行で対象ファイルがどうしても新しい場合や旧KCIAを併用する場合は、まずすべて停止して従来方式を使うこと。

## 検証

`tests/test_v15057_online_storage_gc.py`: 参照保持、他プロフィール参照、旧プロセス拒否、協調Trainer、ロック競合、実際のPyTorch Export、ハードリンク、破損Manifest拒否、予測・スロットリング、署名済みappend待ちの再試行など。

**MacのAPFS、MPS、実際のColabとの2機連続学習、実運用負荷でのGC試験は未実施。** 物理空き容量はAPFS clone/スナップショットの影響を受ける。`freed_estimate` は推定値であり、実際に解放された物理容量の保証ではない。

## 次の段階

1. 現場の`disk-report`で重複・未参照候補の推移を計測。
2. Mac単機で複数回の署名イベント・Checkpoint・Epoch切替の後、GC中もEVALが正常に動くか検証。
3. ColabとMacの2機試験を再開し、GCが妨げないこと、署名済みイベントが増えること、Epochが安全に切替わることを確認。
4. Live Epoch/署名済みJournalの追加GCは、認証済みCut・途中参加の復元要件を証明する別の設計が必要。
