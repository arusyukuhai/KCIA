# KCIA v150.53 — GUIモデルストア参照追跡型GC

## 今回の根拠

理事様が実機で取得したストレージ監査では、GUIモデルストアは6.972 GiB（7,425ファイル）、うち **GUI Manifest 6件から参照されていない候補が1,439個・論理1.367 GiB**でした。ハードリンク重複はGUIストア側で0件です。署名済みイベント12件は1.058 GiBで、容量の大半を占めていません。

**重要:** 1.367 GiBは現時点での「潜在的な未参照候補」であり、必ず解放できると保証した値ではありません。新GCは6件のGUI Manifestだけでなく、**同じルーム内の全`.shards.json`および`.fmanifest`**からハッシュ参照を集めます。その結果、実際の対象件数が減ることがあります。APFSクローンによる共有ブロックについてはinode・ハードリンク数だけでは正確に計算できません。

## 実装と安全性

`patchlib/gui_shard_gc_v15053.py` を新規追加し、次の4操作を `python kcia.py gui-shard-gc` で提供します。

- 引数なし（`--journal`以外）は**読み取り専用のpreview**。参照されたSHA-256、Manifest件数、未参照候補の個数・論理サイズ・st_blocks割当サイズ、ハードリンク除外数を表示。ファイルを消さない。
- `--quarantine --offline-confirmed`は、**すべてのルーム内peerの `events.sqlite3.train.lock`**を非ブロッキング排他ロックし、動作中のトレーナーがあれば拒否します。全Manifestを再検査し、単独所有(`st_nlink=1`)・正規ハッシュ名・サイズ・inode・SHA-256が一致する未参照Shardだけを、同じボリュームの隔離ディレクトリへ**atomic rename**します。移動前に復元可能なplanをfsyncしておき、処理中の異常終了後も `--restore` できます。**隔離だけではディスク空き容量は増えません。**
- `--restore RUN_ID --offline-confirmed`は、隔離したオブジェクトを元の内容アドレスへ戻します。新しく現れたオブジェクトへは上書きしません。削除確定後の復元は不可能です。
- `--purge RUN_ID --offline-confirmed`は、全peerの排他ロックを取り直し、全ManifestとShardのSHA-256を再検証します。**隔離中に新たに参照されたShardは元のストアへ復元**し、依然として未参照のものだけを削除します。ここで初めて実ディスク空き容量の回復が見込めます。

対象は `rooms/<room>/models/<profile>/objects/xx/<SHA256>.shard` のみです。**署名済みジャーナル・Epoch証明書・Live Epoch・Fast Resume・P2P Snapshots・Manifest・Optimizer・HF Cacheは絶対に削除対象にしません。** 参照の読み取りに失敗したManifest、symlink、想定外のディレクトリ、プロセスが保有するtrain.lockなどがあれば削除は**fail-closed**で停止します。

**安全なオフライン操作として実装しています。** 同時に動作するGUI上のEVALワーカーはトレーナーのtrain.lockを取得しない場合があるため、**KCIA GUIそのもの、学習プロセス、EVALワーカーをすべて終了した後**にしか `--quarantine` / `--restore` / `--purge` を実行しないでください。`--offline-confirmed`はこのユーザー操作を明示するものです。外部アプリがモデルストアを直接参照している可能性まで自動で証明することはできません。

## 今回のルームでの使い方

まずKCIA GUIと全ワーカーを完全に終了し、TerminalでKCIAを展開したディレクトリに移動します。

```bash
cd ~/Documents/GitHub/Fedpara
JOURNAL="$HOME/Library/Application Support/KCIA/.kcia-gui/rooms/rKIUmAOQLtTysnTBa-9-louIcctGmPbi/peers/peer-478909845a563d47/events.sqlite3"

# 1. 対象を確認（読み取り専用）
python kcia.py gui-shard-gc --journal "$JOURNAL"

# 2. 回収候補を元に戻せる隔離領域へ移動。RUN_IDを控える
python kcia.py gui-shard-gc --journal "$JOURNAL" --quarantine --offline-confirmed

# ステップ2の出力に表示されたrun_idをこの変数へ貼り付ける
RUN_ID="gc-実際に表示された24桁のIDへ置き換える"

# 3a. 不安があれば戻す（この段階では容量はまだ解放されていない）
python kcia.py gui-shard-gc --journal "$JOURNAL" --restore "$RUN_ID" --offline-confirmed

# 3b. 正しく隔離できたと判断したら、再監査後に完全削除
python kcia.py gui-shard-gc --journal "$JOURNAL" --purge "$RUN_ID" --offline-confirmed

# 4. 実際の空き容量を確認
python kcia.py disk-report --journal "$JOURNAL"
```

`RUN_ID` の値は説明用プレースホルダです。ステップ2の出力にある、`gc-` から始まる実際の `run_id` で置き換えてください。**3aと3bはどちらか一方**を選んでください。隔離中にGUIを再起動しないでください。

もし作業中に電源が落ちた場合、もう一度GUIを完全終了し、同じ `run_id` に対して `--restore` を実行してください。準備完了前の隔離データも安全に戻せるよう、移動開始前にplanを書き出しています。`--purge` の実行中に停止した場合、すでに削除されたファイルは復元できませんが、**残存ファイルについては** `--restore` が可能です。

## まだ残る設計上の課題

- **実行中の自動GCは有効化していません。** トレーナー、EVAL、バックグラウンドCheckpointや他のGUIプロファイルのライフタイム参照を跨ぐ完全なリースがまだありません。今回、実行中に無条件で消すことはしません。
- 今回のルームのディスク空きは監査時0.19 GiBでした。約1.367 GiBがすべて回収できてもまだ余裕は少なく、約95 MB/イベントのログと約2 GiBのフルCheckpointを継続保存するには足りません。追加ストレージやCheckpointのストリーミング化・旧EpochとFast Resumeの整理が別途必要です。
- 同じルーム外から特定プロフィールの内部Shardパスを直接指定する外部プロセスは自動認識できません。GUI/EVALを停止し、必要なカスタム参照がないことを確認してから削除確定してください。

## 検証

新規14件を含むPython関連回帰 **172件成功**。読み取り専用監査、全プロフィールのtrain.lock、他プロフィールからの参照、ハードリンク、破損Manifest、symlink、途中クラッシュ、復元、認証済みShardのSHA-256保全、隔離後に新しく参照されたShardの復元、disk-reportの隔離表示を検証。署名済みジャーナルの内容が変わらないことも確認しています。

**実Mac/APFS上で1439個・1.367 GiBを回収する試験は未実施です。** したがって空き容量の実測値ではなく、事前監査から得た候補量です。
