# KCIA v150.54 — Epoch Carry の誤ったイベント容量判定を修正

## 2026-11-24の添付ログから分かったこと

- 実行中の最終確認区間（11/24 19:11〜19:15）は、学習ステップが20まで増えたが署名済みイベントは `emitted=12` のまま。その後 `DISK PRESSURE HOLD: free=337 MiB, required=512 MiB` によりローカル更新が停止した。
- 同じログには以前から `certified epoch prewarm deferred: carry event exceeds configured byte cap` があり、Epoch引き継ぎも停止していた。約94,664,677バイト（約90.3 MiB）の署名済み更新が存在し、従来のCarry上限64 MiBには収まらない。
- `signal.kcia.tech` のWSS `1011 keepalive ping timeout` も繰り返しているが、ディスク停止・Carry拒否とは異なる問題。実際の接続者は `online=1`, `channels=0`。
- 新実装の `gui-shard-gc` 実行記録は貼り付けログでは確認できない。v150.53はオフラインの明示的なGCであり、新ZIPのインストールだけでは空き容量は増えない。

## 修正した内容

1. `patchlib/epoch_live_rebase_v52.py`：検証済みのCertified Cutに**すでに含まれるイベントは転送・読み込み不要**なのに、旧実装はすべての行に `wire_len <= max_batch_bytes` を要求していた。この誤判定を解消し、Certified Cutに含まれるイベントはメタデータだけ走査し、Carryのバイト予算には数えない。
2. 未反映のイベントに対する **128 MiBの既定のCarry単一バッチ上限**を設定。約90.3 MiBの署名済みイベントが処理できる範囲に変更。既存の最大設定256 MiBは維持し、上限を超える未反映イベントはfail-closedで拒否する。
3. 既存の署名・Cutダイジェスト・前世代ハンドオフ・キャリーアーカイブ・optimizer形式は一切変更しない。未反映イベントの署名は引き続き個別に検証される。
4. 修正に伴う新規回帰テスト3件（大きな認証済みプレフィックスのスキップ、未反映の上限超過拒否、現実の更新サイズの受理予算）を追加。旧版のCarry上限テストは新しい既定値に更新。

**これは実際のCarryストリーミングを実装したわけではありません。** 未反映イベントの処理時には1イベント全体をメモリへ読み込みます。通信断再開や大きなLoHA更新の完全なチャンク処理は別の実装課題です。

## ディスク容量を回復させるための別途必要な操作

現在のログでは物理空きが512 MiB以下であり、**v150.54だけで学習は再開しません**。v150.53のGCはオフライン専用で、実行・削除確定するまでは物理空き容量が戻りません。

KCIAのGUI、学習、EVAL、全ピアプロセスを完全終了してから：

```bash
cd ~/Documents/GitHub/Fedpara
JOURNAL="$HOME/Library/Application Support/KCIA/.kcia-gui/rooms/rKIUmAOQLtTysnTBa-9-louIcctGmPbi/peers/peer-478909845a563d47/events.sqlite3"

# 1. 参照を読み取り専用で再監査
python kcia.py gui-shard-gc --journal "$JOURNAL"

# 2. 適用・隔離（実際の容量はまだ戻らない）
python kcia.py gui-shard-gc --journal "$JOURNAL" --quarantine --offline-confirmed

# 3. 出力された正確な run_id をコピー。確認後、再検証・最終削除
python kcia.py gui-shard-gc --journal "$JOURNAL" --purge 'gc-ここに実際のRUN_ID' --offline-confirmed

# 4. 物理ディスク空き容量を再確認
python kcia.py disk-report --journal "$JOURNAL"
```

ステップ3の `gc-ここに実際のRUN_ID` は**実際の値に置換**。不明なら実行せず、隔離後は `--restore RUN_ID --offline-confirmed` で元に戻せる。**削除確定後は戻せない。**

**注意:** GCの独立参照監査はMacのAPFS Cloneによる物理割り当てを正確に把握できない。監査で約1.367 GiBの未参照候補があっても、必ずその分だけ空くとは限らない。GUI Storeのフォルダを丸ごと消してはいけない。

実機のMac、MPS連続学習、WebRTC/WAN通信のエンドツーエンド試験は未実施。今回の修正による学習再開は保証しない。現時点での成功条件は、`disk-report`で512 MiBを十分に超える空きが確認でき、`elastic local event=13`以降の署名済み更新が実際に増加すること。
