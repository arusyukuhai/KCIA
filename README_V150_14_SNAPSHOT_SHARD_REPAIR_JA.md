# KCIA v150.14 — スナップショット送信元のシャード整合性修復

## 実機で確認された障害

2026-11-21 の Mac ↔ Colab WAN 接続では、`SIGNED HELLO OK`、ICE/DTLS接続、スナップショットのmanifest受信は成功しているが、Macの `patchlib/shardp2p.py:send_shard()` にて `PatchError: requested local shard absent/corrupted` が発生している。Macはこのエラーで送信チャネルを閉じ、Colabはシャード未受信のまま再接続する。原データが削除された理由まではログのみで確定できない。

## 原因となり得る実装不備と修正

1. 同じイベント境界のエクスポート済みmanifestが残っている場合、v150.13はmanifestファイルの存在だけで再利用し、内容参照する実シャードのSHA-256を確認していなかった。GC後に欠損した場合やディスク破損時に、相手がシャード要求を出して初めて落ちる。v150.14は `patchlib.snapshot_offer_repair_v15014.offer_is_complete()` で **manifestと全オブジェクトの長さ・SHA-256を再検証**し、不足なら既存学習状態から、署名済みジャーナル境界の下で再エクスポートする。壊れたファイルやmanifestを信頼して再送しない。正しく書けたことを再検証してから署名付きmanifestを送る。
2. 認証済みの別ピアから受信した世代証明書付きスナップショットのシャードは `snapshot_store` に保存されるが、`LiveSnapshotLink._sender` は別の `outgoing_store` だけを見る設計だった。v150.14は `LiveSnapshotLink.offer(..., store=...)` で **manifestの実際のストア**を明示し、認証済み再配布の二経路では `snapshot_store` を指定する。通常のローカル生成エクスポートは従来の隔離された `outgoing_store` を使う。
3. 転送未完了のmanifestを同じDataChannelで上書きする要求は拒否し、転送途中の参照先入れ替わりを防ぐ。

署名・SHA-256・世代証明書の検証は緩和しない。学習ジャーナル・Genesis・暗号鍵・ダウンロード済みシャードは消去しない。通信のワイヤ形式は変更しない。

## Mac側での導入

Macの学習ワーカーをGUIで正常停止し、まず既存コードをバックアップする。v150.13に対し `patch --dry-run -p1 < ~/Downloads/KCIA_v150_14_from_v150_13.patch` が成功した場合にだけ本適用する。

```bash
cd ~/Documents/GitHub/Fedpara
patch --dry-run -p1 < ~/Downloads/KCIA_v150_14_from_v150_13.patch
patch -p1 < ~/Downloads/KCIA_v150_14_from_v150_13.patch
python kcia.py --gui-safe
```

Colab側がv150.13なら今回の修正とワイヤ互換であり、Mac側のみ更新して再接続してもよい。両端同じ版へ揃えるのが望ましい。VPSは変更不要。

## 読み取り専用診断

ソースのあるディレクトリから `python scripts/check_snapshot_offer_integrity.py --room 9Ek519bAwBPxLfqEdQlbAkzU_lb1NxM5` を実行すると、既存offerごとのシャード欠損・破損件数、および受信ストアに同じハッシュが存在するかを表示する。読み取り専用であり、学習状態・ディスク上のファイルは変更しない。

## テスト

意図的にシャードを削除・改ざんしたキャッシュの再利用拒否、モデルからの再エクスポート復元、受信ストアの再配布を検証。実際のWANでの完走は未確認。同期成功は `SNAPSHOT TX` / `SNAPSHOT RX` / `verified_shards` / `applied` で判定する。
