# KCIA v150.12 — 自動Genesis受信後のピアID引き継ぎによる停止を修正

## 実機で確認された症状

Colab v150.11が正規のGenesisをMacから受信し、所有者署名と重みハッシュを検証。
`GENESIS AUTO-SYNC: owner-attested state pinned locally` の直後に
`ValueError: room mode uses a generated cryptographic peer ID; omit --peer-id` で終了。

## 原因と対応

`patchlib.cli` が同一プロセス内で学習ワーカーを再起動する際、新しいGenesis用に別ジャーナルへ切り替えたが、
最初の `train_elastic()` で自動生成された旧ジャーナルのピアIDを `args.peer_id` に残していた。
新ジャーナル用の `auto_identity()` が別IDを生成するため、整合性検査が正しく異常停止していた。

修正では、**owner署名検証済みGenesisを新ジャーナルへ切り替える際だけ**、`args.peer_id=None` に戻す。
次の `train_elastic()` が新ジャーナルの秘密鍵に対応するIDを再生成する。
既存ジャーナル、秘密鍵、Genesisアーカイブ、署名検証ロジックは一切削除・上書きしない。

## 既存のColabセッションをそのまま復旧する方法

v150.11の `EXIT 1` 発生後であれば、検証済みのowner Genesisと復帰receiptは既に保存されている。
**Colabランタイムをリセットせず**、同じノートブックの「Colabで学習を開始」セルをもう一度実行するだけでも
`restore_receipt()` が元の起動引数に復帰情報を適用し、古いピアIDが残らない新プロセスで再開できる。
学習データの消去・ハッシュ入力・Mac側の更新は不要。

恒久修正では、v150.12に両端を揃えることを推奨。

## 検証

実際のCLIメインループを、Genesis受信を模したワーカーと別ジャーナルにより2回起動し、
2回目の起動時に旧ピアIDが残らず、新しい鍵によるIDが生成されることを検査。
Mac/Colabでの実ネットワーク学習継続・重み適用は引き続き未検証。
