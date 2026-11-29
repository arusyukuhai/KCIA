# KCIA v150.17 — Certified Cold-Join 再起動時の自動委員会引数修正

## 実機症状
Colabで `SNAPSHOT DOWNLOADED` → `CERTIFIED COLD-JOIN: epoch=15 ... verified` → `CERTIFIED COLD-JOIN: restarting epoch=15` までは成功。その直後、`PatchError: automatic committee requires a signed room and no manual committee override` で終了した。

## 原因
`train_elastic` が、所有者署名済みの自動委員会を読み込むと `args.generation_v1_committee` に自動生成したファイルパスを格納する。同一Pythonプロセスで認証済み世代への再起動を繰り返す際、同じ `args` を再利用するため、次の起動時に自動生成パスが手動 `--generation-v1-committee` 指定として誤判定される。

## 修正
- `CertifiedColdJoinReady` / `AutoGenesisReceived` を受けた再起動時に、自動モードの **当該ジャーナルに対応する自動生成委員会パスだけ** をメモリの引数から解除する。
- 手動指定の委員会パスや不一致なパスは許容しない。最初の起動時に手動指定があれば従来通り拒否する。
- 保存済みの所有者署名付き名簿とメンバー公開鍵は次の起動で再読み込み・検証する。署名チェック、証明書・SHA-256検証、既存ジャーナルや秘密鍵の破壊的操作なし。
- v150.16のTurbo Snapshotをそのまま維持。転送速度を保証するものではない。

## 適用
Colab側v150.16で実際に発生した同一プロセス再起動のバグなので、**Colabだけv150.17へ更新して再試験可能**。Mac側も両端バージョン統一のため後からv150.17へ更新してよいが、今回の再起動バグはワーカー側の内部引数だけでありワイヤ形式は変更しない。

作業ディレクトリ `/content/kcia_v1509` に保存された受信済みGenesis・署名済み委員会・認証済みスナップショット・ジャーナル・active-epoch.jsonを消さないこと。v150.16のままでも、新しいPythonプロセスから学習開始セルを再実行することで既存の証明済みepoch=15を復帰できる可能性がある。

## 検証範囲
同一プロセス中のCertified Cold-Join再起動に対する旧版で失敗・新版で成功の回帰テスト、自動Genesis再起動、手動指定の不許可、クォーラム証明の検証経路などをローカル確認。Mac↔Colabでの実機継続学習は未検証。
