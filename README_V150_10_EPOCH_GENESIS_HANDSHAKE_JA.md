# KCIA v150.10 — 世代更新後の所有者Genesis自動同期と署名付きHELLO修正

## 症状（2026-11-21 Mac × Colab ログ）

TURN allocation / ICE completed / DTLS connected / DataChannel open は成功する一方、

`GENESIS MISMATCH: owner signature does not match the signed peer HELLO root`

で接続が切れ、Colab が初期重みを受信できない。

## 原因

v150.9の所有者署名は、部屋に固定された**初代Genesisのハッシュ**に結び付いている。一方、認証済みの学習世代が進んだピアが `HELLO.genesis` に掲載するのは**現在の世代**のハッシュ。v150.9は常に2つが一致することを要求していたため、正常な所有者側ピアを拒否した。

さらに、Genesis同期後に初代Genesisへ揃った新規ピアが上位世代の所有者と再接続しても、v150.9は世代間ブリッジよりGenesis再インポートを優先してしまい、再度原本をダウンロードしようとしていた。

## 修正

- 所有者のEd25519署名が真正であり、元のモデル定義とルームmanifestが一致し、**署名付きHELLOの `generation_v1=true` かつ `generation_root` が所有者署名のGenesisに完全一致する**場合にのみ、現在のHELLO世代と原本Genesisが異なることを認めて読み取り専用の転送を実施する。
- Genesisをインポートして元のrootを共有した後のピア接続では、`generation_root` 一致に基づく**世代差分のブリッジ処理を先に選ぶ**。原本Genesisの繰り返し再ダウンロードを避ける。
- コントロールフレーム・学習イベント・スナップショットの交差世代受理は禁止したまま。世代イベントの認証と証明書検証は既存処理を維持する。
- ハッシュの手入力、所有者の秘密鍵の転送、学習済みジャーナルの初期化は不要。

## 更新

Macをv150.10へアップデートし、GUIを再起動して既存ルームを再開。Colabのv150.9ワーカーは正常停止してから、v150.10完全版または差分を適用。再実行時は元の `wan_state` / 署名鍵 / ジャーナルを残す。

この修正は**学習世代が異なる状態での初代Genesis自動同期と制御プレーンの認証問題**に対処する。初代Genesis同期後に世代の証明書・重みを受け取れるかは、既存のepoch移行とスナップショット実装および実際のWAN接続に依存する。Mac・Colab実機での最終成功は未確認。

## ローカル検証

- `tests/test_v1509_owner_genesis_autosync.py` に署名付きHELLOでのepoch/bootstrap/bridge移行を追加。
- 所有者署名改竄、generation_root偽装、generation_v1の欠落を拒否。
- 既存のepoch/生成世代/JoinGuard/Eval関連回帰テストも実行。
