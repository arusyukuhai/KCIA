# KCIA v150.13 — Genesis復帰後の世代同期制御によるワーカー終了を修正

## 観測された現象

MacからColabへowner署名付きGenesisを転送し、ファイルのSHA-256を検証した後、別ジャーナル／新しい暗号IDで再接続できた。
`SIGNED HELLO OK` の後、`patchlib/elasticnet.py:network_receiver_loop` の `read_peer_events` で `PatchError: unsupported elastic control` が発生し、Colab学習ワーカーが EXIT 1 で終了した。

## 根本原因として特定した実装上の欠落

`GenerationWebRTCBridge.tick()` は `generation-compact-have` と
`generation-compact-snapshot-request` を送信する。`GenerationWebRTCBridge.receive()` と
`validate_control()` は両方を正式にサポートしている。一方、v150.12の
`ElasticNode._attach_channel` では、この2種が世代同期専用の
`generation_controls` キューに振り分けられず、通常の `controls` キューへ流入していた。
通常の学習受信ループは該当種別を処理せず、例外がメインの学習ループまで伝播する。

**注意:** 提供されたログは未対応制御の `type` を出力していないため、
実機で受信した種別の最終確認はできていない。上記は現行コードの明確な不整合であり、
発症タイミングとも一致する有力な原因である。

## 修正点

1. `generation-compact-have` および `generation-compact-snapshot-request` を、既存の
   署名検証・モデル世代検証・`validate_control()` を維持したまま専用キューへ転送する。
   別世代の更新や未認証のコントロールは受け入れない。
2. 未知の署名付き制御種別はDataChannel受信コールバックで拒否し、その**ピアの接続のみを閉じる**。
   制御内容や秘密情報を出力せず、最大64文字の種別名を記録して原因分析を可能にした。
   コントロールが通常の学習キューへ流入して全ワーカーを落とす経路を遮断する。
3. 学習ループ内部のフェイルセーフな例外にも種別名を加えた。

## 適用手順

- Mac・Colabともにv150.13へ更新する。VPS上のシグナリングやTURNは更新不要。
- MacのワーカーとColabのワーカーを正常停止してからソースを置換する。
- Colabの作業パスは従来通り `/content/kcia_v1509` のままにして、
  `wan_state/colab_gui` の署名鍵、Genesis受信履歴、journal、checkpointを維持する。
- ノートブックの「学習を開始」セルを再実行する。現在のGenesisを再アップロードする必要はない。
- `SIGNED HELLO OK` 後に接続維持し、`SNAPSHOT TIP` / `SNAPSHOT SOURCE` / `applied` を確認。

**同期完了の判定:** `SIGNED HELLO OK` だけで分散学習成功とはしない。SNAPSHOT導入と
`async_inbound` / `applied` の増加を確認する。異なる認証済みの最新世代が存在する場合は、
世代証明書の検証が別途必要であり、このパッチで自動的に省略されることはない。

## ローカル検証

v150.12では新しい回帰テスト3件すべてが失敗することを確認。
v150.13で3件とも成功し、関連Genesis・WebRTC・世代移行・スナップショットの合計57件に成功。
本リリースはColab実WAN/CUDAでの学習収束を確認したものではない。
