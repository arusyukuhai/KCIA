# KCIA v150.11 — Genesis自動同期中の制御送信競合を修正

## 実機の症状

MacとColabはTURN/DTLS/DataChannelおよび署名付きHELLOの認証を通過する。しかしその直後に
`cross-genesis training control forbidden during bootstrap` が出て切断。

## 原因

自分のHELLOを送った後、相手のHELLOをまだ検証していない段階で通常の制御を送信可能だった。
この間に送った世代更新・スナップショット・inventory等が相手のHELLOの後に到着すると、
相手は正常なbootstrap-only転送と判定したにもかかわらず、違うGenesisの制御が来たとして接続を切断する。

## 修正

- 双方のHELLO照合完了まで、通常制御の送信を延期する（`control()` の境界でガード）。
- HELLOとheartbeatは送信可能。後者はbootstrap-onlyセッションで許可される安全な制御。
- 相手のHELLOを検証してbootstrap-onlyと判明したら、Genesisリクエスト以外の通常制御は従来通り拒否。
- 不正なcross-genesisフレームの受信拒否と、所有者署名・SHA・ジャーナル安全性は維持。
- 拒否理由に制御メッセージ種別（最大64文字）を記録して将来の切り分けを容易にした。

MacとColabの両方を同じv150.11へ更新し、ワーカーを安全に停止してから同じルームで再起動する。
既存のモデル、署名鍵、ジャーナル、学習済み重みは削除しない。

## 限界

今回の修正は署名付きHELLO前後の送信競合に対処するもの。自動Genesis転送後の世代同期・フルモデル
スナップショット転送、WAN長時間試験はMac/Colab実機で引き続き確認が必要。
