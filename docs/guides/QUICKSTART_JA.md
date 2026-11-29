# KCIA クイックスタート（v145）

## GUIで公開WANルームを利用する

```
python -m pip install -r requirements-patches.txt -r requirements-gui.txt
python -m patchlib.cli gui
```

`MODELS` で WAN の公開ルームを確認し、参加したいモデルを選択します。初期設定は `wss://signal.kcia.tech/ws` です。`LOCAL` は手動で選ぶ開発・デバッグ用途です。

`TRAINING` の送信間隔は大きいモデルほど長くするWAN自動調整を推奨します。PT/SFT/PPO/選好学習のON/OFFはルーム作成時に定めるルーム定義と矛盾しないように設定してください。

## 保護機構と停止

[参加者保護仕様](PARTICIPANT_SAFETY_JA.md)のRAM・GPU・CPU・学習時間制限を確認します。資源監視の依存 `psutil` が利用できない場合、v145は安全側に学習の起動を拒否します。

学習・GUIを完全に止めてから更新してください。`.kcia-gui/`・`wan_state/`・署名鍵・ジャーナル・チェックポイントは削除しません。v144以前と混在運用する場合、署名付き更新の検証閾値差に注意してください。

## 実機Mac ↔ ColabのWAN試験

[WANの手順](../../README_WAN_PILOT_JA.md)を参照します。v130の古い実験手順は[過去版の記録](../releases/QUICKSTART_WAN_V130_JA.md)に保存しています。既存のルームIDとRevisionを再利用する場合、CLIとGUIの署名鍵・ジャーナル保存先が異なる点に注意してください。
