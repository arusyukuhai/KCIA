# KCIA v150.28 — スナップショット転送中も学習継続を既定に

## 変更

- 新しいGUI／新しいルームの `snapshot_priority` 既定を **`training`** に変更。
- GUI HTMLの初期選択も **「学習を継続（推奨）」** とし、設定APIのロード前でも同じ状態を表示。
- 以前の `snapshot`（新規Optimizerステップを一時停止）も **手動で選択可能**。
- ワーカー起動時に `--snapshot-priority training` が渡されるので、スナップショットシャード送信中でもローカル学習を継続。署名付きのスナップショット境界・シャード検証・履歴同期は変更なし。

## 既存の保存済み設定に注意

以前のGUIで `snapshot` が `training-preferences.json` に保存されている場合、**明示的なユーザー設定を保護するため自動では上書きしません**。既存の設定で学習継続へ切り替えたい場合は、`TRAINING → スナップショット同期中 → 学習を継続（推奨）` を選択してください。GUIの設定保存操作で次回起動にも反映されます。

CLI `--snapshot-priority` の省略時、既存の学習側コードは `KCIA_SNAPSHOT_PRIORITY` 環境変数が未設定なら学習を継続します。`--snapshot-priority snapshot` または `KCIA_SNAPSHOT_PRIORITY=1` を明示した場合だけ一時停止が有効です。

## 動作上の注意

転送中もOptimizerが動くため、CPU/GPUや回線の競合によりスナップショット転送速度が下がることがあります。更新中のモデルをそのまま受信側に見せるのではなく、従来どおりスナップショット境界で確定した重みを送ります。RSSやGPUメモリの制限は残ります。

## 確認

```bash
PYTHONPATH=. pytest -q tests/test_v15028_snapshot_training_default.py tests/test_v135_gui_wan_defaults.py tests/test_v134_training_first.py
```

Mac実機・ColabのWAN接続での継続性はこのローカル変更だけでは検証できません。
