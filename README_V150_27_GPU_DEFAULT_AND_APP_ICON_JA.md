# KCIA v150.27 — GPU-first AUTO / symbol-only app icon

v150.26からの差分です。学習履歴、署名、Genesis、P2Pワイヤ形式、チェックポイント構造には変更を加えません。

## 変更点

- GUI の `Compute device` は従来どおり `AUTO` が初期選択ですが、`AUTO` の解決先を **CUDA → Apple MPS → CPU** に変更しました。CLI `--device` の既定も `auto` に変更。利用不能なGPUを選択せずCPUへフォールバックします。
- `EVAL` の推論デバイスとAUTO精度も同じMPS方針に従います。PPO reward model・別HF Criticはメモリ急増を避けるためCPUの既定を維持します（個別設定可）。
- 以前の `KCIA_EXPERIMENTAL_MPS=1` 必須ガードを解除。MPSが不安定な場合はGUIの `CPU` 選択、`--device cpu`、もしくは `KCIA_DISABLE_MPS=1` でGPUを無効化できます。以前から明示設定した `KCIA_EXPERIMENTAL_MPS=0` も無効化として尊重します。
- macOSでは未対応MPS演算のCPUフォールバックをPyTorch import前に設定します。既に環境変数 `PYTORCH_ENABLE_MPS_FALLBACK` を指定している場合は上書きしません。
- `web/assets/kcia.svg` のシンボル3パスだけを切り出した `web/assets/kcia-icon.svg` を追加。文字「KCIA」のパスは含みません。1024px透過PNG・16〜1024pxのICNSも同梱します。
- macOS pywebviewの画面ロード後に AppKit の `NSApplication.setApplicationIconImage_()` をメインスレッドへ予約してDockアイコンを変更します。PyObjCがない環境ではGUIの起動自体を妨げません。HTMLのfaviconも新しいマークにしました。

## 更新

学習ワーカーを正常停止させ、ソースをバックアップした上で、v150.26へパッチを適用してください。**ICNS/PNGのバイナリ追加を含むため `patch` ではなく `git apply` を使います。**

```bash
cd ~/Documents/GitHub/Fedpara
git apply --check ~/Downloads/KCIA_v150_27_from_v150_26.patch
git apply ~/Downloads/KCIA_v150_27_from_v150_26.patch
python kcia.py --gui-safe
```

MacでGPUのドライバ／Metal例外が発生する場合は安全なCPUへ戻せます。

```bash
KCIA_DISABLE_MPS=1 python kcia.py --gui-safe
```

CLIでの明示指定も引き続き可能です（`--device cpu` / `--device mps` / `--device cuda`）。

## 注意

- macOSのMPSにはPyTorch/Metalのネイティブクラッシュという既知の危険があります。ネイティブクラッシュはPython例外として捕捉できません。**重要な学習ジャーナルとチェックポイントをバックアップ**してください。GPU統合メモリはRSSと共有されるため、メモリ圧迫・OOMに注意してください。
- `.app` を別途パッケージ化する場合、`web/assets/kcia-icon.icns` をその`.app`の `Contents/Resources` へ組み込み、ビルド設定の`CFBundleIconFile`に指定してください。既にコード署名された`.app`を手動改変すると署名が無効になるため、パッケージング時に行ってください。
- Linux/WindowsのDock/タスクバーへのネイティブ反映はこの版では対象外です。MacのDockアイコンも実機未検証のため、環境によってはPyObjCのセットアップが必要です。SVG/PNG/ICNSは独立して使用可能です。
- 既にGUIから明示的にCPUを選択したジョブはその選択を優先します。既に起動中の学習ワーカーは再起動するまでデバイスが変わりません。

## テスト

- GPU選択順・MPSオプトアウト・GUI表示・EVAL GPU選択・ロゴSVGパス一致・PNG/ICNS・Macアイコン設定のモック検証。
- GUI・MPS worker・EVAL・モデル切替・RSS関連を含む**89 pass / 3 skip**。
- 広域テストで見つかった2件の失敗は、元のv150.26でも同じ失敗を再現しており、本変更には無関係（`test_v110_modular_refactor`の戻り値比較と `test_v135_gui_wan_defaults`のsnapshot_priority期待値）。
- Mac実機のDock表示やMPS長時間連続学習は未検証です。
