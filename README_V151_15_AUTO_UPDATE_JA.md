# KCIA v151.15 — 署名付き自動アップデート

## 利用者

配信元を設定済みの配布版では、GUI起動時と6時間ごとに更新を自動確認し、署名・サイズ・SHA-256を検証した新版の完全版ZIPをバックグラウンドで取得します。サイドバー最下部のバージョン表示から手動確認できます。`UPDATE READY` は通常の次回起動で適用されます。強制停止・強制再起動は行いません。

新版はデータルートの `.kcia-updates/release-<version>-<sha256>/app` に別置きします。元のGitツリーや学習データ、Python環境は上書きしません。起動時に署名とソースの整合性を再検証し、不正な候補は起動しません。元の `python kcia.py` から起動し続けてください。既存のデータルートは子プロセスに引き継ぎます。更新失敗時は元のアプリから起動できます。新版起動後の動作不良に対する自動ロールバックは行いません（新形式の学習データを旧版で読み込む危険を回避するため）。手動で元の版を起動する場合は互換性を確認して `KCIA_AUTO_UPDATE=0 python kcia.py` を使ってください。古い更新キャッシュは自動削除しません。利用中のプロセスがないことを確認してから手動整理してください。

`python kcia.py update check` で手動取得、`python kcia.py update status` でキャッシュ確認。`KCIA_AUTO_UPDATE=0` で確認・適用を無効にできます。GUI以外の訓練CLIでは自動更新しません。更新に依存関係の追加がある場合、別途インストールが必要です。Pythonパッケージの自動インストールは行いません。

## 配信者（公開前に必須）

このZIPには実運用の署名鍵・公開鍵設定を含めていません。公式配信先は GitHub Releases です。具体的な設定は README_V151_15_DESKTOP_RELEASE_JA.md を参照。現時点では自動更新処理はデフォルトONですが、配信設定が存在しない場合は通信も適用も行いません。既存のWANシグナリングサーバーから更新情報を受け取る機能はありません。

1. 初回のみ、配信用Ed25519鍵を**リポジトリ外**に作成し、公開鍵入りの設定ファイルを生成します。URLは実際に管理するHTTPS配信先に置き換えてください。

```sh
python scripts/sign_kcia_release.py init \
  --key "$HOME/kcia-release-signing.key" \
  --manifest-url https://github.com/arusyukuhai/KCIA/releases/latest/download/manifest.json \
  --config update-channel.json
```

2. `update-channel.json` を初回配布ZIPのルートに同梱してください。既存利用者は `~/.config/kcia/update-channel.json` に配置することもできます。配布時は信頼できる経路で公開鍵を届けてください。`KCIA_UPDATE_CONFIG` で明示的に設定ファイルを指定できます。秘密鍵は配布物・Git・サーバーに含めず、バックアップを厳重に保管します。
3. 次回以降のリリースは `kcia_update.py` の `VERSION` とZIP内のソースを更新し、完全版ZIPを作成してから署名します（差分パッチではなく完全版）。例:

```sh
python scripts/sign_kcia_release.py sign \
  --key "$HOME/kcia-release-signing.key" \
  --archive KCIA_v151_16_full.zip --version 151.16 \
  --url https://github.com/arusyukuhai/KCIA/releases/download/v151.16/KCIA-151.16-source.zip \
  --output manifest.json
```

4. ZIPをHTTPS配信先に先に置き、その後で `manifest.json` を更新します。同一バージョンの内容を差し替えず、必ずバージョンを上げてください。GitHub Releasesの固定アセットURLまたはHTTPS静的配信でも利用可能です。配信URLは運用者が決めてください。公開鍵ローテーション・期限付きメタデータ・緊急失効配信は未実装です。

## 検証範囲

CPUの単体・GUIブリッジ回帰テスト、署名改変、ハッシュ不一致、ZIPパストラバーサル、予約名、バージョン不一致、旧版拒否、未署名ソース拒否、元データの維持を確認。実配信先への接続、macOS/WindowsのWebView実機での新版起動、長期WAN学習中のダウンロードは未検証です。
