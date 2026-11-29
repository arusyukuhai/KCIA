# KCIA v151.15 — デスクトップ配布と自動更新（Alpha）

公式リポジトリ: https://github.com/arusyukuhai/KCIA

## ビルド

`.github/workflows/desktop-release.yml` の **KCIA desktop packages** を Actions → Run workflow で実行。Windows x64 の `KCIA-151.15-windows-x64-setup.exe` と Apple Silicon macOS の `KCIA-151.15-macos-arm64.dmg` を Artifacts に出力する。タグ `v151.15` では両ビルドの成功後に署名済みソース更新を同じ Release に公開する。

Python 3.12、PyTorch、pywebview、aiortc、HF依存関係を同梱するため、利用者側の Python インストールは不要。Windows は WebView2 Runtime が必要（Windows 11 では通常導入済み）、macOS は OS 標準の WebKit を使用する。Windows の CI 標準ビルドは CPU 版。CUDA 版は対応ドライバのある環境向けに Windows 上で `python packaging/build_desktop.py --torch-index https://download.pytorch.org/whl/cu128 --out dist` として別途ビルドできる（未検証）。Mac は Apple Silicon のみ、Intel Mac/Windows ARM64 は対象外。ローカルビルドには uv と Windows では Inno Setup 6 が必要。CI の macOS は ad-hoc 署名のみ、Windows は Authenticode 未署名。一般配布前に Developer ID 署名・公証、Authenticode 署名を整備すること。

## 初回だけ行う配信設定

リポジトリのルートで `cryptography>=43` をインストールし、以下を実行する。秘密鍵を Git に追加しないこと。既存の配布鍵があるなら上書きせず、対応する公開鍵設定を使う。

```sh
python scripts/sign_kcia_release.py init \
  --key "$HOME/kcia-release-signing.key" \
  --manifest-url https://github.com/arusyukuhai/KCIA/releases/latest/download/manifest.json \
  --config update-channel.json
```

生成した `update-channel.json`（公開鍵のみ）を Git にコミット。GitHub の Settings → Environments で `release` を作成し、公開前の承認を設定することを推奨。`release` の Environment secret `KCIA_RELEASE_SIGNING_KEY` に秘密鍵32バイトの Base64 を登録する。GitHub CLI が使える場合、値をターミナルに表示せずに登録できる。

```sh
python -c 'import base64,pathlib;print(base64.b64encode((pathlib.Path.home()/"kcia-release-signing.key").read_bytes()).decode())' | gh secret set KCIA_RELEASE_SIGNING_KEY --env release --repo arusyukuhai/KCIA
```

初回設定とビルドを確認したら、リポジトリにタグを作って push する。

```sh
git tag v151.15
git push origin v151.15
```

Release job は公開鍵の一致、タグとソースバージョン、アーカイブ署名・ハッシュ・構造を検証。両OS向けの配布物と署名済み更新用ZIP、`manifest.json` が揃った場合のみ下書き Release を公開する。公開済みのタグ/アセットを上書きしない。CI の秘密鍵使用を避けたい場合は `scripts/sign_kcia_release.py sign` でオフライン署名し、同じ固定アセット名で手動 Release を行う。

## 更新の動作と制限

- GUI 起動時・6時間ごとに GitHub Releases のマニフェストを確認し、更新用 ZIP をバックグラウンドで取得。署名・バージョン・サイズ・SHA256・パスを検証後、次回起動時のみ適用する。学習を強制停止しない。データルート、既存プログラム、Python 環境は保持する。署名のない更新は実行しない。配信設定未作成ならネットワーク更新は無効（`unconfigured`）。
- ソース更新のみを自動適用する。依存関係やネイティブランタイムの更新は新しいインストーラーを配布すること。互換性のないソース更新を同じ配信チャンネルに公開しない。起動後の健康チェック付き自動ロールバック・署名鍵ローテーション・強制更新は未実装。キャッシュ不正時はその候補を起動しない。手動ロールバックはデータ形式互換性を確認し `KCIA_AUTO_UPDATE=0` で実行する。
- Windows では POSIX flock の代わりに LockFileEx、オフセット I/O、WRITE_THROUGH を用いる。停止要求はファイルと親監視を経由し、TerminateProcess で学習を強制終了しない。Windows はディレクトリ fsync の耐久性が POSIX と同等ではないため旧ジャーナルの自動破棄とオンライン GC は保留する。ディスク容量に注意。
- 本変更で ANNA や個別学習設定、画面分割は変更していない。Windows/macOS ネイティブビルド、GPU/WAN 長期学習、Windows の停電回復は未実証。公開前に Actions の成功と実機の開始・停止・再開・更新を確認する。
