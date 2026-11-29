# KCIA v151.16 — 署名済みデスクトップ配布 / 公開UI

対象リポジトリ: https://github.com/arusyukuhai/KCIA

## 何が変わるか

- `v151.16` などソースと同じタグをpushすると Windows x64 / macOS arm64 のネイティブビルドを開始。Windows のランチャー・Inno Setupインストーラー・アンインストーラーを Authenticode (SHA-256 + RFC3161 timestamp) 署名し検証。macOS は既存ICNS、ネイティブランチャー、Developer ID Application、Hardened Runtime、ネストされたMach-O署名、公証・staple・Gatekeeper評価。
- 署名済み両インストーラー、既存Ed25519ソース更新ZIPとmanifest、SHA256SUMS.txtをGitHub Releasesへ自動公開。ビルド/署名/公証の失敗時は公開しない。巨大な配布物をmainにコミットしない。ブランチの手動実行は未署名テストArtifactsのみ。既存学習データは別ディレクトリのまま。
- Windowsランチャー・SetupのICOは既存 `web/assets/kcia-icon.png` から変換。macOSのICNSとロゴは変更なし。
- FONT CDN!等のフォント状態表示、通常時のGUI接続バッジ、LOCALデバッグ選択欄を削除。従来の接続診断オプションを非表示にした。フォントの取得・フォールバック、WAN設定、実際の接続状態・異常時の再接続ボタン、TRAININGのLoss、保存データ、ローカル診断用バックエンドは維持。

## 1. GitHubの初期設定

GitHub Settings → Environments → `release` を作る。`v*` タグだけに配布を許し、可能なら必須承認者を設定。タグの作成・更新をRulesetで管理する。`desktop-test` は秘密情報なしでテスト用。v151.15の `README_V151_15_DESKTOP_RELEASE_JA.md` に従いEd25519公開鍵 `update-channel.json` をコミットし、`KCIA_RELEASE_SIGNING_KEY` を `release` のSecretに登録する。既存鍵を勝手に再生成しない。

## 2. macOS: Developer ID + 公証

Apple Developer Programに加入し、Developer ID Application証明書（秘密鍵を含む.p12）を取得。Developer ID Installer証明書ではない。App Store ConnectのチームAPIキー（公証利用権限、.p8、Key ID、Issuer ID）を発行する。

`release` Environment Secrets:

| 名前 | 内容 |
| --- | --- |
| KCIA_MAC_CERT_P12_BASE64 | .p12全体のBase64 |
| KCIA_MAC_CERT_PASSWORD | .p12のパスワード |
| KCIA_NOTARY_KEY_BASE64 | .p8全体のBase64 |
| KCIA_NOTARY_KEY_ID | API Key ID |
| KCIA_NOTARY_ISSUER_ID | API Issuer ID |

`release` Environment Variables: `KCIA_MAC_SIGN_IDENTITY` = キーチェーンに表示される完全な `Developer ID Application: ... (TEAMID)` 。

Mac上の例（秘密を画面に表示しない）:

```sh
base64 -i /path/to/developer.p12 | tr -d '\n' | gh secret set KCIA_MAC_CERT_P12_BASE64 --env release --repo arusyukuhai/KCIA
base64 -i /path/to/AuthKey_KEYID.p8 | tr -d '\n' | gh secret set KCIA_NOTARY_KEY_BASE64 --env release --repo arusyukuhai/KCIA
```

CIは一時キーチェーンへインポートし、署名、公証Accepted、stapler validate、spctl評価を要求。キーは一時領域から削除する。Hardened Runtimeの動作・MPSやネイティブ拡張の互換性は実機で確認が必要。

Apple公式: https://developer.apple.com/developer-id/ 、https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution/

## 3. Windows: Authenticode

CIの既定は Microsoft Azure Artifact Signing (Public Trust) + OIDC。AzureでArtifact Signingリソースを作り、本人/組織確認とPublic Trust Certificate Profileを作成。GitHub Actions用Entra IDアプリ（又は対応するマネージドID）のフェデレーション資格情報を作り、GitHub Environment `release` (`repo:arusyukuhai/KCIA:environment:release`) に制限し、そのプロファイルに Artifact Signing Certificate Profile Signer ロールを付与する。Azureで認証可能な国・組織/個人の条件を満たす必要がある。日本の個人開発者にはPublic Trust個人認証の対象外となる場合があるため、利用できると仮定しない。

`release` Environment Secrets: `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`（OIDC、長期クライアント秘密鍵は不要）。

`release` Environment Variables: `KCIA_AZURE_SIGN_ENDPOINT` (例 `https://jpe.codesigning.azure.net`、実際のリソース地域に合わせる)、`KCIA_AZURE_SIGN_ACCOUNT`, `KCIA_AZURE_SIGN_PROFILE`。

Azureが利用できない場合、公開認証局のコード署名証明書＋対応トークン等を使う署名マシンで、`KCIA_SIGNTOOL` (SDK SignToolのパス)、`KCIA_SIGN_CERT_THUMBPRINT` (CurrentUser/Myの証明書SHA-1 thumbprint)、必要なら `KCIA_SIGN_TIMESTAMP` を設定し `python packaging/build_desktop.py --signed --out dist` を実行できる。CIのAzure方式から切り替える場合は署名ジョブをその認証局/署名サービスに合わせる必要がある。自己署名証明書は一般配布のPublic Trustの代わりにならない。依存ライブラリの既存署名は変更しない。SmartScreenの評判警告が完全になくなるとは保証しない。

Microsoft公式: https://learn.microsoft.com/en-us/azure/artifact-signing/quickstart 、https://learn.microsoft.com/en-us/azure/artifact-signing/how-to-signing-integrations

## 4. リリース

v151.15から差分を適用し、公開鍵設定もコミットする。最初に Actions → KCIA desktop packages → Run workflow を mainで実行し、未署名の試験Artifactsを取得して動作確認。その後:

```sh
git tag v151.16
git push origin v151.16
```

https://github.com/arusyukuhai/KCIA/releases に `KCIA-151.16-windows-x64-setup.exe`、`KCIA-151.16-macos-arm64.dmg`、ソース更新ZIP、manifest、SHA256SUMS.txtが揃う。ダウンロードURLは実際の公開後に有効になる。公開済みタグは上書きしない。途中で失敗した下書きReleaseがあれば内容を確認してから管理者が処理する。

## 5. 制限

実際の秘密鍵・Apple/Azureアカウントは提供されていないため、署名・公証・GitHub Actions実行・配布物の生成は未検証。本変更はCIとソースの実装。Windows x64 CPU版、macOS arm64のみ。ネイティブ実機で起動、学習、停止、再開、アップデートを確認して公開。既存ソース自動更新はネイティブランチャーや署名を更新しないため、v151.15以前のインストール済みアプリには一度新インストーラーを適用すること。公開時に各アセットがGitHub Releasesのサイズ制限内であることも確認する。
