# v151.16 — 公開用GUI・インストーラー配布

- Windows x64 のセットアップ EXE と macOS Apple Silicon の DMG を GitHub Actions で作成し、両方のビルドと署名済み更新マニフェストの検証が成功した後に GitHub Releases へ公開する。バイナリは Git の main に直接追加しない。
- タグ `v151.16` を push するか、Actions → KCIA desktop packages → Run workflow で main を選び、publish を有効にする。通常の手動実行（publish=false）はビルド確認だけ。既存タグの付け替え、既存リリースの上書きは行わない。公開には以前の update-channel.json と Environment release の KCIA_RELEASE_SIGNING_KEY が必要。秘密鍵はコミットしない。
- Windows のセットアップ、起動 EXE、ショートカットは既存 PNG から生成する ICO を使用。macOS は既存 ICNS を継続利用。
- FONT 状態、GUI bridge 状態と再接続ボタン、NETWORK のローカル接続/シグナリング設定欄を撤去。WAN は既定設定を使用し、非公開ルーム招待と実接続グラフは維持。CLI のローカル機能は維持。フォントのフォールバックと内部診断、初期化再試行は維持。
- Windows/macOS 実機ビルド、OSコード署名・公証は未確認。Windows 標準はCPU版、MacはMPS対応を想定。

## GitHub への反映
GitHub main に .github がない場合は、差分パッチ適用時に workflow を除外し、別添 desktop-release.yml を .github/workflows/desktop-release.yml に配置してコミットする。既存の update-channel.json は保持する。
