# KCIA v151.19 — デスクトップランタイムの互換性修正

## 配布担当者向け

Windows で `transformers` が `tokenizers>=0.23.1,<0.24.0` を要求する一方、
`tokenizers==0.22.2` が見つかる ImportError に対処する。

- Windows の上書きインストール時に、インストーラー管理下の `runtime` を削除して入れ替える。学習データ領域（既定では `%LOCALAPPDATA%\KCIA`）は削除しない。インストール前に KCIA と全トレーナーを終了すること。
- `requirements-desktop.txt` を既存の3つの requirements と同じ解決処理に渡し、Transformers/tokenizers の互換範囲を明示する。ビルドごとの実際の解決結果は `runtime/kcia-runtime-lock.txt`、実際のパッケージバージョンは `runtime/kcia-runtime.json` に保存する。これはビルド結果のスナップショットであり、全プラットフォームの再ビルドを同じバージョンに固定する事前生成ロックではない。
- 更新マニフェストを署名付き schema 2 に変更し、ランタイム世代と requirements のハッシュを検証する。互換性のないソース更新をダウンロード・起動しない。requirements の変更は自動検出し、ビルダー・Python・CUDA 等の互換性変更時は `RUNTIME_VERSION` も上げること。
- 起動時に同梱ランタイムのパッケージメタデータを照合する。CI では古い tokenizers のメタデータを模したファイルを置いたディレクトリに実インストーラーを適用し、削除と実際の import を検証する。

## v151.18 以前からの移行

旧アップデーターは schema 2 を認識しないため、旧版からのソースのみの自動更新は意図的に拒否される。v151.19 の公式 Windows オンラインセットアップ（`*-windows-x64-setup.exe`）または macOS DMG を一度手動でインストールする。旧クライアント向けに schema 1 のマニフェストを再発行しないこと。

既存のオンラインインストーラー・署名鍵・配布 URL・モデルの学習方式は維持する。配布前に Windows/macOS の CI と、実機の起動・モデル読み込み・学習再開を確認する。

## ローカル検証と配布

```sh
python -m pytest -q tests/test_v15115_update.py tests/test_v15115_platform.py
```

変更をコミットした後、まず GitHub Actions の `KCIA desktop packages` を手動実行し、プレビューを確認する。問題なければ未使用の `v151.19` タグを作成してプッシュする。既に同名タグが存在する場合は上書きせず、VERSION と新しいタグを一致させる。
