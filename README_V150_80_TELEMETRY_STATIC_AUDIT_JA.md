# KCIA v150.80 — GUI / telemetry / SQLite 静的監査

- WebView の status/history/evalStatus/evalCheckpoints/snapshotStatus RPC は、JS 側タイムアウト後も元の native Promise が終了するまで同種の新規処理を開始しない。同一引数は共有し、異なる引数は busy として次回に再試行。永久停止した RPC は自動的に再発行しない。
- 履歴取得失敗時も通常の12秒間隔を維持。手動更新は引き続き優先。Checkpoint 一覧応答は現在選択中の room と照合。900msごとのモデル詳細の全再描画を loss/accuracy 更新だけに限定。
- JSONL の末尾取得を同じファイル記述子・同じサイズで行う。正確に行境界に一致する開始位置を保存。アーカイブの巨大な破損行は16KiB単位でスキップし、非有限の診断値を除去。重複点は詳細な live 行を優先。
- ログファイルが消えた場合の tail 例外を吸収。ログ保存は開始時点のファイルサイズまでに限定。
- EventJournal.count() は data_version/schema_version/total_changes が同一かつトランザクション外の場合のみキャッシュ。別接続の変更や自身の変更後に再集計。署名・DBスキーマ・fsync 設定は不変。

学習、推論、pytest、JS回帰テスト、ベンチマークは未実行。Python AST、JS 構文、差分と ZIP の整合性だけを検証。複数プロフィールの履歴マージ、長期間のログ総量、Checkpoint ディレクトリ走査、実機での効果は引き続き要検証。
