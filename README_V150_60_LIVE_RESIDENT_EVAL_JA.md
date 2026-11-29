# KCIA v150.60 — Live Resident Eval

v150.59 を基に、GUI の Eval が稼働中の同一ルームの学習モデルを直接使用する経路を追加しました。

## 使用方法

1. 既存の KCIA GUI と Trainer を正常終了し、ソースを更新して再起動する。学習履歴や Application Support 以下のデータを削除する必要はない。
2. 対象ルームで学習を開始する。
3. EVAL で重みを `Live model / saved weights`（既定）、精度を AUTO に設定し Generate を押す。Save current weights は不要。
4. 同じルームの稼働中モデルを使用した場合、Live の表示とローカルステップ等が返る。これは認証済みのグローバル Checkpoint ではなく、そのピアの現在のモデルである。
5. 保存済みモデルだけを使う場合は Saved checkpoint only を選択する。学習停止時の従来の推論経路も維持する。

## 実装

- `patchlib/live_eval.py`: GUI と Trainer の間に継承された匿名 socketpair を設ける。待受ポート、IPC ファイル、重みファイルの作成なし。要求は一度に一つ。トークナイザはローカルキャッシュからのみ読み込む。
- `patchlib/elasticnet.py`: 学習・受信差分統合の安全な境界で推論する。既存のモデル実行経路とロックを使用し、推論中はローカルの重み更新を停止する。P2P 通信処理は維持し、適用は後で行う。ディスク不足による署名イベント保存待ちでも要求を処理する。
- `patchlib/gui.py`, `patchlib/webview_controller.py`, `web/desktop_webview.*`: 同一ルームのライブモデルを優先し、保存済み重みへの意図しないフォールバックを禁止する。取消と状態表示に対応。
- 推論は現在のデバイス・精度のまま no_grad で行い、各モジュールの training フラグを finally で元に戻す。Optimizer や未送信 LoHA を破棄・リセットしない。生成は greedy、KV cache 無効、現在のコンテキスト長を上限とする。キャンセルと生成時の 60 秒の協調的な時間制限を設ける（GPU kernel 自体の強制中断ではない）。

## 制約

- POSIX (macOS/Linux) の GUI Trainer を対象とする。既にロード済みの検証済みモデルが必要。別ルーム、停止中のモデル、明示的に保存済み重みを選択した場合は従来経路。Live で精度を変更することはできない。
- Eval 自体は重みを保存しないが、通常の学習・Journal・自動 Checkpoint・ログの書き込みは別処理として継続する。ディスク空き容量がゼロでもアプリ全体が正常動作する保証ではない。
- 推論の activation 用メモリは必要。同一プロセスなのでネイティブ GPU クラッシュを完全に隔離できない。重い要求は制限・拒否される場合がある。
- テスト環境は Linux CPU、PyTorch 2.10.0。新規7件を含む回帰テスト79件通過。旧4件の失敗 (test_elastic 3件、test_roomid 1件) は未改変 v150.59 でも再現する target_scope 欠落の fixture エラー。実機 Mac/MPS・実 HF Qwen・WAN E2E は未検証。
