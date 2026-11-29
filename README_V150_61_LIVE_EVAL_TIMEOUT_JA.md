# KCIA v150.61 — Live Eval timeout recovery

v150.60 の Live Eval を修正。学習モデルの複製・ディスクへの重み保存は引き続き不要。

- 生成の協調的時間予算を 60 秒から 180 秒に変更。`KCIA_LIVE_EVAL_SECONDS` で 10〜600 秒に設定可能。予算に達した場合、生成済みトークンがあれば PARTIAL として返す。ユーザーのキャンセルは結果を破棄する。
- GUI で学習安全境界の待機、推論準備、生成済みトークン数、キャンセルを区別。状態取得 RPC の一時的なタイムアウトは再取得するが、生成要求は自動再送しない。
- IPC を trainer の起動初期に開く。待機中の要求はキャンセル可能。安全な境界に 180 秒で到達しなければ待機エラーを返し、後から実行しない。
- GUI の共有ロックが使用中なら状態取得を待たせず busy として返す。生成受付・キャンセルも長時間ロック待ちをしない。
- 重み変更との排他、既存の LoHA/optimizer 状態保持、KV キャッシュ無効、ディスクへの書き出しなしを維持。GPU カーネル自身が停止している場合には協調キャンセルや時間制限は即座に効かない。P2P・Journal・通常保存の処理は従来どおり。

## 適用と確認

GUI/Trainer を正常終了して v150.60 から差分を適用。再起動して Live model / saved weights、AUTO、まず MAX NEW TOKENS 32〜64 で試す。`python -c 'from patchlib.release_provenance_v15061 import emit_runtime_source_status; emit_runtime_source_status()'` で matched を確認。

Linux CPU 環境で Live Eval と近年の関連回帰テスト計38件通過（Live Eval 10件、うち今回追加3件）。別途、古い v35 のテスト4件は変更前 v150.60 と同じ AutoConfig モック不足で失敗。Mac/MPS 実機、実 Qwen、WAN E2E、実際のユーザーのエラーメッセージ全文は未確認。
