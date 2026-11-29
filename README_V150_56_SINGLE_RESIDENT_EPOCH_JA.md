# KCIA v150.56 — 単一モデルによる認証済み Epoch 切替

## 背景

v150.55までは、認証済みEpochを切り替える際、現行モデルに加えて新世代のモデルを `load_model(args)` でMPS上へ新規ロードしていた。特にQwen3.5-0.8Bのような大きなモデルと4.27 GiB前後のMetal利用可能メモリでは、別モデルの先読みがOOM・勾配NaN/Inf・学習停滞につながりうる。

本バージョンは **MPS環境ではデフォルトで単一モデル切替** を使う。CPUにも第2の巨大モデルを生成しない。認証済みシャード・署名済み差分は事前検証・ディスクへステージし、切替の瞬間だけ現行モデルを書き換える。従来のCPU/CUDA向け独立モデル準備は原則そのまま（安全な二重バッファを利用）。

## 処理順序とクラッシュ耐性

1. Certified checkpoint proposal/cut/manifestを検証。`stage_verified_local_view`でシャードを検証済みローカルビューにハードリンクする。GPUで `load_model` を行わない。旧モデル・旧Optimizer・旧Journal・旧WebRTCを活かしたまま次世代の新しい**空の**Journal、未使用のOptimizer、Carry Archiveのみ準備する。**旧の未確定勾配はここでゼロ化しない**。
2. `DeferredCertifiedCarry` でcutまでに認証済みCheckpointがカバーする過去イベントをスキップし、**未反映の元の署名付きイベントバイト列だけを検証・永続化**。旧イベントの署名・序列・ダイジェスト・factor/RMS検査を維持し、この段階では有効な重みへ差分を適用しない。
3. Optimizer stepの境界で`TrainerStepRouter.switch_in_place`を起動。旧トレーナーとネットワークIngressを停止・ドレインし、旧署名Journalの終端に対するCarryハンドオフReceiptを検証する。旧重みを更新し始める前にrouterを**fatal**にして、遷移失敗後にそのまま訓練へ戻ることを禁止する。
4. **専用MPSワーカー**内で、同じ`nn.Module`＋`UniversalAdapter`の既存重みに認証済みCheckpointを上書きし、古いOptimizer状態を破棄、次世代用Anchorを設置する。2本目のモデルは一切生成しない。
5. 新しい`ContinualElasticEngine`はSQLiteの接続元スレッドで初期化。CarryのSQLite读取と署名・CPU検証はメイン側／CPUワーカー、各署名差分を現在のモデルへ適用する部分だけMPS専用ワーカーへ逐次ディスパッチする（`sqlite3.ProgrammingError`防止）。既存の署名を付け直したりダミー差分を発行しない。Carryは一度だけ再生する。
6. 新世代Journal・証明書を再検証し、クラッシュ耐性のあるactive-Epoch pointerを更新してからWebRTC送信先を切り替える。**Pointer公開前に失敗すると旧Journalを残してプロセスを止め、旧認証済み状態から再起動**する。Pointer公開後の送信失敗では再適用をせず送信公開だけ再試行できる。

### 注意: 復旧の意味

この手法はモデルを同一インスタンス上で直接書き換えるため**メモリ上のロールバックはしない**。`freeze`や重みの一部転送中の例外・キャンセルでは、現在のモデルは使用禁止の状態になる。署名付き旧ソースと旧ポインタをディスクに保持し、クリーンな起動で状態を作り直す設計。外部でMacプロセスを強制killした場合の完全リカバリは実機では検証できていない。旧署名付きファイルやManifestを手動削除しないこと。

## 設定・確認

- MPS環境は `KCIA_MPS_SINGLE_RESIDENT_EPOCH` 未指定のとき有効。`KCIA_MPS_SINGLE_RESIDENT_EPOCH=0` で従来の独立新世代モデル準備（低メモリMacでは推奨しない）に戻る。GPU以外の現行経路は維持。
- 実行ソースの確認: `python -c 'from patchlib.release_provenance_v15056 import emit_runtime_source_status; emit_runtime_source_status()'`。`release=150.56 integrity=matched` と表示されること。ZIPの名前だけでは旧GUIが旧Fedparaディレクトリを実行しているか判別できない。
- 実行ログ: `KCIA EPOCH SINGLE RESIDENT STAGED ... second_gpu_models=0 second_cpu_models=0` → `KCIA EPOCH SINGLE RESIDENT MATERIALIZED ... carried=N gpu_model_copies=1` → `LIVE EPOCH ACTIVATED epoch=N`。認証済みEpochが実際に切り替わらなければ成功とはみなさない。
- RAM/ディスク枯渇時は、追加モデルのロードではなく**署名済みCheckpointの検証・Carry保存の段階で停止**する場合がある。これはデータを失わず再試行できる状態。十分な空き容量は別途必要。
- `carry event exceeds configured byte cap` のような一定サイズを超える未反映差分は受け付けない。完全なチャンク化された転送プロトコルではない。v150.54までの64→128 MiB対策は引き継ぐ。
- MPSの現行モデル自体のforward/backward OOM、Gated DeltaNetの数値異常、WebRTC WSS keepalive、Macの物理ディスク不足が解消したという意味ではない。

## 検証

- 単一モデルのbarrier、受信凍結、失敗時のfatal、Pointerとネットワーク送信順序、cancelによるデッドロック回避、署名付きSource履歴保持をテスト。
- 小型PyTorch実モデル＋SQLite＋暗号署名済みCarryを使い、別モデルにCheckpoint＋Carryを適用した結果と**単一モデルin-place**結果が一致することをCPUで確認。
- MPS専用ワーカーとSQLite所有スレッドの分離をテスト。
- Mac実機Metal上での完全なEpoch切替・長時間連続学習、実WAN多ピアの失敗注入試験は未実施。商用安定版ではない。
