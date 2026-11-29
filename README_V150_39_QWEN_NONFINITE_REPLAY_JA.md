# KCIA v150.39 — Qwen3.5の非有限損失を診断し、安全に勾配ウィンドウを再計算

## 今回のログ（2026-11-23 21:01〜21:04）の事実

- v150.38では `KCIA CHUNKED CLM HEAD` が有効になり、Qwen3.5-0.8B、LoHA物理rank 8、context 1024の最初のミニバッチで `elastic steps=1 ... loss=12.652` を記録した。ここまでは前回のMPS OOMから改善した。
- `grad_accum=4` のため、`elastic steps=1` は **1ミニバッチ成功**であり、まだAdamWのoptimizer step完了ではない。署名済み更新イベントも0。
- ディスク空きが995MiBになった際に `KCIA DISK PRESSURE HOLD` が出たが、その後 `RECOVERED` した。これは今回の例外の直接原因ではない。ただし継続学習には空き容量の確保が必要。
- 最後の例外は `ModelContractError: nonfinite loss`。ログだけでは、非有限値がQwenのGated DeltaNet内部で発生したのか、LM headで発生したのか、あるいは直前ミニバッチの勾配だったのかは判定不能。QwenのPyTorchリファレンスフォールバック警告だけでは原因確定とはならない。

## 変更点

1. `patchlib/chunked_causal_v15038.py`: Qwen3.5のベース隠れ状態がNaN/InfかをLM headの計算前に判定。隠れ層が有限なら、LM head / CEの後に非有限損失を検出。例外に `stage=hybrid-backbone` または `stage=lm-head-cross-entropy`、context、dtypeを追加。
2. `patchlib/local_training_v110.py`: Qwen3.5のMPS PTでは、各ミニバッチ逆伝播後に現在の累積LoHA勾配の総ノルムを非破壊で検証。損失が有限でも勾配が非有限の場合、AdamWに渡さず停止/再計算に切り替える（他タスクは変更しない）。
3. `patchlib/mps_memory_v15031.py`: Qwen3.5 MPS PTの**非有限損失・勾配**を対象とした、有界で安全な再計算。過去の同一gradient accumulation windowにあるCPU入力を保持し、失敗時は未確定勾配を全消去し、最大5回、文脈長を段階的に短縮してウィンドウ全体を再計算。OOMの場合と同様、例外のtracebackを保持したまま再試行しない。
4. 新ログ: `KCIA QWEN NONFINITE DETECTED ...`、`KCIA QWEN NONFINITE REPLAY ...`、`KCIA QWEN NONFINITE RECOVERED ...`。失敗が続く場合はoptimizerを更新せず原因を明示して終了。すべてのデータ問題・任意モデルを自動スキップする仕組みではない。

## 保護対象・制限

- LoHA最低物理ランク8、AdamWモーメント保持、署名済みイベント・ジャーナル・通信フォーマット、既存ルームのimmutable manifestは変更しない。**非有限値を0に置換して学習を偽装しない。**
- 固定の検証セット、Qwen3.5のGated DeltaNet演算器そのものの数値不安定が解消したとはまだ断言できない。
- MPS実機で `Qwen/Qwen3.5-0.8B` を長時間学習したテストは未実施。ここでの回帰テストはCPU上の模擬Qwenと既存テスト。
- すべての再計算が失敗する場合は、別途Gated DeltaNetのFP32計算・CPUオフロード等を実装する必要がある。単に非有限値を無視してoptimizerを進めるのは危険。

## 導入と次の確認

1. 学習プロセスを停止。現在のv150.38にパッチを適用するか、完全版へ更新。署名済みルームのDBは削除しない。
2. `python kcia.py disk-report` と `df -h ~` で保存領域を確認。Qwenのスナップショットは数GiB級なので、最低でも数GiBの空きを確保。
3. `python kcia.py --gui-safe` で再起動。`KCIA QWEN NONFINITE DETECTED` が表示されたら `stage=`、実効context、replay結果を確認。
4. `grad_accum=4` のとき **4ミニバッチ以上**かつoptimizer step完了まで確認。`emitted=0` だけでoptimizerが実行されなかったとは判定できない（更新イベントの公開は別段階）。

## テスト

- Qwen隠れ層の非有限値検出とステージ識別、非有限値の再計算成功・再計算上限、前のミニバッチの勾配二重加算防止、AdamW未更新、不関連なモデルの失敗を握りつぶさないことを検証。
- 前バージョンのMPS OOM/Embedding/Qwen/GUI・Eval回帰テストも実行。
