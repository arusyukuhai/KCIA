# KCIA v150.38 — Qwen3.5 MPS OOM: loss/head chunking + safe retry

## ログで確定している事実

- 対象モデル: `Qwen/Qwen3.5-0.8B`、`qwen3_5_text`、LoHA物理ランク8、最大文脈1024。
- Hugging Faceデータセットの初回バッチ取得とトークン化は成功。
- 以前の巨大Embedding deltaによる約976 MiB一時確保はv150.37で対策済み。
- 最新の実行では、1024→768→576→432→324→243と5回のMPS OOM再試行後に停止。
- 最後の例外は、モデル計算失敗後、わずか2 KiBをMPSへ転送する際にもメモリ上限約4.27 GiBを超えていた。
- `recovered=0 events`、学習更新の署名・公開は行われていない。GUIの「起動ステップ」とoptimizer stepは別。

## 今回の対策

### 1. OOM tracebackのGPUオブジェクト保持を切断

`patchlib/mps_memory_v15031.py`: MPS OOMを `except` 中に保持したまま再試行を行わない。例外のテキストのみ記録し、`except` スコープを離れてからGC・MPSキャッシュ回収、勾配ウィンドウの再計算を行う。リトライ時も失敗例外オブジェクトを次の試行へ持ち越さない。長いforward stackに保持されるGPUテンソルを減らすことが目的。

復旧時の `KCIA MPS OOM POST-CLEAN allocated_mib=... driver_mib=...` を新規ログに追加。署名済みイベント・AdamW状態は変更しない。

### 2. Qwen3.5 PTの全語彙logitsピークを削減

`patchlib/chunked_causal_v15038.py`: text-only `qwen3_5_text` のPT限定で、通常のHFベースモデルforwardから得られたhidden stateに対し、LM headと次トークンCross Entropyをデフォルト16トークンずつ計算する。各チャンクのヘッド/損失は**non-reentrant checkpoint**で逆伝播時に再計算されるため、`[全シーケンス長, 全語彙]` のlogitsを一括保持しない。無効ターゲット `-100` を除いて損失を平均し、従来の数学的損失と一致させる。

この最適化は、他アーキテクチャ、独自input-map、SFT/PPO混合、EVALには適用しない。学習時のtoken accuracyは計算が必要なステップだけチャンクごとに算出して維持する。

設定: `KCIA_CLM_HEAD_CHUNK_TOKENS=16` がデフォルト。有効範囲1..64。通常は変更不要。

### 3. 互換性

LoHAの物理ランク下限8、通信間隔、既存署名付きjournal、optimizerモーメント、チェックポイント形式、GUIのSplit設定を変更しない。新たな通信プロトコルなし。過去の安全なルームに対してソース更新のみで適用可能。

## 検証と限界

- CPU上の小型Qwen3.5互換モデルで、通常のクロスエントロピーと全パラメータ勾配が一致することを検証。
- KCIA `run_step` に通した学習・精度集計・optimizer stepを確認。
- 擬似MPS OOMで、失敗したforwardのtracebackが再試行の前に解放されることを弱参照で検証。
- その他の回帰テストも実行。
- **Mac実機・Qwen3.5-0.8Bの長時間学習は未検証**。Qwen3.5の線形アテンションは、このMacの環境では `causal_conv1d` と `flash-linear-attention` がなく、遅いPyTorchフォールバックになっている。この部分のメモリ消費・計算負荷によっては4.27 GiBのMPS限界で依然OOMとなり得る。
- `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` はシステムの不安定化を招くため設定しない。

## 次の実機チェック

1. v150.37で起動中の学習プロセスを完全に終了し、v150.38へ差し替えて起動。
2. `KCIA CHUNKED CLM HEAD` が初回PTバッチで表示されることを確認。
3. `elastic steps` が増え、少なくとも1 optimizer step（grad_accum=4なら4 minibatch）まで進むかを見る。
4. 再度OOMが出る場合、`KCIA MPS OOM POST-CLEAN` の割当量を添えてログを確認。これでグラフ保持と、Qwen本体のメモリ要求を切り分けられる。

推奨: ほかのGPU負荷の高いアプリを閉じ、共有メモリに余裕を持たせること。破損していない署名付きjournalを削除しないこと。
