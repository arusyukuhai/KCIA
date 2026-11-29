# KCIA v150.37 — Qwen巨大EmbeddingでのOOM修正

## 根拠となるログ（2026-11-23 19:27–19:29 JST）

- `Qwen/Qwen3.5-0.8B` のGenesis生成、LoHAアダプタの作成、全Splitからの最初のバッチ取得は成功。
- `KCIA CONTEXT FIRST BATCH effective_max_tokens=1024 batch_tokens=1024`。
- `physical_rank=8`, `patch=11813696`, `wide_lora_groups=37`。
- 5回のMPS OOM復旧で文脈長を1024→768→576→432→324→243に縮小しても失敗。
- 直接の失敗箇所は `patchlib/core.py`, `FactorDelta.delta` → `_cp` → `factors[0] @ factors[1].T`。MPSは追加976 MiBの密行列の確保に失敗。
- そのため、文脈長・通信間隔だけの調整では根本原因を解消できない。

## 変更内容

1. **Embedding因子の行選択（`patchlib/core.py`）**
   - 標準 `nn.Embedding` に差分行選択を行うforward経路を追加。`F.embedding` は凍結した元重みから必要なトークン行だけ取得。
   - LoRA: 取り出した左因子の行 × 右因子。LoHA: 左2因子の必要な行だけ集めて、その場でrank²積を計算。
   - `anchor` の減算・`remote` の加算・ピア数による平均を元の符号付き差分仕様に従って適用。重み共有・padding行の逆伝播もテスト。
2. **巨大なLM出力Linearのメモリ節約**
   - 既存の高速パスはfp32のみ/計算量推定により巨大ヘッドでも密行列生成に戻ることがあった。64MiB以上の組み込みLinearでは、半精度重みや長い系列でも、差分行列を生成せず低ランクのまま計算する。
   - もとの `F.linear` はそのまま実行し、差分の小さい結果だけを合成。半精度やautocastでは丸めの順序が変わるため、微小な数値差が生じる場合がある。
3. **登録時の一時的な密行列を回避**
   - 巨大なPyTorch標準Embedding/Linearのparametrization登録時に、形状検証を目的とする高コストなforwardを省略（同じ形状のFactorDeltaのみ）。
4. **保持する仕様**
   - LoHA物理rankの最低8、既存ルーム、通信プロトコル、署名済み更新フォーマット、AdamWモーメント、SFT/PPO/Split/UIの変更なし。

## 確認

- CPU上で、LoRA/LoHAの差分、パディングを含む勾配、共有されたEmbedding/LM Head、anchorとremoteとの合成、half dtypeの大きなlm_head、merge時のforward復元、大きな語彙の登録時に密行列を生成しないことを確認。
- 関連Pythonテスト109件成功（実行環境でのCPU単体回帰試験）。
- **Mac MPS実機でQwen3.5-0.8Bの学習を完走したことを意味しません。** ベース重み、内部アクティベーション、巨大なlogits、AdamWの状態は依然としてメモリを使用します。学習開始後の別のMPS OOMはあり得ます。

## 適用方法

- v150.36のプロジェクトを停止した状態でv150.37完全版に置き換えるか、v150.36との差分パッチを適用してください。
- 例: `patch --dry-run -p1 < KCIA_v150_37_from_v150_36.patch` の後に `patch -p1 < KCIA_v150_37_from_v150_36.patch`。
- 既存の署名済みルーム・ジャーナルは消さないでください。レイアウトや保存形式は変更していません。
- `KCIA_FAST_FACTOR_LINEAR=0` を明示すると出力Linearの低メモリパスが無効になるため、巨大Qwenでの学習時には無効化しないでください。
- なお同じログでMPSの上限が4.27GiBでした。必要なら一時的に小さなmax_lengthで開始し、メモリログを確認してください。MPSのhigh watermark ratioを0へ設定することは推奨しません。
