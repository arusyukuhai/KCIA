# KCIA v150.62: Live Eval の省計算化

v150.61 のディスク書き出し不要の学習モデル推論を維持し、greedy causal LM の KV cache を余裕がある場合にだけ有効化します。過去の入力位置を毎回全て forward する必要がなくなります。対応する forward シグネチャが明示されているモデルでは logits_to_keep=1 (旧名 num_logits_to_keep=1) を指定し、最終位置の語彙ロジットのみを要求します。Hugging Face 自体がこの最適化を既に行う版では追加効果はありません。

- キャッシュはリクエスト内だけで使用。モデルの config.use_cache、学習モード、optimizer を変更しません。既存の adapter lock、no_grad、キャンセル、時間上限を維持。
- CPU/CUDA/MPS のメモリ余裕を調べ、通常 attention の FP32 上限推定と伸長余裕を確保。Qwen 型 hybrid では recurrent state も保守的に加算します。推定ができないモデル、encoder-decoder、非 dynamic 設定、メモリ不足では従来の uncached 方式。推定は保証ではありません。
- cache 対応エラーや捕捉可能な OOM では cache なしで一度だけ再試行（時間上限は共通、生成は先頭からやり直し）。無関係なエラーはそのまま表示。GPU ドライバが強制終了する OOM までは救済できません。
- `KV CACHE ON` / `KV CACHE FALLBACK` を結果に表示。詳細結果には kv_cache_reason、kv_cache_estimated_bytes、last_logit_only 等を返します。
- `KCIA_LIVE_EVAL_CACHE=0 python kcia.py` でキャッシュを無効化できます。通常は auto。モデル重み、チェックポイント、KV cache のディスク保存は追加しません。

## 適用
KCIA を全停止し、v150.61 のルートで差分パッチを git apply --check、git apply してください。完全版 ZIP も利用できます。学習開始後に EVAL / Live model / AUTO を選択します。

## 検証範囲
Linux CPU / PyTorch 2.10.0。生成の合成モデルと実際の小さな Torch attention での一致、ポリシー、OOM/互換性 fallback、既存の学習状態保護・IPC・Eval 回帰テストを実施。55 passed / 4 failed (4件は v150.61 でも再現する旧 AutoConfig mock の不足)。Transformers が環境にないため実モデル/HF generate の実機検証は未実施。Mac/MPS、CUDA、Qwen3.5 の速度実測は未実施。速度倍率の保証はありません。
