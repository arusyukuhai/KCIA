# KCIA v149 — GPT-2射影高速化と遠隔LoHAのキャッシュ

v148からの差分。**LoHA/LoRAの署名済みパッチ形式、Journal、P2P/SCTPフレーム、Nimサーバーは変更しません。** 既存ピアと通信できます。更新前には学習ワーカーを停止してください。

## 1. GPT-2/Hugging Face Conv1Dの低ランクForward

`patchlib/core.py` ではv148の `nn.Linear` 用factorized fast pathを、Hugging Faceの通常の `transformers.pytorch_utils.Conv1D` 形式にも追加しました。

- HF Conv1Dは`weight`を **[入力次元, 出力次元]** で保持し、標準 `nn.Linear` とは転置されています。従来は毎Forwardで全サイズのLoHA更新行列を作成していました。
- 2次元のLoHA/LoRAを **転置方向も含めて直接低ランク計算**し、元のaddmm+bias+viewに足し込みます。アンカー差分、遠隔ピアの平均、異なる物理ランクを維持します。
- **float32かつ小バッチ**で、既存の計算量判定に合格した場合だけ高速経路を使います。長文、float16/bfloat16、autocast、HF Conv1D以外の特殊レイヤー、streaming baseは以前どおりの密行列方式です。これは安全性のための仕様です。
- `merge_into_base()` で上書きforwardを解除します。モデルの重み共有・state_dict・シリアライズ形式は変わりません。
- 既定で有効。`KCIA_FAST_FACTOR_LINEAR=0` で無効化できます（v148と同じスイッチ）。

## 2. 固定された遠隔LoHAの中間行列キャッシュ

`FrozenDelta` のLoHAは、署名付き因子が受信・検証されると次の更新まで**不変**です。これまで毎Forwardで生成していた有効ランク `r²` の左右のKhatri-Rao因子を、同じFrozenDeltaに限り一度だけ生成して再使用します。

- **ローカルの訓練対象の因子はキャッシュしません。** Optimizer更新とBackwardを妨げないためです。
- キャッシュは**プロセス全体で既定32 MiB**に制限します。予算に収まらないときはキャッシュせず以前どおりに計算します。メモリ節約が優先の端末では`KCIA_REMOTE_FACTOR_CACHE_MIB=0`にできます。
- 使用可能な範囲は`0..1024` MiB。環境変数が不正ならキャッシュ無効です。上限を大きくするほどGPU/CPUメモリ使用量が増えます。
- キャッシュは`persistent=False`、チェックポイントには入りません。モジュールが破棄されたら予算が返却され、`.to(device)`にも追随します。非同期実行で初回生成が競合しないようロックを使用します。
- 数値精度を変える圧縮ではありません。署名済み因子は一切変更しません。

## ローカルCPUマイクロベンチマーク

```bash
python -m benchmarks.benchmark_v149_projection_cache
```

測定例: float32、1024×1024、LoHA rank8、入力4トークン、CPUスレッド1、各12回中央値。

| 比較 | 旧方式 | 新方式 | 局所的な高速化 |
|---|---:|---:|---:|
| GPT-2型Conv1D Forward | 6.23ms | 0.48ms | 12.9倍 |
| GPT-2型Conv1D Forward+Backward | 21.42ms | 1.07ms | 20.0倍 |
| 固定遠隔LoHA因子を適用するForward | 0.153ms | 0.039ms | 3.9倍 |

**これは単一層・単一更新処理のCPU局所測定であり、LLM全体の学習、CUDA/MPS、WANの高速化倍率を意味しません。** 実モデルのGPUプロファイルによって改良すべき部分は変わります。

## 検証と限界

```bash
python -m pytest -q tests/test_v148_training_efficiency.py tests/test_v149_conv1d_remote_cache.py
python -m benchmarks.benchmark_v149_projection_cache
```

Forward/Backward一致・アンカー・遠隔更新・キャッシュ無効化・予算上限・同時初期化・モデルのmergeを検証します。混合精度LoHAで密更新行列を完全廃止する方式、4bitベース重みのfused GEMM、スナップショットの非同期コミットは引き続き未実装です。大量GPUピアとの実WAN試験も未実施です。
