# KCIA v148 — 低ランク計算・先読み・ハッシュ共有とモデル統計表示

v147からの更新。既存署名イベント・LoHA因子シリアライズ・ジャーナル・
シグナリングの通信プロトコルに変更なし。ConoHa側の新規変更は不要です
（累計統計の収集には **v143以降のシグナリングサーバー** が必要です）。

## 主要変更

1. `patchlib/core.py`：**標準 `nn.Linear` のみ**、float32でトークン数とLoHAランクから
   有利と推定されたときに限り、`(ABᵀ) ⊙ (CDᵀ)` の展開をせず、
   `A[:,i] ⊙ C[:,j]`、`B[:,i] ⊙ D[:,j]` の有効ランク `r²` を用いて
   入力へ直接適用。アンカー差分・遠隔ピアの平均も維持。多数トークン、
   autocast、半精度、特殊Linear、ストリーミングベースでは従来方式。
   `KCIA_FAST_FACTOR_LINEAR=0` で無効化できます。
   `merge_into_base()` 時には高速化用のインスタンスメソッドを外します。
2. `patchlib/expert_memory.py`：独立した4bitエキスパートLinearでも、
   float32小バッチでLoHAの**密な更新行列**を作らない方式を選択。
   **4bitのベース重みそのものはまだ展開**します。量子化GEMMの専用カーネル
   を実装したわけではありません。
3. `patchlib/batch_prefetch.py` と `elasticnet.py`：GPU/CPUの学習中に次バッチを
   1個だけ非同期取得。分散Criticルートは順序保証のため従来どおり。
   `KCIA_BATCH_PREFETCH=0` で無効化できます。CPU上の乱数生成と
   学習処理を並行させるため、厳密な実行順序を要求する実験ではOFFを推奨。
4. `patchlib/elasticnet.py` と `p2p.py`：同一署名イベントのfanout時、
   **同じbytesオブジェクトと同じSHA-256タスク**を送信先で共有。
   `SharedWire`はメモリ上の送信キューだけで使い、P2Pフレームや
   署名内容には一切現れません。受信側の独立ハッシュ検証は維持。
   NEED/リペアや合成イベントでは従来のハッシュ検証を維持。
5. `web/desktop_webview.*`：MODELSの選択モデル詳細で**現在オンライン人数、
   累計参加ピア数、累計訓練時間**を並列表示。モデルカードでも統計を表示。
   WAN登録ルームの情報とローカルキャッシュが同じルームIDで重なった場合、
   サーバー取得の累計統計を優先。非対応サーバーからの欠損値は「未取得」。

## 実測の注意

`python -m benchmarks.benchmark_v148_fast_linear` は小さな単層モデルの
CPU/float32マイクロベンチマークです。結果は実行環境に依存します。
GPU・Mac MPS・実WAN・LLM全体のスループット改善率とは異なります。

## 未実施（意図的）

- 専用CUDA/MPSの4bit fused GEMM：現行の純PyTorchだけでは安全に実装できません。
- SQLite・署名履歴の非同期コミット／チェックポイント間隔の変更：
  クラッシュ復旧やプロトコル整合性に関わるため今回の変更対象外。
- 旧バージョンとの長時間WAN実機試験、およびモデル品質の再評価。

## テスト

`python -m pytest -q tests/test_v148_training_efficiency.py`

`node tests/test_v148_gui_metrics.js`

`node tests/test_v143_model_sort.js`

モデル更新の数値・ジャーナル・プロトコルに互換性のある変更のみです。
特に半精度や特殊モジュールは高速経路へ入らず、従来方式を維持します。
