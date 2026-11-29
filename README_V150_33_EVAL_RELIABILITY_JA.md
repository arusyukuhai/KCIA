# KCIA v150.33 — EVAL のメモリ競合・断続的エラー対策

ベース: v150.32。P2P通信プロトコル、既存チェックポイント／署名付きジャーナル／Genesis のフォーマットは変更していません。

## なぜ修正したか

既存の v150.32 では、Macで MPS 学習を継続中にも EVAL の新規プロセスが独立に MPS を選ぶ設計でした。Apple Silicon の共有メモリで、訓練ワーカーのMPS上限とEVALの独立したモデル読込／生成が競合し、推論中に OOM が起こり得ます。また、一度発生した MPS/CUDA OOM を CPU で再試行する処理がなく、即時エラーで終了していました。

今回報告された EVAL エラーの原文はまだ提供されていません。以前の長時間学習ログに EVAL 保存完了行はありますが、今回の推論エラー原因が GPU OOM と確定したわけではありません。

## 変更点

1. **Macの学習中は CPU EVAL を既定にする**：`WebviewController.evaluate` が、訓練ワーカー稼働中は既定で `device_preference=cpu` をEVALワーカーに渡します（auto/fp32/fp16/bf16指定時）。fp16/bf16の明示指定は CPU 対応を優先して fp32 に変換します。学習を停止すると、通常の auto GPU 選択に戻ります。量子化モード（int8/fp4/nf4/torchao-int4）にはこの強制変換を適用せず、従来の対応デバイス検証を維持します。
2. **GPU OOM は1回だけ CPU で再試行**：MPS/CUDA `out of memory` を EVAL ワーカーのエラー応答から確認した場合のみ、元ワーカー終了後、新しい入力ファイルで独立した CPU/FP32 ワーカーを起動します。二重起動・無限再試行・別モデルへの無断切替はありません。チェックポイントは新しいワーカーでも再度検証されます。
3. **CPU隔離をモデル読込まで貫徹**：直接復元、Hugging Face Base、safetensorsストリーム復元のすべてで、CPU指定があればCUDA/MPSの自動配置をしないように変更しました。
4. **UIのエラー復帰**：GPU OOMによるCPU再試行は `RETRY CPU` と表示。成功時は実行デバイスを表示。保存待機中のモデル切り替えや、保存要求の状態が失われるケースでは、無限 `SAVING` ではなく明示的なエラーを表示します。
5. **診断**：ワーカーログに `KCIA EVAL DEVICE: ... precision=...` を残します。具体的なエラーメッセージも従来どおり EVAL に表示されます。

## 検証

- 関連 Python 回帰テスト48件成功（新規4件を含む）。
- 新規テスト: 稼働中Mac学習からのCPU選択、MPS OOM時の1回限りの新プロセス再試行、チェックポイント不正時に再試行しない安全性、CPU device_mapの固定。
- `node --check web/desktop_webview.js` 成功。
- v150.32の既存テスト `test_kcia_v35_eval_errors.py` に `transformers.AutoConfig` 不在のモック起因の失敗が4件あり、修正前v150.32でも再現しました。今回の変更による退行とは区別しています。
- Apple MPS実機のEVAL実行・長時間試験は未実施です。

## なお残るエラーと診断

- CPU推論はMPSより遅く、RAMが少ない端末で巨大モデルを推論するとCPU側のメモリ不足になり得ます。必要なら学習を停止してから推論してください。
- 保存先ディスク不足／シャード破損／Genesis fingerprint不一致／HFモデル依存関係の問題などは、GPUの再試行では直りません。元のエラーを表示し、検証に失敗した重みを勝手に使用しません。
- 詳細を確認する場合：

```bash
python scripts/diagnose_eval.py --room '<ROOM_ID>'
python scripts/diagnose_eval.py --room '<ROOM_ID>' --verify-sha
```

EVALタブ内のエラー全文、TRAININGログの `EVAL SNAPSHOT ERROR:`、または `.kcia-gui/evals/` 内の該当 `.log` があれば、GPU以外の問題も具体的に特定できます。秘密鍵や重みファイルは送らないでください。

## MacでGPUとEVALをあえて同時利用する場合

Macの十分なメモリがある環境で従来の MPS 同時使用に戻したいときだけ、`KCIA_EVAL_SHARED_MPS=1` を設定してGUIを起動してください。既定では使用しないことを推奨します。
