# KCIA v150 — 新規モデルのArchitecture既定化

## 標準動作

- GUIの **NEW MODEL** は `Architecture · Qwen/Mamba/MoE` を初期選択します。以前のルームを開いてから新規作成へ戻っても、新規ルームはArchitectureを初期選択します。
- GUIの新規保存APIは `adapter_scope` が未指定でも `target_scope=architecture` をルームマニフェストに明示的に固定します。
- `train-live` / `train-elastic` の**新規**room-onlyセッションは `--target-scope` を省略すると `architecture` を使用します。
- `training-preflight` / `architecture-probe` も新規ルームと同じ既定ポリシーを検査します。
- モデルの通常の2D線形層・Embeddingなどは従来の`auto`選択に従いつつ、認識できたMambaのSSM・Conv1DとQwen系packed MoEを拡張して対象にします。

## 既存ルームとの互換性

- 過去のルームをJOINすると、そのルームの**署名付きマニフェスト**が最優先されます。
- `adapter.target_scope`がない過去のマニフェストは、以前の`auto`方式と解釈します。
- マニフェストに`architecture`と固定されている新ルームのみ新方式で読み込みます。
- CLIでマニフェストと異なる`--target-scope`を明示した場合、モデルを構築する前にエラーを出します。
- 同じルームでアダプターの種類・レイアウトを変更せず、新方式を使うには**新しいルーム**を作成してください。

## 実モデルは事前検証が必要

構造対応は名前・形状に基づく対象選択であり、Transformersの全バージョン、すべてのQwen/Mamba派生モデルでForward/Backwardとチェックポイントを保証するものではありません。
特に外部カスタムカーネル、量子化バックエンド、remote-code依存、特殊なparameter sharing、Triton拡張等は、別途実モデル検証が必要です。

対応状況の概要はCLIの`ADAPTER ARCHITECTURE COVERAGE`に表示され、`certified: false` は未認証を意味します。

モデルに適した代表的なsafetensors入力バッチを用意して、以下のように確認します。

```bash
python -m patchlib.cli architecture-probe --model org/model --revision <pinned-revision> --probe-batch ./sample_batch.safetensors --kind loha --rank 8
```

旧ルームの検証は`--target-scope auto`で明示してください。

## ローカル検証

人工的なMamba / Qwen packed-MoEモデルによる対象選択、Forward/Backward、更新のエクスポート・再適用・ルームID互換性チェックを実施しました。実物の大規模HFモデルとMac/Colab相互運用は未検証です。
