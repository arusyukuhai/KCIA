# KCIA v150.32 — 実際の文脈長の可視化・AdamWモーメント継続

基準版: **v150.31**。`roneneldan/TinyStories-33M` のログでコンテキスト長の値は出力されていなかったため、過去セッションで**正確に2048が指定されたかはログ単体から検証できません**。GUI自動計画と学習コードを追って確認した内容は以下のとおりです。

## 2048という表示の意味

- GUIの `trainAutoContext` は `auto_policy.estimate_training_policy()` が計算する **最大トークン数（上限）** を表示していた。モデルメタデータが2048、RAM見積もりも足りれば2048が選ばれる。固定で128にするコードではない。
- `web/desktop_webview.js` の `trainingOptions()` は `plan.max_length` を引き渡し、`webview_lifecycle_v110.py` → `gui.py` → `--max-length` でトレーナーに届ける。
- `hf_datasets.batches_from_room()` は `padding=True,truncation=True,max_length=args.max_length`。つまり**短いテキストは短いまま**、長いテキストは最大2048に切られる。2048に足りないサンプルを自動結合して2048にする packing は現在実装していない。
- v150.31 の MPS OOM リカバリーは `args.max_length` をその場で減らす。そのため、GUIの初期計画の2048に対して、実効文脈長が途中から2048未満に低下していることがあり得た。

## 改修

1. トレーナー起動時に `KCIA CONTEXT configured_max_tokens=... effective_max_tokens=...` を記録。最初の学習バッチで `KCIA CONTEXT FIRST BATCH ... batch_tokens=... valid_tokens=...` も記録。
2. 履歴テレメトリーに `context_configured_tokens`（起動時上限）、`context_effective_tokens`（OOM後の変更を含む現行上限）、`context_batch_tokens`（直近の `input_ids` の系列長）、`context_valid_tokens`（マスク上の有効トークン総数）を記録。バッチの内容自体は記録・共有しない。
3. GUIのTRAININGの文脈長表示を、停止時は `2048 tokens (maximum)`、実行中は `上限 2048 → 実行 2048 · batch 143 tokens` のように区別。異なるモデルのグラフは混ぜない。
4. MPS OOMからの勾配再計算が成功した直後、バッチ長のテレメトリーも復旧後の値に変更。
5. 通常の**ReLoRA署名イベント後のAdamW再生成を廃止**。因子は従来の署名済みスケジュールどおり初期化しつつ、optimizerを同じオブジェクトのまま保持。`step`, `exp_avg`, `exp_avg_sq`（および存在する `max_exp_avg_sq`、他のoptimizer状態）を保持。DiskAdamWのmmapモーメントも同じインスタンスで継続。`RELORA REFRESH ... optimizer=preserved moments=preserved` と出力。

## 学習収束への注意点

- **重要**: 因子座標をリセットして古いAdamWモーメントをそのまま持ち越す方法は、厳密な座標変換ではありません。収束を改善する保証はなく、逆に最適化が不安定になる場合があります。指定に基づき、継続を優先して実装しました。より理論的に整合した方式の候補は ReLoRA自体をOFFにした対照実験（新規ルームで `reinit_every=0`）です。
- 新しいモデル／別世代への**スナップショット置換**時はパラメータ集合・基準重みが変わるため、optimizerの作り直しを維持します。単なるReLoRAイベントとは区別します。
- `working` スナップショットは任意・定期保存です。異常終了直前の未保存モーメントは完全復元されない場合があります。P2P署名履歴は変更していません。
- 現時点でpackingは未実装。今後2048トークンを有効活用するにはデータセットのパッキングが別途必要です。

## テスト

- pytest関連74件成功（収束周辺、ReLoRA、MPS OOM、モデル切替、GUI設定、履歴表示ほか）。
- Node.jsの関連GUIテスト3件成功。
- `tests/test_v15032_context_and_moments.py` に、2048上限、実バッチ計測、テレメトリー、optimizer再生成の不在を検証するテストを追加。
- `tests/test_relora_periodic_refresh.py` を更新し、`step`, `exp_avg`, `exp_avg_sq` がReLoRA後にも残り、次のAdamWステップでカウンタが進むことを確認。
- **Mac MPS実機による長時間の収束性能比較は未実施**。

## 適用方法

完全版はソースコード一式です。GUI・学習を停止した後、ソースだけを更新し、ユーザーデータやルームを消さないでください。

差分はv150.31にのみ適用：

```sh
cd ~/Documents/GitHub/Fedpara
patch --dry-run -p1 < ~/Downloads/KCIA_v150_32_from_v150_31.patch
patch -p1 < ~/Downloads/KCIA_v150_32_from_v150_31.patch
python kcia.py --gui-safe
```
