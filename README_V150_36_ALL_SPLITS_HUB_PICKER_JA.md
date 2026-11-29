# KCIA v150.36 — 全Split既定・Split選択UIとHub API互換性修正

ベース: v150.35。Qwenの「train（未確認）しか出ない」問題を修正します。

## 原因

Hugging Face Hub APIの `HfApi.list_dataset_parquet_files()` は、環境によって `revision=` を受け付けません（huggingface_hub 1.16.1 では不可）。従来のコードは `revision=...` を付けて呼び、一部の画面では例外を握りつぶして候補を空にしていました。旧UIは候補が空だと `train (未確認)` の単一optionしか表示しませんでした。

## 対処

- `dataset_variants()`：`revision` を受け付ける版では従来の引数を使用。非対応版では、指定したコミットとHubのHEADが一致する場合に限り、リビジョンなしのParquetメタデータへフォールバックします。**古い固定コミットに最新HEADのSplitを混同しない**ため、一致しなければ候補なしとします。取得失敗時にはUIの注意文へ理由を表示します。
- `NEW MODEL` / `DATASETS` / `SFT` / `PPO`：`__all__`（**「すべてのSplit（既定）」**）を常に候補に表示します。Hub候補が得られれば、個別のSplitも表示します。PTでは手入力欄も追加しました。誤った `train（未確認）` への固定はしません。
- 新規作成のPT既定ソースは `__all__`、SFT/PPOも新規設定は同値です。**既存ルームに保存された単一Split指定は変更しません。**
- 学習側の `rows_from_room()` / `HFRowCycle()` は `__all__` をHubへSplit名として渡さず、`load_dataset(..., split=None, streaming=True)` で得た遅延IterableDatasetDictから全Splitを取得します。Splitごとのストリームを維持し、少量の状態とバッファだけで選択します。全Splitを一括ダウンロードしません。
- Split間は均等確率で選択します。これはサンプル数比例ではありません（小さなSplitが相対的に多くなる可能性あり）。データセット間の既存weightとは独立します。
- 空Splitはスキップし、全Split空なら明確なエラーです。現在の安全な4096byteメモリ上限ではなく、Split数が1024を超えるケースでは、上限を通知して個別指定を促します。

## 操作

NEW MODEL → PTデータセット → Hub候補/Config・Splitを調べる → 「すべてのSplit（既定）」か実在するSplitを選択 → 追加する → 新規モデル作成。以前の署名済みルームを変更することはできません。Qwenで旧 `train` を固定していたルームは新規ルームが必要です。

**重要:** 「全Split」には `validation` や `test` が存在する場合、それらも含まれます。厳密な汎化性能を測るなら、そのデータを学習に混ぜず、train系列のSplitを明示してください。全Splitモードのルームに参加する学習ピアはv150.36以降を使用する必要があります（旧ピアは `__all__` を正しく解釈できません）。

Hubがオフラインだったり候補が出ない場合でも全Splitは選択できます。ただしメタデータ照合でネットワークエラーが発生すれば、学習起動前チェックが安全のため失敗する場合があります。データセットのConfigが複数ある場合はConfigを明示してください。

## 検証

`PYTHONPATH=. pytest -q tests/test_v15036_all_splits.py tests/test_hf_datasets.py tests/test_hf_mixed_datasets_v68.py tests/test_v15034_qwen_preflight.py tests/test_v15035_rank_cadence_css_split.py` などで検証。`node tests/test_v15036_all_split_ui.js`、`node tests/test_v15035_split_dropdown.js` 等を実施。実HubのQwenデータ読み込み・Mac MPS長時間訓練は未検証です。
