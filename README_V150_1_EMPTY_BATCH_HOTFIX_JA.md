# KCIA v150.1 — WAN学習・空バッチ停止ホットフィックス

これは v150 を基にしたローカル修正版です。学習プロトコル、署名、LoHA、既存ルームのマニフェスト／ジャーナル形式は変更しません。

## 修正内容

- `patchlib/hf_datasets.py`: Hugging Face PT/MLMストリーミング入力の空文字・空白のみの行をスキップします。causal LMでは、全サンプルが系列長2未満のバッチを再取得します。連続16バッチが不適切、または多数の空行が連続する場合は明確な例外で終了し、無限ループを防ぎます。
- `patchlib/model_contract_v64.py`: `input_ids` / `inputs_embeds` / `tokens` / `idx` のバッチ・系列次元がゼロの場合、ModelContractErrorでモデルのforward前に検出します。ファイルからの事前計算バッチにも適用します。
- `patchlib/local_training_v110.py`: 全教師信号が`-100`、または長さ1以下のcausal LMバッチに対して、NaN lossや意味のない更新を防ぎます。
- `scripts/wan_preflight.py`: ColabとMacの起動前診断に`psutil`を追加しました。v150の`requirements-patches.txt`には既に`psutil`が含まれるため依存ファイルの変更はありません。
- `tests/test_v151_empty_training_batches.py`: 空行、極短文章、空テンソル、all-ignored labels、欠落psutilの回帰テストを追加しました。

## 実行・再開の前に

1. GUIを閉じ、前の学習ワーカーが終了したことを確認。旧コードを実行中のプロセスに上書きしない。
2. 現在の`events.sqlite3`と`-wal`/`-shm`を含む状態ディレクトリ、Genesis、`.pem`署名鍵、ルームマニフェスト、optimizer working stateを保護する。**削除・初期化禁止**。
3. Mac側の**GUIを起動するのと同じPython**で `python -m pip install -r requirements-patches.txt -r requirements-gui.txt`。
4. `python scripts/wan_preflight.py --role mac --require-deps` の`missing`が空であることを確認。
5. 既存ルーム、同じ鍵、同じジャーナルを指定して再開し、`elastic restored unfinished local block`、署名付き履歴の復元、受信・送信イベントを確認。Colabも本修正版に揃えることを推奨。
6. GUIは `python kcia.py --gui-safe` または `python kcia.py` で起動する。

## ソースに差分だけ適用する場合

既存v150ソースのディレクトリで、別途提供する `.patch` に対し `patch --dry-run -p1 < KCIA_v150_1_from_v150.patch`、問題なければ `patch -p1 < KCIA_v150_1_from_v150.patch` と実行してください。手元に未コミット変更がある場合は事前にバックアップまたはGitで差分確認してください。

## テスト

```bash
PYTHONPATH=.:tests python -m pytest -q tests/test_v151_empty_training_batches.py tests/test_training_compat_v84.py tests/test_hf_datasets.py tests/test_reconnect_sampling.py tests/test_model_contract_v64.py
```

Mac/Colabとの実際のWAN接続や長時間学習は、この環境では未実施です。空バッチ経路以外の原因（カスタムデータ等）が疑われる場合は、発生直前のデータソース・トークン化長ログを調べてください。
