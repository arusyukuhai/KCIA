# KCIA v150.72 — Epoch / Checkpoint 静的監査

v150.71からの差分。学習・推論・WAN・pytestの実行は後日まとめて行う方針。

- `elasticnet.py`: seal_if_needed の戻り値を明示的な真偽値に統一。ディスク不足で署名済みイベントの保存が完了しない場合、通常Checkpoint、Snapshot送信、保存型Eval、認証済みEpoch切替、終了時の確定済み重み・Optimizer保存に進まない。未署名のローカル更新が永続化できる保証はない。既存の確定済みデータを保護する。署名済み履歴は削除しない。
- 通常Checkpointの重み書き出しとイベント履歴取得を同一の受信commit lockで保護。イベント一覧はrowid順の単一カーソルで走査し、繰り返しOFFSETによる走査をなくす。保存型Evalも同じロックで世代番号と重みを一致させる。大きな保存時には受信更新の適用が遅延するトレードオフがある。
- Snapshotインストール時に同じ非再入可能lockを取り直す経路を排除し、事前sealを要求。旧Optimizerを閉じる前に保存処理をdrainし、TrainerStepRouterの同一世代Optimizer参照も更新。旧参照でのEpoch切替を防止。
- 未公開Epochの準備失敗・正常終了時に未使用Optimizer、Journal、carry archiveを閉じる。既存ファイルは削除しない。
- `localprogress.py` / `paired_checkpoint_v75.py`: optional保存で明示的なDiskPressureErrorが発生しても次回のcheckで学習全体を異常終了させない。paired保存は容量事前検査を追加。未知のI/Oエラーやfsync失敗は握り潰さない。

## 検証境界

新規回帰テスト3件を作成（未実行）。変更PythonのAST構文、差分適用、ZIP、現行ソースハッシュのみ確認。既存テスト失敗は未解消。実際の停止・復元・MPS・WAN・性能改善は未検証。Journalのスキーマ、署名形式、通信フォーマット、ルームポリシーは変更なし。
