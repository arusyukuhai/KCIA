# KCIA v151.7 — Trajectory worker boundaries

v151.6を基準とした静的監査。KCP82/KTR82の形式、署名対象、Journalスキーマを変更しない。

- ローカルのbehavior checkpoint digest、ページの署名・検証、rolloutの署名・検証をCPUワーカーへ移す。ページは逐次処理し、既存のspeculative fanout制限を維持する。Journalの既存append_asyncで書き込み、索引は所有スレッドで更新。
- Criticの状態退避・シリアライズ、受信rolloutのbehavior再現とCritic更新、失敗時のテンソル復元はadapter.lockを取得するmodel_taskへ。受信ページの読み込みはget_async、署名検証と結合digestはCPUワーカーへ。
- 呼び出し側がCritic→Inboundの非同期フェンスを所有。各処理の完了までキャンセルを遅延し、receiptと状態のSQLiteトランザクションを保つ。復元失敗時はOptimizerを隔離。
- PPOの参照一致率とtoken_match報酬で同じ計算を再利用する。GRPOアルゴリズムとHF Reward Modelは変更しない。

制約: SQLiteの索引更新と最終Critic BLOB保存は同期のまま。KCP82のページ数、fsync回数、モデル計算量は削減しない。ワーカー実行中のフェンス保持による待機、スレッド切替負荷、GIL競合、追加メモリが生じ得る。ローカルrolloutとreceipt間の既存のクラッシュ境界は変更しない。同期APIは互換性のため維持。学習・推論・pytest・WAN試験は未実施。
