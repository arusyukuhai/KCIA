# KCIA v151.5 — SQLite/Journal静的監査

- 3秒間隔のWAL保守をActor、Critic、Trajectory、Carryの現行Journalに適用。32 MiB以上でPASSIVE、128 MiB以上かつ全フレーム回収可能だった場合のみTRUNCATEを試みる。既存閾値を踏襲。これは容量の強制上限ではない。
- WAL保守とEpoch公開の排他、キャンセル後のワーカー完了待機、SQLiteエラー時の次回再試行。保守接続をmode=rwにし、消失したDBを再作成しない。
- 欠落探索に最大256 originの連続prefixキャッシュを導入。既存のschema/mutation witnessで無効化、未コミット状態はキャッシュしない。初回や大きな欠落修復時には依然として範囲COUNTが必要。
- 旧inline BLOB移行をrowid範囲走査に変更。同期設定、署名、イベント形式、SQLiteスキーマは変更なし。
- Journalワーカーの接続設定失敗時に接続を閉じる。非同期読み書きは共通の8スロットを使用し、キャンセルでワーカー実行中にスロットを返却しない。

回帰テスト5件を追加。学習・推論・pytest・WANベンチマークは未実行。WAL保守中のEpoch公開は待機し、読み込み・書き込みが共通キューで競合する可能性がある。長時間リーダーが存在する場合のWAL肥大化を完全には防がない。
