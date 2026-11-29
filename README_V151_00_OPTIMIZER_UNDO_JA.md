# KCIA v151.0 — Optimizer mutation audit

- 標準AdamWの更新対象重みと既存モーメント・stepをCPUに最大8 MiB退避。KCIA_ADAMW_UNDO_MIB=0で無効、最大64 MiB。予算超過・非対応optimizer・登録済みhook等では従来のfail-closed。
- 失敗時は既存テンソルへコピーし、遅延生成されたstateを除去。復元できても失敗フラグは維持し、署名・保存・再試行を禁止。勾配/RNG/外部hook/Journalのロールバックではない。GPU同期とCPUコピーによる性能影響は未測定。
- 単体DiskAdamWは最初の未flush更新前にdirtyマーカーを同期保存。正常flush後のみ解除。旧版で生じた不整合やモデル出力との原子的保存、複数プロセスの同時使用は保証しない。LiveDiskAdamWは従来の使い捨てscratchと検証済みsnapshotによる回復を維持。
- working/paired/trajectory復元の部分失敗はOptimizerを隔離。旧FedAvg経路も共通の勾配蓄積境界を使用。
- 学習・推論・pytest未実施。回帰テストは後日実行用。
