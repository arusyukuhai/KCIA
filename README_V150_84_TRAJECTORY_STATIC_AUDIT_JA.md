# KCIA v150.84 — Critic / Trajectory 静的監査

- Trajectory NEED の 256 件範囲制限違反を修正。Critic と共通の最初の欠番検索を使用し、最大64件の窓だけを検索する。
- 未完成の behavior checkpoint が先頭に並んでも、保留 Rollout の検索カーソルを進める。受領済みの印を付けずに後で再確認する。
- ローカル checkpoint 全体の SHA-256 を一度だけ計算し、各ページの署名に再利用。各ページ自身の SHA-256 と署名は維持する。
- Trainer の投機的 fanout は新規ページ2件＋Rolloutまで。全ページは従来どおり Journal に保存し、残りは NEED で取得する。直接 local() を呼ぶ既存コードの既定値は維持。
- checkpoint 組み立てを BytesIO に変更。ページリストと結合後の全体の同時保持を避け、各ページの署名、index、origin、seq、epoch、サイズと全体 digest を確認する。
- 既知の checkpoint commitment と矛盾するページは Journal 追記前に拒否。先に届いた悪意ある署名済みページ自体を識別できるわけではない。
- Critic / Trajectory NEED の全入力を先に検証し、重複IDを除去。サイズを調べ、共有修復予算を確保してから worker で読み込む。キャンセル時にも worker 終了まで予約を維持。送信は従来の通常キューであり、独立した修復送信優先権までは実装していない。
- Critic の不変 CPU baseline の二重 clone を廃止。Trajectory 初期化の失敗時の Journal close、巨大整数入力の検査、AdamW step の整数性と二次モーメントの非負検査を追加。

通信形式・署名形式・DBスキーマを変更していない。全ページを永続化する I/O コストや replay のモデル計算は残る。欠番検索の COUNT は依然として長い prefix で走査が必要。実機学習・推論・WAN・pytest は実施せず、構文と配布物の静的整合性のみ確認する。新規回帰テストは未実行。
