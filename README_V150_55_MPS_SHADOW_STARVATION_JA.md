# KCIA v150.55 — Qwen 0.8B のEpoch prewarmによるMPS OOM・16トークン数値待機を防ぐ

## 2026-11-24 20:19までの実ログで観測したこと

- 20:06頃まで `grad_accum=1`で学習が成功し、`elastic local event=17` を保存。損失は有限であり、その時点までは単純なハードウェア不足による全面停止ではありませんでした。
- 20:06以降、追加のモデルロード（`LOCAL LoHA PHYSICAL RANK...`と `adapter:`）に続いてMPS OOMが生じ、確かに成功していた57トークンのコンテキストが42→31→23→17→16へ縮小されました。これらはEpoch shadowモデル事前展開と競合した可能性が高く、直接の因果関係を実機プロファイラで検証したわけではありません。
- 20:07の`KCIA EPOCH SHADOW RELEASED candidates=1`の後でもコンテキストが16に固定され、Qwenの勾配NaN/Inf、5連続再試行が発生。20:19まで署名更新は17件のままでした。RTCだけは動いています。
- 20:07の`carry event exceeds configured byte cap`はv150.54ソースの`uncovered carry event exceeds configured byte cap`と文言が一致していません。**本当にv150.54を実行したかは確認できません**。旧版実行や異なるソースツリーの混在を疑い、検証用のバージョン記録を追加しました。

## 変更点

1. **動的MPS Epoch shadow予算:** `mps_prewarm_guard_v15052.py` が、単なる空き1GiBではなく `現行Torch MPS割当 + 1024MiB` を追加モデルに必要な予約量として要求します。例: `現行1619MiB / ヘッドルーム約1940MiB` では、必要約2643MiBを満たさないためprewarmを延期。アクティブなOOM保留、数値異常保留中もprewarmを延期。CPU/CUDAの判定は従来どおり。
2. **OOM時の文脈長回復:** `MpsPTGradientReplay`が「このActorのforward/backwardが完了した実績のあるコンテキスト長」を保持します。OOM保留から復帰したとき十分なMetalの空き（**少なくとも1024MiB**）が戻った場合、無条件に初期1024へ戻すのではなく、直近成功したコンテキストに戻します。16トークンへの恒久的な縮小を防ぎ、数値異常の悪循環を減らします。
3. **中途失敗したshadowのキャッシュ解放:** `build_epoch_shadow`が準備済み世代を登録するよりも前に失敗した場合（`candidates=0`）にも、完了タスクの参照を解放し、専用MPS worker上でPython GCとMetal cache解放を試みます。現在のActor、署名付きジャーナル、認証済みCheckpointは削除しません。
4. **実行版の記録:** 学習ワーカー起動時、`KCIA RUNTIME PROVENANCE release=150.55 integrity=matched source=...`と4つのコードハッシュを出します。これで「新しいZIPを持っているだけで、実際の`~/Documents/GitHub/Fedpara`は古い」という状況を検出できます。ソースがパッチや手編集で違う場合は`mixed-or-modified`と表示します（セキュリティ証明書ではありません）。

## インストール・版確認

1. KCIAのGUI、EVAL、トレーナーを**すべて終了**。`~/Documents/GitHub/Fedpara`に現行コードのバックアップを保存。
2. ダウンロードした**v150.55完全版ZIPを、実際にGUIが起動している `~/Documents/GitHub/Fedpara` のコードへ展開**（パッチ適用でも可）。ルーム・署名済みイベント・Fast Resumeのユーザーデータはそのまま残す。
3. 該当コードのディレクトリから、起動前に以下を実行。

```bash
cd ~/Documents/GitHub/Fedpara
python -c 'from patchlib.release_provenance_v15055 import emit_runtime_source_status; emit_runtime_source_status()'
```

必ず `release=150.55 integrity=matched source=/Users/.../Fedpara/patchlib` を確認してください。`ModuleNotFoundError` は旧ソース、`mixed-or-modified` は混在または改変です。

4. GUIで同じルームを再開し、学習ワーカーの最初の`KCIA RUNTIME PROVENANCE`が同じであることを確認。
5. `elastic local event=18`以降が出るか、`effective_context`が16に固定されないか、`epoch`が認証済み切替へ進むかを確認。

## 制限・安全性

- **実機Mac MPSの長時間連続学習は未検証です。** 今回の動的予約はモデルの正確なピークメモリを数学的に証明するものではありません。Qwen自体のMetalメモリが足りなければ既存の安全保留は継続します。
- 低メモリ端末では二重モデルを作れないため、**認証済みEpochへの自動切替が長時間延期される可能性**があります。今後はGPUに二重展開しない「CPU shadow / 安全な単一モデルstep-boundary swap」の設計が必要です。この修正だけでCarry/Epochの停止を完全解決したわけではありません。
- MPSの一時OOMが収束していてもコンテキストを戻せば再びOOMになる場合は、また従来の保留・再試行へ戻ります。学習品質や性能は保証されません。
- ディスク空き容量の不足、`wss://signal.kcia.tech/ws`の1011 keepalive timeout、実際の未反映Carry上限超過は別問題です。署名済みデータを削除しません。
- 今回のソースはオフラインテストで、再生した容量数値・トークン長・版混在判定、既存Epoch/GUI/Carry/Shardを含む**Python回帰240件**に成功しています。WAN実通信E2Eも未検証です。
