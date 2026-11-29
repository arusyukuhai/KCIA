# KCIA v150.63 — 帯域適応型 Gossip

## 概要

v150.62の署名付きイベント、SQLite Journal、Frontier/NEED、Live Evalを維持。
既存の接続別AIMD (SCTP bufferedAmount/送信待ちによる調整) に、Trainer内の全ElasticNodeで共有するFIFO帯域予算を追加。
接続ごとのペーサと共通予算は並行に待機し、遅い方に合わせて送信する。
共有予算は実際に符号化されたペイロードを最大約256 KiBのバーストごとに計上する。
厳密な瞬間帯域上限ではなく、各接続の先行バースト、SCTP/DTLS/TURN/IP、制御フレーム、再送等のオーバーヘッドが別途存在する。

- `patchlib/adaptive_gossip.py`: 共通予算、接続ペーサ、キューのバイト予算、冗長pushの抑制。
- `patchlib/elasticnet.py`: 全近傍の共有予算、混雑時のshortcut抑制、NEEDを既存の優先方式で処理、認証済みの小型liveness/repair制御に64 KiBの余裕、診断ログ。
- `patchlib/aggregate_wire.py`: 巨大な結合バッファを作成する前にサイズ上限を確認。

署名、イベントID、学習アルゴリズム、Epoch認証は変更しない。Pushを見送っても永続化済みイベントは削除せず、Frontier/NEEDまたは従来のInventoryで修復する。通信が学習生成量に追いつかない場合は同期遅延・Journal肥大化が起こり得る。
制御フレームの余裕は同一の順序付きSCTP上でのキュー投入を助けるもの。すでに送信したデータを追い越す機能ではない。

## 設定 (環境変数、Trainerプロセスごと)

| 変数 | 既定値 | 意味 |
| --- | --- | --- |
| `KCIA_GOSSIP_TOTAL_MIB` | 32 | 全近傍への署名付きpatchペイロード送信合計の目標上限 (0.25–256 MiB/s) |
| `KCIA_GOSSIP_QUEUE_MIB` | 128 | 接続ごとの待機キューのソフトバイト上限 (16–1024 MiB)、最大3件。空のキューには既存イベント上限内の大きな1件を許可 |
| `KCIA_PATCH_RATE_MIB` | auto | 接続ごとの既存AIMD、数値を指定すると固定値 |
| `KCIA_BULK_RATE_MAX_MIB` | 未設定ならpatchは64 | 既存の接続別最大レート |
| `KCIA_PATCH_WINDOW_KIB` | 2048 | SCTP送信バッファの既存ウィンドウ |

例: Trainer全体を4 MiB/s (約33.6 Mbps) に制限して起動する。

```bash
KCIA_GOSSIP_TOTAL_MIB=4 python kcia.py
```

TURN 1 Gbpsを複数Trainerで共有するときは、運用者が各Trainerへの割当量を設定する。例えば同時20台・全通信が同一TURNを通ると仮定して4 MiB/sずつなら、patchペイロードの片方向合計は約671 Mbps。残りは他の通信や余裕に割り当てる。実際のTURNのイン/アウト、再送、同時接続数、他のトラフィックを計測して調整すること。

重要: この上限は**1 Trainerの通常のpatch送信のみ**に適用。TURN経由/直接接続を区別しない。Snapshot、Genesis archive、Epoch carrier等の別経路、他のTrainer・プロセス、受信方向、実ネットワーク上の再送は共有上限に含まれない。TURN全体を自動制御する機能ではない。既存のWAN cost bandit/cadenceは変更していない。

## ログ

- `KCIA ADAPTIVE GOSSIP total_mib_s=... queue_mib=...`: 起動時の設定。
- `PATCH TX ... paced_mib_s=... observed_mib_s=...`: 既存の接続別ペーサと送信所要時間ベースの値。受信側ACKによる実測ではない。
- `gossip_queue_mib`: 全リンクの待機ペイロードの論理合計 (共有bytesの二重計上あり、処理中のイベントやSCTP等の別メモリは含まない)。
- `gossip_deferred`: 現在のノードにおける見送りpush数。
- `gossip_waiters`: 共通予算の待機中の接続数 (処理中含む)。
- `gossip_charged_mib`: Trainer起動以降に共通ペーサに計上したペイロード量。リモート受信量ではない。

## 検証

Linux CPU環境: 新規8件、既存79件、合計87件成功 (模擬SCTP、実SQLite、既存Live Eval等)。aiortcは環境に未導入のため実WAN、Mac/MPS、1 Gbps TURN・多数ピアによる実測は未実施。通常の学習停止を完全に防げる保証はない。

```bash
PYTHONPATH=. pytest -q tests/test_v15063_adaptive_gossip.py tests/test_v15018_async_gossip_turbo.py tests/test_v146_transport_efficiency.py tests/test_v147_transport_hotpath.py tests/test_frontier_gossip_repair.py tests/test_swarm_gossip_fairness.py tests/test_cold_join_guard.py tests/test_cross_origin_aggregate_v19.py tests/test_live_eval.py tests/test_v15062_live_eval_cache.py
```
