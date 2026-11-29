# KCIA v150.18 — 非同期LoHA Gossip高速化

## 実機ログから確認した出発点

v150.17のMac↔Colab WANログには `state=training`, `steps=511`, `emitted=15`, `inbound_applied=20`, `membership_count=2`, `channels=1` が出た。認証済み・永続化済みの非同期学習更新は実際に適用された。一方、11:21:57頃にDataChannelが閉じ、11:22:09頃に再接続しており、切断の直接原因はColab側ログだけでは不明。

## v150.18の変更

- **LoHA学習更新のSCTP送信ホットパス** (`patchlib/p2p.py`): `16KiB` フレームごとの細かなペーシング待機を **256KiB単位**にまとめた。SCTPフレーム形式、Ed25519署名、SHA-256、圧縮ネゴシエーション、イベント順序は変更しない。
- **より深い通常パッチ用SCTPウィンドウ**: 旧256KiBから **2MiB（既定）**。`KCIA_PATCH_WINDOW_KIB=256..8192` で調整可能。送信キューはウィンドウ＋最大1フレーム以内に抑え、輻輳したら待つ。フルスナップショットのウィンドウ設定は独立で従来通り。
- **通常学習Gossipの自動送信レート** (`patchlib/elasticnet.py`): v150.17の初期1MiB/s・上限16MiB/sから、既定の初期 **16MiB/s**・上限 **64MiB/s** へ変更。`KCIA_PATCH_RATE_MIB=auto` を既定とし、接続の送信バッファが詰まればAIMDが減速する。上限は既存の `KCIA_BULK_RATE_MAX_MIB` で上書きできる。送信目標は実回線の速度保証ではない。
- **イベントループへの協調的な譲り**: 16フレーム（最大256KiB）ごとに `asyncio.sleep(0)` でICE/DTLSタイマーや別ピアの制御処理を進める。スナップショットが送信中になると、通常パッチは **各16KiBフレーム境界** で割り込まれる。既存のセキュアなanti-entropy再要求・イベントジャーナルを維持。
- **受信済み学習更新の重複判定** (`patchlib/async_ingest.py`): 1MiB以上のSHA-256キャッシュキー計算をワーカースレッドへ移した。署名チェックを省略せず、モデルへの適用は引き続き唯一の逐次コミットロック下で実施するため、FedSum/署名順序・重複排除・クラッシュ復帰の契約を変更しない。
- ログ: 接続ごとに `PATCH BULK peer=... initial_mib_s=... max_mib_s=... window_kib=... burst_kib=...` を表示。通常パッチの実効速度は既存の `PATCH TX ... observed_mib_s` を確認すること。

## ローカル比較（WAN実測ではない）

6MiB+450,000バイトの同一ランダムバイト列を `BulkPacer(128)` / 未圧縮 / 送信バッファが常に空の **模擬DataChannel** に4回送信。データ生成と事前SHAは計測外。

| 版 | 中央値経過秒数 | 模擬送出レート |
|---|---:|---:|
| v150.17 | 0.4519 s | 14.2 MiB/s |
| v150.18 | 0.0557 s | 115.4 MiB/s |

アプリ送信スケジューリングの比較であり、Macの上り回線、TURN/SCTP、MacとColabのCPU負荷、パッチ圧縮・署名検証、通信混雑の実測速度ではない。実際の通信が8倍になると約束するものではない。

## 検証

- 回帰テスト: 署名フレーム/同一SHA/圧縮・非圧縮/中断・再開/低速SCTP逆圧/NEED優先/送信ウィンドウ検証/大容量受信SHAを含む新規テストと既存のGenesis/Cold-Join/Shard/aiortc/P2P関連テストを実行。
- `tests/test_swarm_16_demand_recovery.py::test_requested_events_are_served_before_broadcast_with_fairness` は **v150.17でも失敗する古いテストダブル**。`fake_transmit` が既に従来から存在する `pacer=` 引数を受け取らない。v150.18でこれを修正せず、同じNEED公平性を現在の `transmit` APIに対応した新規テストで確認した。
- 実機WAN全経路（Colab↔Macの再接続原因や実効スループット）は未検証。

## 導入

Mac側の学習ワーカーを停止してバックアップ後、v150.17に差分パッチを適用する。Colabはv150.17とワイヤ互換だが、**両方を更新したほうが、送信する側でそれぞれパッチ高速化が働く**。既存の `/content/kcia_v1509` とMacの署名鍵・Genesis・学習ジャーナルを削除しない。

```bash
cd ~/Documents/GitHub/Fedpara
patch --dry-run -p1 < ~/Downloads/KCIA_v150_18_from_v150_17.patch
patch -p1 < ~/Downloads/KCIA_v150_18_from_v150_17.patch
python kcia.py --gui-safe
```

環境変数は**ワーカー起動前**に設定する。高速回線でも実験的な過大バッファにしないよう、既定は2MiB。シグナリングの頻繁な退出やRTC切断が残る場合、これらの速度設定ではなく双方の `WebRTC link failure` / `SCTP DataChannel closed` の前後を照合して原因調査を行う。

模擬送信ベンチはプロジェクト直下で `PYTHONPATH=. python scripts/bench_patch_transport.py` として実行できる。
