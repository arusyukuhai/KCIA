# KCIA v147 — WAN転送ホットパス最適化

v146の適応レート・可逆圧縮を維持し、イベントループ遅延、CPU計算、RAM一時領域、スナップショット作成の冗長ハッシュを削減しました。

## 変更内容

1. **受信済み署名イベントの最終コピー削減**：`FrameReceiver` の蓄積器を `bytearray` → `io.BytesIO` に変更。受信データのサイズ上限、SHA-256、署名検証、元データの完全一致は保持。`getvalue()` のCPython実装が条件に合えば追加の巨大なbytesコピーを避けられる。これは一般的なゼロコピー保証ではない。
2. **SCTP低水位イベントの待機閾値修正**：`wait_send_window` は送信窓 `WINDOW=256KiB` まで下がった時点で再開できる。以前は閾値が半分の128KiBだったため、既に送れるのに余分な通知／ポーリング待ちが起きた。
3. **圧縮不能データへの無駄なzlib呼び出しを削減**：`AdaptiveChunkEncoder` が6回連続で圧縮の利得なしと観測したら、最大15フレームを無圧縮で送信し1フレームごとではなく定期的に再試行。繰り返し領域の先頭パターンも高速に検出して即復帰。各フレームは従来と同じ `zlib-chunk-v1` フォーマットなので相互接続形式は不変。旧版受信器にもデコード可能。**データの性質によっては一部フレームを無圧縮で送り、通信バイト数が少し増える場合がある**。
4. **シャード保存時の同一データの二重ハッシュ解消**：`save_object(store, contents)` はSHA-256を1回だけ求めて、そのダイジェストで保存。旧 `put_object(store, digest, contents)` は引き続き外部ダイジェストを必ず検証する。既存のオブジェクトを再利用する場合は内容を引き続きハッシュ検証する。
5. **レート制御なしの旧送信経路も協調的にスケジュール**：ペーサーが存在しないstandalone送信・旧ファイル転送でも16フレームごとにイベントループへ処理を戻し、P2PのICEタイマーや制御フレームを飢餓させない。

## ベンチマーク

オフラインで実行できます：

```bash
python -m scripts.bench_v147_hotpath
```

同梱の `KCIA_v147_hotpath_benchmark.json` は、ローカルCPUで16MiBの模擬データを処理した**3回測定の中央値**です。例：

- 受信バッファ：v146 `bytearray` 9.75ms / 約33.8MB、v147 `BytesIO` 3.08ms / 約17.0MB。
- 圧縮不能な16MiB：v146 179ms、v147 60.6ms（wire比率は双方ほぼ100%）。
- 8MiB乱数＋8MiBゼロ：v146 95.1ms、v147 32.2ms（wire比率は約50.3%→50.4%）。

計測は通信回線、GPU、モデル勾配、分散Loss収束を含みません。Python/OS/CPUで時間が変わるため、速度向上倍率は一般化できません。

## 互換性・実行

- 署名付きFPELイベント、学習重み精度、SHA-256、ジャーナル、モデルスナップショットのファイル形式は変更なし。
- v146と同じ `KCIA_WIRE_COMPRESSION`、`KCIA_PATCH_RATE_MIB`、`KCIA_SNAPSHOT_RATE_MIB`、`KCIA_BULK_RATE_MAX_MIB` を使用。
- VPS/coturn/Nimシグナリングサーバーの更新不要。
- `wan_state`、`.kcia-gui`、鍵、SQLiteジャーナル、モデル成果物は削除しない。
- GPU計算・LoHAの有効化時間やWAN実通信速度については改めて実機計測が必要。

## テスト

```bash
python -m pytest -q tests/test_v147_transport_hotpath.py tests/test_v146_transport_efficiency.py tests/test_shards.py tests/test_live_snapshot.py
```

実機で比較するときは、同一ルーム・同一モデル・同等ネットワーク条件で、送信／受信MiB、実測MiB/s、再接続回数、Loss/経過時間、CPUとVRAM使用率を記録してください。
