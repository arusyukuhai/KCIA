# KCIA v150.22 — `invalid carry gossip limits` 修正

## 根本原因

v150.20 で `--max-patch-mb=0` を資源連動型へ変更した際、`elasticnet.py` は `event_limit_bytes()` の結果（一般に 16 MiB を超える）を `AdjacentEpochCarryGossip(max_event=...)` に渡すようになりました。しかし `epoch_carry_gossip_v53.py` のコンストラクタに、旧固定上限 `MAX_EVENT=16MiB` を超えたら `ValueError('invalid carry gossip limits')` を出す検証が残っていました。実際の更新が小さい状態でも、起動時や証明済み世代の切り替え時にクラッシュします。

## 修正

- `AdjacentEpochCarryGossip` の明示的な `max_event` を、**ワーカーのRAMに応じた署名付きイベント受信予算**に合わせて許可します。`MAX_EVENT=16MiB` は明示指定のない古い呼び出しのデフォルトとして残しています。
- `generation-carry-offer` および `generation-carry-chunk` の構造検証から古い16MiB固定拒否を取り除きます。現実のディスクスプール許容量は `self.max_event` で制限します。負数・bool・巨大な整数・不正チャンク番号・短い中間フレーム等は拒否します。
- `generation-carry-need` を受けても、**ローカルの許容サイズを超えるイベント全体をSQLiteから読み出しません**。先に署名付きジャーナル索引の長さを確認し、不要なRAM割り当てを避けます。
- SHA-256・認証済みWebRTC制御・署名付きイベントの永続化・順序・旧世代証明・GCを変更しません。

## 対象範囲・注意

- 修正するのは **Carry Gossipの起動時サイズ判定の不整合**です。RAM上に巨大な署名付きイベントを保持する現行制約は未解決であり、数GiB級の通信に十分なRSS余裕が必要です。容量が足りない場合は部分LoHA更新の割合を下げてください。
- 世代間Carry Gossipの転送チャンクは従来の8KiBで、送信公平性のため1tick最大4個という制限を維持します。巨大イベントを送ると通常の高速パッチチャネルに比べて非常に遅くなる可能性があります。
- **16MiB超のCarry Gossipイベントを利用する場合、MacとColabの両方をv150.22へ更新してください。** ワイヤ形状自体は変わりませんが、旧版は大きなイベントのメタデータを拒否します。
- 署名鍵、Genesis、チェックポイント、世代証明、学習ジャーナル、受信済みシャードは削除しません。

## テスト

`tests/test_v15022_carry_limits.py` は、128MiBの動的予算、16MiB超の実データ送受信・SHA検証、ローカル予算超過の拒否、巨大な不正チャンク番号、サイズ上限を超えるNEEDで不要なDB読み出しを発生させないことを検証します。旧世代Carry Gossip・世代移行・v150.20/21関連の回帰テストも併走してください。

## 更新

Macの学習ワーカーを正常停止し、現在のソースをバックアップした後、**v150.21のソース**に対して以下を実行します。

```bash
cd ~/Documents/GitHub/Fedpara
patch --dry-run -p1 < ~/Downloads/KCIA_v150_22_from_v150_21.patch
patch -p1 < ~/Downloads/KCIA_v150_22_from_v150_21.patch
python kcia.py --gui-safe
```

※差分適用は `dry-run` が成功した場合のみ。Colabでは学習を正常停止した後、同じv150.22完全版ZIPからソースを更新してください。ランタイム上の既存 `wan_state` は削除せず維持します。
