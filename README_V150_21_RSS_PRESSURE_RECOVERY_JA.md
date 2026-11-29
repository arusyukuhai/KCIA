# KCIA v150.21 — RSS Budget 継続動作・低メモリ保護

## 何が問題だったか

v150.20 の `patchlib/participant_resources.py` は、モデルをロードする**前**に `psutil` から一度だけ RSS 上限を決定していました。モデルロード後、AdamW モーメントの初期化後、非同期ローカル保存中にもその値は再計算されませんでした。さらに `elasticnet.py` の RSS 超過処理は `shutdown.set()` を呼び、署名付き履歴が健全でもワーカーを直ちに終了させました。

`AsyncWorkingSaver` と `AsyncPairedSaver` は安全な原子的チェックポイントのために LoHA 因子・オプティマイザの CPU コピーを確保するため、メモリ使用量が**短期間だけ上昇**し得ます。これを致命的なメモリリークと同一視していました。

## 修正したこと

1. **起動後の自動RSS上限の見直し**：モデル・オプティマイザのロードと既存状態の復元後に、実際のRSSと利用可能なRAMから自動上限を再評価します。起動時の早すぎる上限決定を解消します。ただし、GUI/CLIで指定された `resource_max_memory_gib > 0` の**明示的な上限は一切引き上げません**。
2. **RSS超過時の協調的HOLD**：RSS超過だけで即時終了しません。新規ローカルの最適化ステップを一時停止し、進行中の任意チェックポイント書き込みを完了、GC（MPS使用時は未使用キャッシュ解放）を行い、空きRAMを確認して再開します。署名付きジャーナルと通信セッションは維持します。`KCIA RSS PRESSURE HOLD` / `... RECOVERED` と表示されます。
3. **任意ローカルチェックポイントの事前メモリ見積り**：CPUへコピーする予定の因子・AdamWモーメントのサイズを割り当て前に計算。許容量を超える場合は**その回の任意作業スナップショットのみ**延期します。既存のチェックポイント、確定済み署名付きイベント、世代証明は削除しません。最終保存時にも適用します。
4. **余計なCPUコピーを削減**：`tensor.to('cpu').contiguous().clone()` を `tensor.to(device='cpu',copy=True).contiguous()` に変更。GPU→CPUコピーのあとに不要な追加cloneを作らないようにしました。既存のスナップショット形式、immutabilityは維持しています。
5. **Colabのcgroup上限対応**：自動予算の決定時にも Linux cgroup の空きメモリを反映。`psutil.virtual_memory()` がホスト全体を返した場合に、コンテナの小さな上限を超えないようにします。明示的なRSS上限が大きすぎても、実際のOS/cgroup空きが枯渇寸前なら保護します。
6. **集約更新の旧来のバグ修正**：受信ワーカー内の `event_limit_bytes` 未定義参照を修正。既存v150.20でも同じエラーを再現できました。署名・イベントのバイト上限判定そのものは維持します。

## 必要な注意

- **実RAMが枯渇している場合は学習を無理に続けません。** `KCIA RSS CRITICAL` のときだけ、OOM-killを避けるため安全終了します。実際のモデル・オプティマイザが設定された物理メモリ上限を常時超える場合、HOLDが解けないことがあります。その場合はモデル縮小・小さいLoHA rank・DiskAdamW・モデル/層オフロード、または搭載RAM増設が必要です。
- 任意の作業チェックポイントが延期されると、再起動時に**最後のローカル未確定ステップとAdamWモーメントを完全には復元できない**可能性があります。これはメモリに収まらない作業状態を無理に複製しないための明示的なトレードオフです。**確定した署名付きイベントは再生可能**です。
- `max_memory_gib` を0にすると自動設定です。明示設定の場合は上限を守るため、超過したままならHOLDが続きます。単に上限を非常識な値に引き上げてもOS/cgroupの実RAM制約は消えません。
- CUDA VRAM不足はRSSとは別の問題です。`CUDA out of memory` は今回のRSS回復では解決しません。
- 署名鍵、Genesis、ジャーナル、世代証明、Checkpointは**一切削除しません**。ワイヤ形式はv150.20と互換です。

## 確認すべきログ

正常な一時的メモリ圧迫後は次が期待されます：

```
KCIA RSS AUTO BUDGET recalibrated after model load: ... GiB
KCIA RSS CHECKPOINT DEFERRED: insufficient headroom ...
KCIA RSS PRESSURE HOLD: trainer RSS budget reached ...
KCIA RSS PRESSURE RECOVERED: resuming local optimizer
elastic steps=... applied=...
```

※実際に圧迫がない場合は HOLD/RECOVERED は出ません。`KCIA RSS CRITICAL` だけは物理的な余裕が不足した場合の安全停止であり、必ずしもソフトウェアバグではありません。

## 更新

Mac学習を正常停止し、v150.20ソースのバックアップを作成してから：

```bash
cd ~/Documents/GitHub/Fedpara
patch --dry-run -p1 < ~/Downloads/KCIA_v150_21_from_v150_20.patch
patch -p1 < ~/Downloads/KCIA_v150_21_from_v150_20.patch
python kcia.py --gui-safe
```

Colab側も更新する場合はv150.21完全版ZIPを使用し、`/content/kcia_v1509` を維持してください。変更は互換のため片側ずつ更新できますが、RSS回復は**更新した端末でのみ**有効です。

## 検証の範囲

ユニット/回帰テストでは、オート予算の再評価・明示制限の保護・cgroup・任意スナップショットの延期・既存の署名付き学習機構を検証しています。実Mac/Colabでの長時間メモリ安定性は未検証です。
