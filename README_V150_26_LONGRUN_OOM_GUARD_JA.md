# KCIA v150.26 — 長時間学習時のメモリ増加・OOM対策

## 状況と限界

利用者のMac実機のOOMログやプロセス別メモリ時系列は未取得。したがって、今回の修正を「すべてのOOMの根本原因が特定できた」とは扱わない。v150.25のソースから、実際にメモリを保持し続け得る経路と、安全上限の再設定に関する問題を修正した。

## 実施した修正

1. **RTC切断と半受信パッチの解放**：`FrameReceiver.close()` を実装。未完成の大きな受信データは、古いチャンネルの廃止・入替・破損フレーム拒否・接続終了時に明示的に解放する。署名付き完成イベントや耐久ジャーナルは一切削除しない。
2. **イベント受信キューのバイト単位のソフト上限**：`ElasticNode` の既存の最大8件という件数制限に加え、最大128MiBのキューバイト制限を導入。単独の大きなイベントは受け付けるが、2個目以降を無制限に積まない。既存の認証済みGossipの `frontier/need` により、キューが空いた後に未受信イベントを再要求する。**1個のイベントをRAMに保持する構造そのものは変わらない**。
3. **自動RSS予算の無限ラチェット抑止**：モデルとOptimizerのロードが完了した時点で自動上限を確定する。その後のRSS回復ループで使用量に合わせて上限を無期限に引き上げない。明示的な上限は従来どおり守る。
4. **早期のキャッシュ回収**：RSS予算まで残り384MiB以下、または利用可能RAMが768MiB未満の場合、最短30秒間隔で `gc.collect()` とMPS/CUDA未使用キャッシュの解放を実施。生きているモデルテンソル・勾配・Optimizerモーメントは解放しない。
5. **Factor Ledgerの二重一時コピー削減**：因子のCPU保存に `copy=True` を使い、一時的な不要cloneを削減。保存済み因子と学習結果の意味は変えない。
6. **実測ログ**：30秒ごとに `KCIA MEMORY rss_mib=... budget_mib=... available_mib=... device_allocated_mib=... device_driver_mib=...` を記録。`scripts/diagnose_memory_trend.py` で増加の傾向を読み取り専用で確認できる。

## テスト

関連回帰テスト110件成功。途中切断50回の受信バッファ解放、ロード後のRSS上限固定、バイト単位キュー制御、Factor Ledger、既存のWebRTC／世代同期を検証。Mac MPSでの長時間学習実測は未実施。

## 制約

- **MPSの実使用GPUメモリやCPUのライブテンソルがRAMを使い切る場合、この修正だけでは救えない。** その場合、ランク・バッチ・入力長を下げるか、CPU/SSDオフロードなどモデル保持方法を変える必要がある。
- プロセス外メモリ、macOSの圧縮メモリ、GPUドライバ使用量はRSSと一致しない。`device_driver_mib` や `available_mib` も併せて確認する。
- 大きな署名付きイベントは現行プロトコルではイベント全体をRAMへ組み立ててから検証する。数GiBイベントを多数同時に扱う設計にするにはディスクストリーミング化が別途必要。
- 上限に達した時は、強制OOMの代わりに `KCIA RSS PRESSURE HOLD` が続くことがある。恒常的なメモリ不足を無理に隠さないための保護である。

## 更新

Macワーカーを正常停止しバックアップを取った後、**v150.25** へ差分を適用：

```bash
cd ~/Documents/GitHub/Fedpara
patch --dry-run -p1 < ~/Downloads/KCIA_v150_26_from_v150_25.patch
patch -p1 < ~/Downloads/KCIA_v150_26_from_v150_25.patch
python kcia.py --gui-safe
```

通信形式は変更していない。Macだけ先に更新してよいが、Colabも長時間稼働する場合は同版が望ましい。鍵、Genesis、署名付きジャーナル、既存チェックポイントは消さない。

学習中に診断：

```bash
python scripts/diagnose_memory_trend.py
```

重要なログ：`KCIA MEMORY` のRSSと `device_driver_mib` の推移、`KCIA MEMORY RECLAIM`、`KCIA RSS PRESSURE HOLD` / `CRITICAL`、PyTorchの `MPS` / `CUDA out of memory`。
