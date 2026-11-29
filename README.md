> **v150.58**: [認証済みEpoch後もオンラインGCを機能させる修正](README_V150_58_CERTIFIED_EPOCH_GC_JA.md)。
> **v150.57 更新**: [オンラインストレージGC・署名更新用Budget Manager](README_V150_57_ONLINE_STORAGE_GC_JA.md) を追加。

**v150.56:** [単一モデルの認証済みEpoch切替：GPU/CPUに2本目を展開せず、旧モデルをフェンス後に検証済みベースへ置換・署名Carryを再生](README_V150_56_SINGLE_RESIDENT_EPOCH_JA.md)。

**v150.55:** [MPS Epoch shadow過剰割当の抑止・成功済み文脈長の回復・実行版ハッシュ](README_V150_55_MPS_SHADOW_STARVATION_JA.md)。

**v150.54:** [Epoch Carryの認証済みPrefix誤サイズ判定修正・90MB更新に対応する128MiB予算](README_V150_54_CARRY_PREFIX_BUDGET_HOTFIX_JA.md)。ディスク満杯を解消するには、引き続きオフラインでv150.53のGCを実行し、再検証後に削除を確定する必要があります。

**v150.53:** [GUIモデルストアの参照追跡型GC（読み取り専用監査・隔離・復元・再検証後パージ）](README_V150_53_GUI_SHARD_REFERENCE_GC_JA.md)。既定では削除せず、トレーナー・GUI停止中だけ明示的に実行します。

**v150.52:** [GUI終了時のENOSPCを安全に回避・MPS Epoch prewarm容量ガード](README_V150_52_SHUTDOWN_DISK_AND_MPS_GUARD_JA.md)。

**v150.51:** [Qwen3.5 MPS数値異常による異常終了を安全保留に変換（完全勾配ロールバック・進捗修正）](README_V150_51_QWEN_NONFINITE_SAFE_HOLD_JA.md)。

**v150.50:** [MPS保留の再開基準・失敗した認証Epoch shadowのGPUメモリ回収](README_V150_50_STALLED_MPS_EPOCH_SHADOW_JA.md)。

**v150.49:** [MPS OOMの安全保留・署名イベント追記時のディスク不足からの復帰](README_V150_49_MPS_OOM_AND_SIGNED_DISK_HOLDS_JA.md)。

**v150.48 (opt-in):** [Delta-first WebRTC配信・認証済み自動切替・私的差分候補GC](README_V150_48_DELTA_WEBRTC_AUTOSWITCH_GC_JA.md)。

**v150.47 (experimental):** [Delta-firstの直接Shard書き出し＋親Checkpointからの独立クォーラム投票（開発者パイロット）](README_V150_47_DELTA_FIRST_QUORUM_PILOT_JA.md)。既存のライブP2Pと自動GCは引き続きv150.46の安全な方式です。

**v150.46:** [認証済みLive Epochの外部差分アーカイブ・検証付き再起動復旧（オプトイン）](README_V150_46_LIVE_CERTIFIED_DELTA_JA.md)。

**v150.44:** [認証済みEpochへの重み統合：有界Shard書き込みパイプラインとクラッシュ時の一時領域回収](README_V150_44_CERTIFIED_COMPACT_PIPELINE_JA.md)。

**v150.43:** [ディスク圧迫・進捗なし誤検知・大きなGenesis-only再開キャッシュの軽減](README_V150_43_DISK_PROGRESS_STABILITY_JA.md)。

**v150.40:** CSSリセットで消えたプルダウンの▼と選択欄の外観を復元。詳細: [README_V150_40_DROPDOWN_AFFORDANCE_JA.md](README_V150_40_DROPDOWN_AFFORDANCE_JA.md)。
**v150.39:** Qwen3.5の非有限損失・勾配検出と安全なPT再計算。詳細: [README_V150_39_QWEN_NONFINITE_REPLAY_JA.md](README_V150_39_QWEN_NONFINITE_REPLAY_JA.md)。

**v150.38:** Qwen3.5の低メモリ損失計算とMPS OOM再試行時のtraceback解放。詳細: [README_V150_38_QWEN_LOWRAM_BACKWARD_JA.md](README_V150_38_QWEN_LOWRAM_BACKWARD_JA.md)。

**v150.36:** All Hugging Face splits by default; PT/SFT/PPO split picker fixed, Hub API revision compatibility, true lazy all-split streaming. See [README_V150_36_ALL_SPLITS_HUB_PICKER_JA.md](README_V150_36_ALL_SPLITS_HUB_PICKER_JA.md).

**v150.35:** LoHA minimum physical rank 8, WAN cadence protected by actual physical update size, PT/SFT/PPO Hub split selectors, and a bundled cross-platform CSS reset. See [README_V150_35_MIN_RANK8_SPLITS_CSS_JA.md](README_V150_35_MIN_RANK8_SPLITS_CSS_JA.md).

> **v150.30:** [NEW MODELでPTデータセットを直接追加・編集、SFT/PPO簡易設定と入力検証](README_V150_30_NEW_MODEL_DATASET_UX_JA.md)

> **v150.29:** [全期間グラフのリセット防止：履歴の有界アーカイブとプロファイル横断表示](README_V150_29_FULL_HISTORY_GRAPH_RETENTION_JA.md)

> **v150.28:** [スナップショット同期中もローカル学習を継続する既定値](README_V150_28_TRAIN_DURING_SNAPSHOT_JA.md)

> **v150.26:** [長時間OOM保護：RTC受信バッファ解放・バイト予算・RSS上限固定・MPS診断](README_V150_26_LONGRUN_OOM_GUARD_JA.md)

> **v150.25:** [異なるモデルへの安全な学習切替とモデル別学習グラフ](README_V150_25_MODEL_SWITCH_HISTORY_JA.md)

> v150.24: EVAL checkpoint genesis-revision repair — [日本語の詳細](README_V150_24_EVAL_GENESIS_REVISION_REPAIR_JA.md)

**v150.15:** [検証済み初期参加と高速スナップショット](README_V150_15_CERTIFIED_JOIN_AND_FAST_SNAPSHOT_JA.md) — 重み全取得後に待ち続ける不具合と送信ペーシングを改善。

**v150.14 スナップショット送信修復:** 欠損/破損シャードの既存manifestを再利用せず、検証済みの再エクスポートを行う。認証済み受信スナップショットを再配布する際のストア選択も修正。[詳細](README_V150_14_SNAPSHOT_SHARD_REPAIR_JA.md)。

**v150.11 Genesis転送の制御フレーム競合修正:** 双方の署名付きHELLO検証前は通常学習制御を送らず、初期Genesis自動同期中の切断を防止。[詳細](README_V150_11_BOOTSTRAP_CONTROL_RACE_JA.md)。

**v150.10 Genesis自動同期修正:** 現在の認証済み世代と初代Genesisを区別し、Mac–Colabの署名付きHELLO不一致と再ダウンロードループを修正。[詳細](README_V150_10_EPOCH_GENESIS_HANDSHAKE_JA.md)。

**v150.3 GUIの再開操作:** [前回の学習モデルの自動選択と開始／再開ボタンの修正](README_V150_3_RESTORE_LAST_TRAINING_JA.md)。

**v150の詳細:** [Qwen/Mamba Architecture既定化と互換性](README_V150_ARCHITECTURE_DEFAULT_JA.md)

## v150: 新規モデルはArchitectureを標準に変更

新規GUI/CLIルームでは `target_scope=architecture` を既定とし、Qwen/Mamba/packed MoE向けの追加ターゲット選択を利用します。**既存ルーム**では署名済みマニフェストが常に優先され、`target_scope` 未記載の旧ルームは従来の `auto` に維持されます。新規作成へ戻る際も旧ルーム設定を引き継ぎません。これはアダプターの形状互換性のためであり、実機の全Qwen/Mambaモデルでの学習成功を保証するものではありません。`python -m patchlib.cli architecture-probe` などで実モデルのForward/Backwardを事前に検証してください。

**v149:** GPT-2/Hugging Face Conv1DのLoHA/LoRA低ランク高速経路と、固定済み遠隔LoHAのメモリ予算付きキャッシュを追加。署名・ジャーナル・P2P形式は不変。詳細: [v149最適化](README_V149_PROJECTION_CACHE_JA.md)。

**v148:** 低ランクLoHAの小バッチ高速経路、非同期1バッチ先読み、署名イベントのSHA-256共有、MODELS累計統計表示（詳細: [README_V148_EFFICIENCY_AND_MODEL_STATS_JA.md](README_V148_EFFICIENCY_AND_MODEL_STATS_JA.md)）。

# KCIA — 分散学習プラットフォーム (v149)

**v150.2 継続学習版:** 学習時間の180分上限を廃止し、GUIも無制限稼働を既定としました。低ディスク時はローカル学習を一時保留して自動再検査します。安全上のRSS・署名履歴制限は維持します。詳細: [README_V150_2_CONTINUOUS_TRAINING_JA.md](README_V150_2_CONTINUOUS_TRAINING_JA.md)。

See [README_V144_PARTICIPANT_SAFETY_JA.md](docs/guides/PARTICIPANT_SAFETY_JA.md) for inbound update quarantine, norm checks, CPU/RAM/GPU/time budgets and their limitations. The signed format is unchanged; mixed acceptance thresholds between peers require coordinated rollout.

## v147: WAN転送の追加効率化

大きな署名イベントの受信時の余計なフルコピー、SCTPの低水位待ちすぎ、圧縮できないデータの繰り返しzlib呼び出し、シャードの二重SHA-256を削減しました。転送フォーマットと署名・スナップショットの互換性はv146のままです。詳細・局所ベンチマークは[転送ホットパス最適化](docs/guides/WAN_TRANSFER_HOTPATH_JA.md)を参照してください。

## v146: WAN通信の高速化（署名・精度を維持）

署名イベントとフルスナップショットの **固定1 MiB/sペーシングは標準で廃止**。SCTP送信バッファの状態に応じた適応ペーシングと、署名つきhelloで互換交渉されたチャンク単位の可逆圧縮を利用します。float32・署名履歴・スナップショットのSHA-256は不変です。詳しくは[WAN転送の仕様と設定](docs/guides/WAN_TRANSPORT_JA.md)を参照してください。

## 起動・基本情報

KCIAはWebRTC / WSSシグナリングを利用する分散PT・SFT・PPOの研究実装です。
LoHA/LoRAによる局所学習、署名付きGossip、ジャーナルと再接続復旧に対応しています。
**研究用ソフトウェアであり、WANの長期安定性・収束を保証するものではありません。**

## Windows x64 (CUDA)

新規 Windows ビルドは CUDA 12.8 対応 PyTorch を同梱する。対応 NVIDIA GPU とドライバーがある場合は CUDA を自動選択し、それ以外は CPU を選択する。Python や CUDA Toolkit の別途導入は不要。

Releases から同じ版の setup.exe とすべての setup-*.bin を同じフォルダーに保存して EXE を実行する。既存 CPU 版からの移行には新しいインストーラーが必要であり、ソース自動更新だけではランタイムは変わらない。

## まず起動する

```bash
python -m pip install -r requirements-patches.txt -r requirements-gui.txt
python -m patchlib.cli gui
```

- 通常のGUIは **WAN / kcia.tech** が既定値です。接続先は実機検証済みの `wss://signal.kcia.tech/ws`。
- **MODELS** は公開WANルームを優先し、参加済み・端末内のルームとは区別します。
- **TRAINING** はモデル規模と実測更新サイズから**32～1024ミニバッチ／署名付き更新**を自動推定（最小32、上限は端末設定に準じる）、ReLoRA再初期化はルームの既定20イベント。
- `LOCAL` / `ws://127.0.0.1:8080/ws` は明示的に選ぶデバッグ接続（次回起動ではWANへ戻ります）。
- コントロールパネルの変更はローカル端末側のみであり、署名された共有ルーム設定を変更しません。

[学習方式・適応間隔の設定](docs/releases/README_V138_ADAPTIVE_OBJECTIVES_JA.md)、[WANバンディット](docs/releases/README_V139_ONLINE_COST_BANDIT_JA.md)を参照してください。

GUIが動かない場合は [GUIトラブルシューティング](docs/guides/README_GUI_TROUBLESHOOTING.md) を参照してください。

## VPS / Colab / Mac実機学習

[WANセットアップ](README_WAN_PILOT_JA.md) / [今すぐ学習](docs/guides/QUICKSTART_JA.md) / [VPS・Cloudflare構成](deploy/vps/README_CLOUDFLARE_JA.md) / [Colab notebook](notebooks/KCIA_Cloudflare_Mac_Colab.ipynb)

WAN制御は`signal.kcia.tech`の公開WSSと`turn.kcia.tech`のcoturnで構成します。
モデルと署名鍵・学習済み重みはシグナリングサーバーへアップロードしません。

## コード構成

| 機能 | 入口 |
|---|---|
| GUI / JS / OSウィンドウ | `patchlib/webview_gui.py`, `web/desktop_webview.js` |
| GUI設定・一覧・学習起動 | `patchlib/webview_controller.py`, `patchlib/webview_lifecycle_v110.py` |
| ローカルグラフ・履歴 | `patchlib/live_telemetry.py` |
| WEBRTC / ICE / TURN | `patchlib/p2p.py`, `patchlib/roomid.py` |
| 署名付き分散学習 | `patchlib/elasticnet.py`, `patchlib/shardp2p.py` |
| CLI / Wan PT | `patchlib/cli.py`, `scripts/start_wan_pt.py` |
| Nimシグナリング | `src/main.nim` |

[詳細なソースマップ](docs/SOURCE_LAYOUT_JA.md) / [ドキュメント索引](docs/INDEX.md) / [旧リリース記録](docs/releases/RELEASE_HISTORY_PRE_V137.md)

## 検証

```bash
python tools/audit_release.py
python -m pytest -q tests/test_v142_reliability.py tests/test_v141_bandit_churn_cleanup.py tests/test_local_telemetry.py
node --check web/desktop_webview.js
```

## 更新時の注意

**アップデート前に現在のソースをバックアップし、KCIAワーカーを終了してください。**
実行状態 `wan_state/`・`.kcia-gui/`・署名鍵・`*.sqlite3`・チェックポイントは削除しません。
既存のCLI状態とGUI状態は別の保存先を使用しており、自動的な統合は行いません。

## 現行コードの役割別ファイル名

- `patchlib/wan_bandit.py`：WAN通信間隔のオンライン制御
- `patchlib/inbound_defense.py`：不正な更新経路の隔離
- `patchlib/participant_resources.py`：CPU・GPU・RAM・学習時間の予算
- `patchlib/async_ingest.py`：署名付き更新の検証・ジャーナル格納・適用
- `docs/releases/`：過去バージョンの技術ノート（起動用ではない）
- `docs/guides/PARTICIPANT_SAFETY_JA.md`：公開参加者の保護仕様

`wan_bandit_v139.py` は外部スクリプトの旧importを壊さないための小さな互換ラッパーです。

## v150.16 Turbo Snapshot

スナップショット専用の高速WAN転送（初期送出目標64MiB/s・自動上限256MiB/s、4MiB送信キュー、512KiBごとのペーシング）を追加しました。バックプレッシャ、検証、データの再利用は維持します。詳細は [README_V150_16_TURBO_SNAPSHOT_JA.md](README_V150_16_TURBO_SNAPSHOT_JA.md) を参照してください。これらは**アプリ側の送出目標**であり、WAN実測値ではありません。

## v150.17
Certified Cold-Join再起動で自動署名委員会パスを誤って手動指定扱いする問題を修正。詳細は `README_V150_17_AUTO_COMMITTEE_RESTART_JA.md`。


## v150.18 非同期LoHA Gossip Turbo

詳細は `README_V150_18_ASYNC_GOSSIP_TURBO_JA.md` を参照。旧v150.17と同じ署名付き通信形式を維持し、通常の学習更新送信をバッチペーシング・大きめのSCTPウィンドウ・オフループハッシュ化で改善します。

## v150.19 Async Codec / WAN resilience

詳細は `README_V150_19_ASYNC_CODEC_AND_RECONNECT_JA.md`。LoHAパッチと圧縮スナップショットで、最大約1MiB単位のオフループ先読みを行い、ICE/制御処理とのCPU競合を減らす。ワイヤ形式、署名・SHA、ジャーナル互換性は維持。短時間の接続切断が繰り返される回線では `KCIA_RTC_RELAY_FALLBACK=1` を明示した場合のみTURN代替経路を限定的に試す。

## v150.20 大規模低通信モード

詳細は [`README_V150_20_SCALABLE_SPARSE_DILOCO_GC_JA.md`](README_V150_20_SCALABLE_SPARSE_DILOCO_GC_JA.md) を参照。部分LoHA、DiLoCo-inspired低頻度通信、実験的Staleness-aware、資源制約付き512MiB固定上限撤廃、証明付き履歴GC早期起動を追加。

## v150.21 RSS Budget 中断からの回復

詳細は [`README_V150_21_RSS_PRESSURE_RECOVERY_JA.md`](README_V150_21_RSS_PRESSURE_RECOVERY_JA.md) を参照。起動後の自動RSS上限再評価、圧迫時の協調HOLD、任意Optimizerチェックポイントのメモリ事前見積り、CPUコピー削減、Colab cgroup実メモリ保護。署名済みジャーナルやワイヤ形式の互換性は維持。

## v150.22 Carry Gossip の可変サイズ判定修正

[詳細](README_V150_22_CARRY_GOSSIP_LIMITS_JA.md)。v150.20の資源連動型イベント上限と旧16MiB固定の世代間Carry Gossip検証が衝突して `invalid carry gossip limits` で停止する問題を修正。受信予算・署名・SHA-256を維持し、許容量超過時の全体読み出しを防止。

## v150.23: EVAL保存・推論復旧

GUIの保存状態パス整合性、手動保存再試行、学習済み重みのSHA-256検証と旧正常チェックポイントへのフォールバックを改善。詳しくは `README_V150_23_EVAL_CHECKPOINT_RECOVERY_JA.md`。

### Experimental certified delta archive (v150.45)

For offline, lossless, quorum-verified archival of *already certified*
consecutive epochs, see `README_V150_45_CERTIFIED_DELTA_ARCHIVE_JA.md` and
`python kcia.py epoch-delta-pack --help`. The live checkpoint/vote/wire
protocol is unchanged; this feature does not delete an active checkpoint or
journal, or reduce the peak space required by the live epoch exporter.
