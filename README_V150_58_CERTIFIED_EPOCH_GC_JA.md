# KCIA v150.58 — 認証済みEpoch切替後のオンラインGC修正

## 直接原因（2026-11-25実機ログ）

v150.57では`StorageBudgetManager`が起動引数の`args.journal`（元の`events.sqlite3`）をそのままオンラインGCへ渡していました。認証済みEpoch切替後、その元ファイルは正式に退役して存在しなくなり、現在の署名済み更新先が`events.sqlite3.live-epoch/journals/epoch-00000007.sqlite3`のように変わるため、GCの旧パス検証で毎回失敗していました。

```
KCIA STORAGE BUDGET GC: {'status': 'deferred', 'reason': 'signed journal must be an existing regular file'}
KCIA DISK PRESSURE HOLD: free=402 MiB, required=512 MiB
```

実機ログで`release=150.57 integrity=matched`を確認しており、単純なインストール漏れではありません。

## 実装

- **固定ルーム識別子とアクティブジャーナルの分離**: 空き容量予測は実際の`EventJournal.path`から行います。GC対象GUIストアは元の正規GUIパスに固定し、元の`events.sqlite3`が退役していても正規の認証済みEpochポインタから場所を検証します。
- **安全なEpoch境界**: `active-epoch.json`が構文的に正しく、指定された`epoch-NNNNNNNN.sqlite3`が通常ファイルとして存在する場合のみオンラインGCを許可。欠損やsymlinkは拒否。GCはモデルや署名済みジャーナルを削除しません。
- **トレーナーの世代横断ロック**: プロフィール別にEpochと独立した継続flockと生存マーカーを持ち、旧版のトレーナーが以前のEpochを使用中ならGCを拒否します。新しいWriterが認証済みEpochへ移った時はマーカー・容量予算の参照先を更新します。
- **従来のGC安全性を維持**: 24時間のデフォルト保護、1回128MiBの上限、Manifest参照追跡、inode/ハッシュ/mtime検証、Checkpoint書き込みバリアは維持。Fast Resume、Live Epoch、証明書、P2P Snapshot、署名済みジャーナルを回収対象にしません。
- **実際の起動コード検証**: `KCIA RUNTIME PROVENANCE release=150.58 integrity=matched`、オンラインGC capability状態を起動ログに表示します。

## 導入

全KCIAのGUI・Trainer・EVALを終了し、データのバックアップを保存してv150.58へコード更新してください。

```bash
cd ~/Documents/GitHub/Fedpara
python -c 'from patchlib.release_provenance_v15058 import emit_runtime_source_status; emit_runtime_source_status()'
```

`release=150.58 integrity=matched`を確認します。最初は読み取り専用プレビューで候補を確認してください。元ジャーナルが認証済み切替によって退役していても**元の`events.sqlite3`のパス**を使用します。

```bash
JOURNAL="$HOME/Library/Application Support/KCIA/.kcia-gui/rooms/rKIUmAOQLtTysnTBa-9-louIcctGmPbi/peers/peer-478909845a563d47/events.sqlite3"
python kcia.py online-storage-gc --journal "$JOURNAL"
```

`status: preview` と回収候補`files`を確認してください。`files=0`なら、現在の参照関係・保護期間では安全に回収できるShardがありません。`--sweep`は復旧用隔離のない破壊的な削除なので、バックアップがある場合に限定してください。

学習中の自動GCは必要に応じて1回最大128MiBを回収し、通常90秒の試行間隔があります。物理ディスク残量が回復する保証はありません。署名済み履歴や認証済みEpochに必要なファイルは一切削除しません。

**実機Mac/APFSおよびColabでの長時間試験は未実施。** WSSタイムアウト、MPS OOM、モデル自体の数値異常は別問題です。またこのGCは完全な認証チェーンの検証器ではなく、学習側で検証済みのEpochポインタの形式と配置に依存します。協調しない外部ファイル利用者がいる場合は使わないでください。
