# KCIA v150.47 — Delta-first Epoch候補と、完全Shardを保存しないクォーラム検証（実験的）

## 何を実装したか

v150.46のライブアーカイブは「全重みチェックポイントの保存→認証→後から差分を圧縮」の順序でした。v150.47では、**新Epochの子モデルを一度も完全なContent-Addressed Shardとして保存せず**、親Epochの**認証済み完全Checkpoint＋圧縮差分**から、旧v2形式の完全Manifestハッシュを直接作り、独立した投票者が全Shardハッシュを再構成・照合できるようにしました。

- `patchlib/epoch_delta_candidate_v15047.py`：`export_delta_candidate` が既存の`export_state_sharded`のストリームから各ShardをSHA-256計算し、親Shardと同じなら`reuse`、差分が小さければ`xor-zlib`、それ以外は`zlib`として保存します。子Shardの完全ストアは生成しません。圧縮データを一時ステージにfsyncし、親の署名・凍結モデル・ジャーナルの切断点・v2 Proposalを確認してからAtomic renameで公開します。
- `patchlib/shards.py`：従来の呼び出しを変更せず、**新経路だけ**にテンソル名・Shard位置を渡せる保存フックを追加しました。親と同じテンソル・位置のShardと比較でき、テンソル順序が異なる場合も安全にフォールバックします。
- `patchlib/epoch_certificate_v46.py`：旧`vote(...)`は完全Shardの検証を従来どおり必須とし、`delta_candidate`を明示した場合のみ、親の既存Quorum Certificate、正しい完全Manifestの意味ハッシュ、候補署名、全圧縮Shardの再構成SHA-256と**投票者自身の署名済みジャーナル切断点**を照合して、同一v2 Proposalへ投票できます。受信者が署名だけを信じるショートカットはありません。
- 候補は`candidate.json`、`target.fmanifest`、`proposal.json`、`receipt.json`、`objects/*.delta`のディレクトリ。検証者間でコピーしても**子の完全Shardを保存する必要はありません**。ただし既存のWAN WebRTCデータ転送とはまだ接続していません。
- 中断した候補ステージはプロセス別ロックの下で安全に回収。未知のファイル、稼働中のステージ、親/子の認証済みShard、署名済みジャーナルは削除しません。

## オフライン検証（実験用）

まず同じroom/genesis/committeeに対する信頼済み公開鍵を`trust.json`にピン留めし、**既存認証済みの親Epochが最後にコミットされた状態**で操作します。

```bash
python kcia.py epoch-delta-candidate-verify \
  --ledger /path/to/compact.sqlite3 --trust /path/to/trust.json \
  --parent-manifest /path/to/parent.fmanifest \
  --parent-store /path/to/parent-shard-store \
  --candidate /path/to/received-delta-candidate
```

`export_delta_candidate`の作成自体は既存トレーナーの凍結・署名切断点を必要とするプログラムAPIです。現時点ではGUIから有効化されません。候補への投票は、実際に会議体へ登録されたピアだけが `CompactEpochLedger.vote(..., delta_candidate=..., parent_manifest=..., parent_store=...)` から行えます。`proposal`と`pages`も、そのピアの署名済み境界に対して検証されます。

**すでに子EpochのQuorum Certificateが発行済み**で、既存モデルの復元先をアプリとは別に用意した場合に限り、従来形式へ戻す検証付き操作が使えます。

```bash
python kcia.py epoch-delta-candidate-hydrate \
  --ledger /path/to/compact.sqlite3 --trust /path/to/trust.json \
  --parent-manifest /path/to/parent.fmanifest \
  --parent-store /path/to/parent-shard-store \
  --candidate /path/to/received-delta-candidate \
  --output-store /path/to/new-verified-store \
  --output-manifest /path/to/new-verified.fmanifest
```

出力Manifestは全Shardの再構築・署名検証に成功するまで公開しません。出力の既存Manifestは上書きできません。

クラッシュ後の未完成の**新方式専用ステージだけ**を回収する場合：

```bash
python kcia.py epoch-delta-candidate-reclaim --candidate-directory /path/to/candidate-parent-directory
```

## ベンチマークと安全性検証

小型の合成モデルで1つの行列の一部のみを更新したケース：子の完全Shardは32,768 B、候補ディレクトリは約2,941 B（約11.1倍少ない）。これは**限定された差分率の合成試験**であり、巨大モデル全体やWAN転送の圧縮率を保証しません。親の完全Checkpointは別途保持する必要があります。

- **2ピア**が、同一の認証済み親Checkpointと別々に受け取った差分候補から、子の完全Shardを保存せず同一v2 Proposalへ投票し、Quorum Certificateが成立するCPUテストを実施。
- Legacy Full Exportとの完全Manifestバイト一致、復元後の全Shard SHA-256一致を検証。
- 未認証候補のHydrate禁止、改ざん・親欠損・署名不整合・意味ハッシュ不整合・データ上限・途中ディスク失敗・Symlink攻撃・実行中Stageの誤回収防止などを検証。
- Qwen OOM復旧、Epoch/Carry/Journal GC、既存GUI・Shardの回帰テストも実行（213件成功、実機GPUは未検証）。

## 未完成・未有効化の部分（重要）

**v150.47はDelta-firstのExport/Verify/Voteまでを実証した開発者向けパイロットです。** `--generation-v2-trainer`は引き続き従来の全Shardチェックポイントを使います。自動的なモデル世代切替・P2Pアンチエントロピー・途中参加・EVALのデルタ直接参照・旧Full Shardの参照証明済みGCまでは有効化していません。既存のWANプロトコルへ未検証の新候補を混ぜると、再参加やクラッシュ復旧を破壊する可能性があるためです。

このため、**今回だけで長期運用時のディスク使用量に上限ができたわけではありません。** 実環境のMac/MPSで長期学習を再現できたという主張もしていません。最後の受け入れ条件は「旧Fullを無くしてもすべてのアクティブ/途中参加ピアが復元可能」「子の認証後、参照関係を証明した旧ShardだけをGC」「外部SSD断・100%ディスク・電源断を含むWAN継続試験」です。
