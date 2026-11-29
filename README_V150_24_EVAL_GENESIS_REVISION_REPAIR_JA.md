# KCIA v150.24 — EVALチェックポイントの学習基底revision照合修正

## 症状（Macの実機診断による）

- `CHECKPOINT SAVE COMPLETE` は記録されている。
- `eval-snapshot-*.status.json` は `state: complete`。
- それでも `scripts/diagnose_eval.py` が全17件を `ValueError room ID/revision mismatch` と判定し、`usable manifests: 0 of 17`。
- 推論GUIは保存済みチェックポイントを認識できず、`SAVE ERROR` / `checkpoint invalid` と表示する。

**原理的な原因:** KCIAは固定Genesisの `.fstate` を読み込んだ後、ネットワーク上の学習版識別子を `fstate-sha256:<semantic_digest>` に切り替える（`patchlib/model_loading_v110.py`）。保存側は `adapter.revision`（この実学習版識別子）をシャードマニフェストへ書き込む。一方、旧EVALおよび旧診断はルームのHugging Face設定revisionとの文字列完全一致のみを許容していた。

これは**チェックポイント本体の破損の証拠ではない**。ただし現物を受領していないため、検証結果は実機の17件すべてのシャード完全性を保証しない。

## 変更

1. `patchlib/eval_identity_v15024.py`: ルーム定義を確認し、そのルームの固定Genesis `.fstate` またはプロフィールがピン留めした基底から、厳密に許容される内部revisionを計算する。任意の `fstate-sha256:` 文字列は通さない。
2. GUI保存完了判定・一覧・推論ワーカー・読み取り専用診断で**同じ検証規則**を適用。
3. 推論ワーカーでは元Genesisの実データもハッシュ検証し、さらに保存済み重みの全シャードSHA-256を検証する。変更された原Genesis／無関係ルーム／不正モデルID／不正なrevisionを拒否する。
4. 推論時のモデル構造とTokenizerの取得には従来どおりルームの**Hugging Face revision**を利用する。学習済み重みの正当性検証には保存された**学習基底のrevision**を利用する。この二つを混同しない。
5. 旧チェックポイントのmanifest、全shard、Genesis、署名鍵、学習ジャーナル、世代証明を**変更・削除しない**。通信プロトコル変更なし。

## 更新

Mac側のみ更新すればよい。学習プロセスを正常停止し、ソースのバックアップを作成してから以下を実行する。Colabはv150.23のままで通信可能。

```bash
cd ~/Documents/GitHub/Fedpara
patch --dry-run -p1 < ~/Downloads/KCIA_v150_24_from_v150_23.patch
patch -p1 < ~/Downloads/KCIA_v150_24_from_v150_23.patch
python kcia.py --gui-safe
```

保存済みの重みを再保存する必要はない。まずEVALの保存済みチェックポイント一覧と推論を試す。

```bash
python scripts/diagnose_eval.py --room '9Ek519bAwBPxLfqEdQlbAkzU_lb1NxM5'
python scripts/diagnose_eval.py --room '9Ek519bAwBPxLfqEdQlbAkzU_lb1NxM5' --verify-sha
```

`--verify-sha` は全シャードを読み取り専用でハッシュ検証するため、大規模モデルでは時間がかかる。

## 検証範囲

- 学習基底とHugging Face revisionが異なる状態のGUI保存判定、一覧認識、シャードSHA-256、実際の文章生成をローカル再現試験で確認。
- ルーム外パス、不正モデルID、不正学習基底revision、元Genesis破損、Genesis欠損の拒否を確認。
- Macの17個の実ファイルは本テスト環境にない。もし再起動後もINVALIDなら修正版の診断が出す**具体的なmanifest revision**を確認する。
