# KCIA v150.51 — Qwen3.5の16トークン数値異常による異常終了防止

## 実ログから特定した直接原因（2026-11-24 16:44）

v150.50でOOMの再試行が失敗すると学習だけを保留するように修正した後、別の致命的な経路が残っていました。

- Qwen3.5-0.8B / MPSでコンテキスト長が1024 → 768 → … → 57 → 16まで縮小。MPS OOMで保留しても、空きメモリ回復を確認した後に再開できることはある。
- しかし16トークンでQwen3.5アダプター勾配がNaN/Infとなり、`KCIA QWEN NONFINITE DETECTED` の直後に `RuntimeError: nonfinite with a <=16-token batch` が発生。
- `mps_memory_v15031.py`の例外はOOMだけを `MpsOOMExhausted` として型付けし、非有限勾配は通常の `RuntimeError` として投げていた。`elasticnet.py`は **MpsOOMExhaustedしか捕捉していなかった**ので、数値異常でプロセスが終了してしまった。
- 同時に `carry event exceeds configured byte cap` により新Epochのprewarmは安全保留されている。こちらは別のEpoch転送サイズ問題であり、直接の異常終了原因ではない。
- `elastic steps=20`はローカルのマイクロバッチ累計を含み、`emitted=10`のままなら署名付き公開更新は進んでいない。**生存している、microbatchを試行している、optimizerがコミットされている、は異なる状態です。**

## v150.51の実装

1. `mps_memory_v15031.py`: Qwen3.5のPTのみ、復旧限界に達した **非有限の損失・勾配**を`MpsNumericExhausted`として型付け。OOMの`MpsOOMExhausted`とは区別する。一般の`RuntimeError`・学習設定ミス・入力契約エラーは従来どおり上位へ伝播する。
2. `mps_capacity_hold_v15049.py`: `MpsNumericsHold`を追加。失敗したPT-onlyの勾配蓄積ウィンドウは破棄し、全microbatchカウンターを巻き戻す。次の**異なるデータバッチ**で一定時間後に再試行。繰り返しNaN/Infが起きたら最大30分まで間隔を延ばす。GPU空き容量だけを根拠に数値異常が直ったと判定しない。
3. `elasticnet.py`: `MpsOOMExhausted`と`MpsNumericExhausted`を個別に保留へ移行し、処理を続けるWebRTC・署名済みジャーナルは保持。失敗した微分をoptimizerに渡さない。次のoptimizer蓄積が**全て成功し実際のoptimizer.step()を完了した後だけ**連続エラー数をリセット。
4. `elasticnet.py` + `mps_capacity_hold_v15049.py`: 失敗ウィンドウのmicrobatchはローカルGUIの累計ステップからも差し引く。署名付きの過去イベントや永続統計には手を触れない。
5. `live_telemetry.py`, `training_health_v15041.py`: `numeric-pressure`を正式な状態として追加。「Qwen数値異常で学習保留中」と表示。WebRTC生存や保留中の待機を学習進捗と表現しない。

## 限界・推奨

**これはGPU数値計算の非有限性を治療する修正ではありません。** 16トークンまで縮めても勾配が非有限になる環境では、モデルの学習が再開できる保証はありません。次の別データでも同じ異常が続けば、指数バックオフにより「数値異常で学習保留中」の状態が続きます。誤った勾配を正しいものとして無理に適用することはしません。

- 開始前にKCIAワーカーを完全終了してv150.51を導入してください。旧ルームと署名済みイベントは保持します。
- これまでのログに現れたQwen3.5-0.8Bは実際のMPS容量上限約4.27 GiBに近く、途中で何度もOOMしています。まずMPSを使う他アプリを停止、初期文脈長を128〜256程度から試す、CPU・GPUメモリが多い端末やより小さいモデルで検証する、という順序が安全です。**短い文脈でも学習可能とは限りません。**
- `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` でMPS安全上限を無効化することは推奨しません。
- `carry event exceeds configured byte cap` は今回もEpoch切替を保留する可能性があり、別途Shard／Carryの分割転送の設計を要します。新しいv150.51が解決したとは主張しません。
- CPU・模擬MPSで再現した単体/関連回帰テスト184件、JS UIテスト2本成功。実Mac GPU上での長時間継続学習、WAN障害、CPU自動フォールバックは未検証・未実装。

## 実機で見るべきログ

```
KCIA QWEN NUMERIC HOLD: ... optimizer_state=unchanged signed_events=unchanged
KCIA QWEN NUMERIC STILL HELD: ... retry_in_s=...
KCIA QWEN NUMERIC RETRY: testing NEXT batch after cooldown ...
```

実際に回復したかどうかは`optimizer.step()`の成功と、署名付きイベントの増加、計算の有限損失、長期的な損失改善で判定してください。`NUMERIC RETRY`だけでは**学習に成功したとは言えません**。
