# KCIA v151.12 — 個別学習目的の実測表示とローカル Critic

v151.11 からの更新。ANNA は従来どおり既定 ON。D-ANNA は未導入。

## TRAINING

- LOCAL OBJECTIVES に PT/SFT/PPO/GRPO の実行状況・完了したローカル計算回数を表示。署名済みルームの既定ではなく、Trainer の実引数と run_step の結果を使用する。
- PT/SFT Loss、PPO/GRPO Actor Loss を別々に記録・描画。従来の Top-1、報酬、KL、Critic Loss は維持。Loss は ANNA 等を含む各目的の重み付け前の値で、検証 Loss ではない。
- GRPO は同報酬のグループも計数し、相対学習信号がない連続群数を表示。回数は optimizer commit や署名済み更新数ではない。再計算も含む。
- Trainer PID で過去プロセスの実測値を現在の実行状況と区別。履歴は従来のローカルテレメトリ/アーカイブを使用し、旧版の欠損指標は補間しない。
- 個別データセット編集 → PPO → Critic 設定で MLP/Linear/HF Critic を選択。共有署名 Critic の構造は変更できない。GRPO は Critic 不要。
- 個別設定保存後は切断し、新しく学習を開始する（単なる一時停止・再開では変更されない）。Critic 構造を変更すると、互換性のないローカル Actor/Critic スナップショットを退避する場合がある。署名済み履歴は変更しない。

## 検証

CPU 小規模モデルで PT 専用ルームの個別 SFT+PPO、SFT+GRPO、テレメトリ履歴、旧版互換を確認。ブラウザでグラフ・現在の Trainer と旧 PID の識別、個別 Critic の起動引数反映を確認。実 WAN、実 HF モデル、CUDA/MPS の長期実行は未検証。
