# KCIA v150.9 — 署名付きGenesis自動同期

## 背景

旧実装はColabとMacで `genesis.random.fstate` を個別に生成していたため、同じモデル名とseedでも重みのバイト列が一致せず `GENESIS MISMATCH` が発生しました。これはWebRTC/TURN障害ではありません。

## 変更点

- ルーム所有者は、既存 `generation-owner.pem` を使い、**モデルの初期状態・モデル構成・学習プロトコルに紐付いた署名付き証明書**を自動発行します。所有者の秘密鍵は他ピアに転送しません。
- `--auto-state` を指定した新規参加ピアに限り、正規所有者の証明書を確認して、WebRTCの独立した `kcia-genesis` DataChannel から `.fstate` を自動受信します。
- 転送フレームの送信ピア署名、アーカイブSHA-256、全テンソル内容ハッシュ、所有者署名、ルームmanifest、モデルID/revision、アダプターlayout、optimizer/reinit等を検査します。
- **不一致がある間は学習更新・snapshot・epochイベントを一切受け入れません**。既存の署名検証は維持します。
- 正常受信後、学習ワーカーを安全に閉じ、旧Genesis・旧ジャーナルには触れず、**新しいローカルGenesisと分離ジャーナル**を使って自動的に学習へ戻ります。
- 再起動時は所有者の署名付き受信記録を自動検証して同じGenesisとジャーナルを再利用します。
- モデル名、seed、SHA-256から実際の初期重みを「推測」する処理は入れていません。暗号学的に正しい自動同期にしています。

## 使用手順（Mac × Colab）

1. **Mac側もv150.9に更新**してください。Mac GUIで既存のルームを選択して学習を開始します。
2. Colabにv150.9完全版をアップロードし、同梱する `KCIA_v150_9_Colab_AUTO_Genesis_WAN_Test.ipynb` を実行します。
3. GUIの参加リンクだけ入力します。ハッシュ確認、手動 `.fstate` アップロード、seed照合の入力は不要です。
4. Colabのログでは `GENESIS AUTO-SYNC: signed HELLO accepted in read-only bootstrap mode`、`received signed archive`、`owner-attested state pinned locally; restarting`、`SIGNED HELLO OK` を確認してください。

## 安全上の制約

- 旧・再開済みジャーナル（過去の署名済み更新、`initial_ready=1`）は変更しません。元の状態を勝手に上書きしたりGenesisを付け替えません。
- ルーム所有者の正規鍵が現存しない場合、手元にあるアーカイブだけから信頼できる署名を再作成しません。
- 現段階は `.fstate` + `--auto-state` のGUIルームが対象です。ストリーミングベース、シャードベース、世代切替後の特殊な状態の初期値自動同期は対象外です。
- **Mac–Colab間の実機WAN同期はまだ未確認**です。TURN・ICE・DTLSが通っても、署名付き同期と学習済みsnapshotの確認が必要です。
- 所有者の鍵や既存のジャーナル、保存済みcheckpointは削除しないでください。

## 検証

`tests/test_v1509_owner_genesis_autosync.py` にGenesis改変・所有者署名・ハンドシェイク・小規模 `.fstate` の実転送・分離ジャーナル・再起動時の復元を含む回帰テストを追加しました。
