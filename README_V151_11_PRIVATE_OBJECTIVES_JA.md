# KCIA v151.11 — ピア別学習目的の追加

TRAINING → 個別データセットを編集。Causal LMのルームに SFT/RL の共有データセットがない場合も「自分のデータセット」を選択し、個別に有効化できます。RL既定なしの場合は PPO/GRPO を選択できます。HF（コミットSHA固定）またはローカルJSONLを使用。デフォルトは従来のルーム既定（なければOFF）で、データセットは明示的に選択してください。ANNAは引き続きデフォルトONです。

保存後は接続中のTrainerを正常に切断し、起動してください。一時停止・再開では設定を変更しません。既存のPTルームでローカルSFT/RLを開始しても、manifestや署名済みActor genesis、Journal形式を変更しません。データセットやローカル学習目的はピアの設定に留まり、`--peer-local-objectives` でTrainerに伝達されます。共有済みRL方式や分散Critic・Trajectoryの署名済み設定は維持します。旧形式の署名済みmixed sidecarのみでポリシーが定義されているルームは従来の制約を維持します。

PPOからGRPO/PT/SFTのみへ切り替え、互換性のないローカルpaired checkpointが存在する場合は、署名済みActorの再構成後にworking/pairedファイルを同じディレクトリへ `.objective-change-*.bak` として退避します。未公開のローカル更新・optimizer状態は復元しません。署名済み学習履歴は削除しません。退避ファイルは必要に応じて利用者が管理してください。

検証: Linux CPU、Chromium headless、モックTrainer起動、既存ポリシー・ANNA回帰。実際のWAN/GPU/Hub長期学習は未検証。
