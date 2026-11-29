# KCIA v150.64 — ローカルGRPO / チャットEval

ベース: v150.63 (Adaptive Gossip)。既存のPPOとPT/SFT、帯域制御は維持します。

## GRPO

NEW MODELの学習設定、または新規ルームのTRAINING → Mixed learningのRLをONにし、RL algorithmでGRPOを選択します。Group sizeは2〜8、既定4です。従来のPPOデータセット欄をRL用として共用し、promptとreferenceの列を指定します。公開ルーム作成は従来どおりリビジョン固定のHFデータセットを使用します。ローカルデータのCLI学習ではJSONLを使用できます。

```json
{"prompt":"1+1 =", "reference":"2"}
```

CLIの学習コマンドに追加するオプション:

```bash
--rl-algorithm grpo --grpo-group-size 4 --ppo-jsonl /path/to/rl.jsonl --ppo-reward token_match --ppo-max-tokens 32 --ppo-clip 0.2 --ppo-kl-coef 0 --ppo-reuse 1
```

PT/SFTを併用可能。RL係数は既存の --ppo-weight を共用します。初期版では同時にPPOとGRPOを選択できません。GRPOは同じActorロック内で同一方策からG個を順次サンプリングし、報酬の平均・母標準偏差からグループ相対Advantageを計算します。生成時の各トークンlog probabilityを保持し、応答のみのクリップ付き重要度比損失を計算、1応答ずつbackwardします。参照モデルを別途ロードしないbeta=0版で、Criticも作成しません。各グループは一度だけ学習に使用。全報酬同値の場合はGRPOから勾配を追加しません。LoHA/LoRA更新のみ従来のP2P経路へ送信し、生成結果の分散集約は行いません。参照テキストのexact（前後の空白を除く）またはtoken_match（位置一致）に対応。数学的同値判定や外部Reward Modelは未実装。既存のPPOルームの学習ポリシーは変更せず、GRPO用に新しいルームを作成してください。

## Eval

既存の会話履歴UIを、会話欄の下に入力・送信・中止を置くチャット形式へ変更しました。モデルのネイティブchat_templateを優先し、特殊トークンを二重付与しません。EOS、登録済みのChatML/Llama/Gemma等のターン境界、テンプレート上の既知の複数トークン境界を利用し、生成結果から境界以降を除去します。ネイティブテンプレートがない場合はSystem/User/Assistant形式の文章補完とし、次の役割への切り替わりで停止します。全モデルの独自テンプレートに対応する保証はありません。Live Evalと保存済み重みを使うEvalの両方に適用。Live Evalは従来どおりモデル書き出しなし。生成待機/トークン数を会話内に表示しますが、文字単位のストリーミングは未実装です。

## 検証

Linux CPU、PyTorch 2.10.0+cpu、ネットワークやTransformersモデルを模擬したテストを含む対象82件PASS。新規テスト5件。実際のQwen/Gemma/Llama、Mac MPS、CUDA、WANでのGRPO収束やGUI描画は未検証です。新規GRPOテストでは固定サンプルを使って非ゼロActor勾配、Optimizer更新、Critic非生成を確認しました。性能改善や収束は保証しません。
