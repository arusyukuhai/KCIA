<p align="center"><img src="web/assets/kcia.svg" alt="KCIA" width="260"></p>
<h1 align="center">団結するってことは、革新の王道なんだ。</h1>
<p align="center">P2P分散学習プラットフォーム。自分のPCからモデルの学習に参加できます。</p>
<p align="center"><a href="https://kcia.tech">公式サイト</a> · <a href="https://github.com/arusyukuhai/KCIA/releases">ダウンロード</a> · <a href="docs/INDEX.md">ドキュメント</a> · <a href="README_EN.md">English</a></p>
<p align="center"><img src="docs/images/kcia-training.webp" width="920" alt="KCIAの学習画面。損失の推移、学習設定、ローカル学習の統計を表示"><br><sub>旧バージョンの実際の学習画面</sub></p>

## KCIAとは

KCIAは言語モデルの分散学習を行う研究用ソフトウェアです。参加者が各端末でモデルを学習し、署名付きの更新をP2Pネットワークで交換します。既存の学習ルームに参加することも、Hugging Faceのモデルから新しいルームを作ることもできます。

- PT・SFT・PPO・GRPO、LoHA／LoRAによる学習
- WebRTCによる通信、署名付きGossip、チェックポイント同期・再接続復旧
- GUIによるモデル一覧、学習指標、個別データセット、評価、ネットワークの確認
- 端末のメモリ予算や通信間隔、ディスク使用量に応じた制御

## ダウンロード

[GitHub Releases](https://github.com/arusyukuhai/KCIA/releases) から対象OSの配布物を取得してください。

| OS | 学習デバイス | 配布物 |
| --- | --- | --- |
| Windows x64 | 対応NVIDIA GPUでCUDA 12.8、またはCPU | `*-windows-x64-setup.exe` のみ（オンライン） |
| macOS (Apple Silicon) | MPS／CPU | `*-macos-arm64.dmg` |
| Linux・Colab | PyTorchの対応デバイス | ソース起動 |

Windowsは `*-windows-x64-setup.exe` だけをダウンロードして実行します。インターネット接続が必要です。インストーラーが同じリリースのランタイムを取得し、サイズとSHA-256を検証して起動します。`*-runtime.exe` と `*-runtime-*.bin` は自動取得用の資材で、手動ダウンロードは不要です。旧分割版では従来どおりEXEと全BINを取得してください。WebView2と、GPUを使用する場合は対応NVIDIAドライバーが必要です。PythonやCUDA Toolkitの別途導入は不要です。旧CPU専用版からCUDA版へ移行する場合は、新しいインストーラーが必要です。CUDA版は検証中であり、実機動作はまだ保証できません。

macOSはDMGを開き、KCIAをApplicationsへ移動します。プレビュー版は未署名・未公証の場合があるため、リリースノートを確認してください。

## 学習を始める

1. **MODELS** で学習ルームを選択するか、**NEW MODEL** で作成します。
2. **TRAINING** と **DATASETS** で端末ごとの学習設定を確認します。
3. **開始／再開** を押し、Loss、ローカルステップ、ネットワークの状態を確認します。
4. **EVAL** で利用可能なチェックポイントを評価します。

## ソースから起動

Python 3.12と端末に適したPyTorchを用意します。CUDA版は[PyTorch公式の導入ガイド](https://pytorch.org/get-started/locally/)を参照してください。

```sh
git clone https://github.com/arusyukuhai/KCIA.git
cd KCIA
python -m pip install -r requirements-patches.txt -r requirements-gui.txt -r requirements-eval.txt 'transformers<5'
python kcia.py
```

CLIは `python -m patchlib.cli --help`。Colabは[ノートブック](notebooks/KCIA_Cloudflare_Mac_Colab.ipynb)を参照してください。

## 技術資料

| 内容 | 資料 |
| --- | --- |
| クイックスタート | [学習の手順](docs/guides/QUICKSTART_JA.md) |
| WAN接続・Colab | [WANパイロット](README_WAN_PILOT_JA.md) |
| 安全性・資源制御 | [参加端末の保護](docs/guides/PARTICIPANT_SAFETY_JA.md) |
| トラブルシューティング | [GUIの問題](docs/guides/README_GUI_TROUBLESHOOTING.md) |
| コード構成 | [ソースマップ](docs/SOURCE_LAYOUT_JA.md) · [資料一覧](docs/INDEX.md) |
| 配布と更新 | [署名済み配布](README_V151_16_SIGNED_RELEASE_JA.md) · [自動更新](README_V151_15_AUTO_UPDATE_JA.md) |
| 過去の変更 | [旧README・更新履歴](README_HISTORY.md) |

KCIAはPublic Alphaの研究実装です。長時間学習の安定性、分散学習の収束、悪意あるピアへの完全な耐性を保証するものではありません。重要なデータはバックアップしてください。不具合は[Issues](https://github.com/arusyukuhai/KCIA/issues)へ。OS、PyTorchの版、GPU、再現手順とログを添えていただけると助かります。秘密鍵やトークン、非公開データは投稿しないでください。
