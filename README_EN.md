<p align="center">
  <img src="web/assets/kcia.svg" alt="KCIA" width="260">
</p>

<h1 align="center">Train language models together.</h1>

<p align="center">Peer-to-peer training for language models.<br>Join a shared model, contribute your compute, and follow its progress from your desktop.</p>

<p align="center">
  <a href="https://kcia.tech">Website</a> · <a href="https://github.com/arusyukuhai/KCIA/releases">Download</a> · <a href="docs/INDEX.md">Documentation</a> · <a href="README.md">日本語</a>
</p>

<p align="center"><img src="docs/images/kcia-training.webp" alt="KCIA desktop training interface with loss history, local training metrics and configuration" width="920"><br><sub>Training view from an earlier KCIA build.</sub></p>

## What is KCIA?

KCIA is an experimental distributed training platform. Participants perform local optimization on their own devices and exchange signed parameter updates over a peer-to-peer network. You can join an existing training room or create a new one around a Hugging Face model.

- **Training:** pretraining (PT), supervised fine-tuning (SFT), PPO and GRPO, with LoHA/LoRA adapters.
- **Networking:** WebRTC peer connections, WSS signaling, signed gossip, checkpoint synchronization and reconnection recovery.
- **Desktop:** model discovery, training metrics, local dataset selection, evaluation and network diagnostics.
- **Resource management:** adaptive communication intervals, device memory budgets and storage safeguards.

## Download and install

Get the installer from [GitHub Releases](https://github.com/arusyukuhai/KCIA/releases). Check the release notes before downloading: older Windows builds are CPU-only, and preview builds may be unsigned.

| Platform | Accelerator | Installer |
| --- | --- | --- |
| Windows x64 | NVIDIA CUDA 12.8 (compatible GPU and driver), CPU fallback | `KCIA-*-windows-x64-setup.exe` (standalone, offline) |
| macOS Apple Silicon | Metal / MPS, CPU fallback | `KCIA-*-macos-arm64.dmg` |
| Linux / Colab | Depends on installed PyTorch | Run from source; see [WAN setup](README_WAN_PILOT_JA.md) |

Windows: download and run the standalone `*-windows-x64-setup.exe`. The Python and PyTorch/CUDA runtime is bundled; no additional installer payloads are downloaded. For older online or split releases, follow their corresponding release notes. WebView2 and, for CUDA, a compatible NVIDIA driver are required. Installing missing prerequisites and using online model or P2P features may require Internet access. Python and a separate CUDA Toolkit are not required. If upgrading from a CPU-only build, install the new package; source updates do not replace PyTorch.

macOS: open the DMG and move KCIA to Applications. The native package targets Apple Silicon.

The CUDA package is under validation. A compatible NVIDIA driver and a successful GPU test are still required to establish real hardware support.

## Get started

1. Open **MODELS** and select a room, or use **NEW MODEL** to create one.
2. Review the model, dataset and local resource settings in **TRAINING** / **DATASETS**.
3. Select **Start / Resume**. Monitor loss, token accuracy, local steps and network activity.
4. Use **EVAL** to evaluate or chat with the available model checkpoint.

## Run from source

Use Python 3.12 and install the PyTorch build appropriate for your device first. For CUDA-enabled Windows or Linux, follow the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

```sh
git clone https://github.com/arusyukuhai/KCIA.git
cd KCIA
python -m pip install -r requirements-patches.txt -r requirements-gui.txt -r requirements-eval.txt 'transformers<5'
python kcia.py
```

For command-line workflows, run `python -m patchlib.cli --help`. For remote training see the [Colab notebook](notebooks/KCIA_Cloudflare_Mac_Colab.ipynb).

## How training works

```mermaid
flowchart LR
    A[Peer A: local training] <-->|Signed updates| B[Peer B: local training]
    B <-->|Signed updates| C[Peer C: local training]
    C <-->|Signed updates| A
    S[WSS signaling / TURN] -.-> A
    S -.-> B
    S -.-> C
```

Each peer trains locally, exchanges updates, and maintains recoverable state. The signaling service coordinates connectivity; TURN may relay encrypted WebRTC traffic. Model weights and private signing keys are not uploaded to the signaling service as a model repository. Signed updates authenticate the sender and integrity of data; they do not by themselves prove that an update is benign or that learning will converge.

## Documentation

| Topic | Guide |
| --- | --- |
| First training session | [Quick start](docs/guides/QUICKSTART_JA.md) |
| WAN and Colab | [WAN pilot](README_WAN_PILOT_JA.md) · [VPS setup](deploy/vps/README_CLOUDFLARE_JA.md) |
| Security and resource limits | [Participant safety](docs/guides/PARTICIPANT_SAFETY_JA.md) |
| Desktop troubleshooting | [GUI troubleshooting](docs/guides/README_GUI_TROUBLESHOOTING.md) |
| Architecture and implementation | [Source layout](docs/SOURCE_LAYOUT_JA.md) · [Documentation index](docs/INDEX.md) |
| Release engineering | [Signed releases](README_V151_16_SIGNED_RELEASE_JA.md) · [Updater](README_V151_15_AUTO_UPDATE_JA.md) |
| Earlier changes | [Previous README and release notes](README_HISTORY.md) |

## Project status

KCIA is research software in public alpha. Long-running WAN convergence, adversarial robustness, compatibility with every model and recovery from every hardware failure are not guaranteed. Back up important checkpoints and keep enough disk space available. Report reproducible issues with the OS, PyTorch version, accelerator and relevant logs via [GitHub Issues](https://github.com/arusyukuhai/KCIA/issues). Do not include access tokens, private keys or private training data.
