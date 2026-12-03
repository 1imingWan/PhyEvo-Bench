# PhyEvo-Bench

Code for PhyEvo-Bench and History-Guided State Rectification (HSR).

PhyEvo-Bench evaluates whether object states evolve in a physically plausible way under **State Persistence (SP)** and **Interaction Evolution (IE)**.

[Project Page](https://1imingwan.github.io/phyevo/) · [Dataset](https://huggingface.co/datasets/limingwan/PhyEvo-Bench)

## Installation

```bash
git clone https://github.com/1imingWan/PhyEvo-Bench.git
cd PhyEvo-Bench
conda create -n phyevo python=3.10 pip -y
conda activate phyevo
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Validated configuration for both workflows:

| Component | Version / configuration |
| --- | --- |
| Operating system | Ubuntu 26.04.1 LTS (Linux) |
| GPU | NVIDIA GeForce RTX 4060 Ti, 16 GB VRAM |
| NVIDIA driver | 580.178.04 |
| Python | 3.10.22 |
| PyTorch / torchvision | 2.6.0+cu124 / 0.21.0+cu124 |

Both workflows use the same `phyevo` Conda environment and [`requirements.txt`](requirements.txt).

## Quick Start

### Predictive world models

We use **DDLP** and **G-SWM** as examples to quickly run evaluation and HSR. Other predictive models can follow the same workflow with their corresponding prediction and state interfaces. The predictive HSR implementation is in [`predictive_models/hsr`](predictive_models/hsr).

#### 1. Data and model weights

Accept the access conditions on the [dataset page](https://huggingface.co/datasets/limingwan/PhyEvo-Bench), then run:

```bash
hf auth login
python scripts/prepare_data.py
```

If `SP.tar` and `IE.tar` are already downloaded, use `python scripts/prepare_data.py --archives /path/to/archives`.

See [Model Weights](configs/model_weights.md) for official download links and checkpoint paths.

#### 2. Run evaluation and HSR

```bash
python scripts/quick_start.py --model ddlp
python scripts/quick_start.py --model gswm
```

Each command automatically evaluates the baseline and HSR on both SP and IE, saving `results.csv` and `results.md` under `runs/<model>/`.

For a short check, add `--max-pairs 2`. Use `--data-root /path/to/data` for a different data location and `--output /path/to/new_run` to save a new run.

### Generative world models

To quickly demonstrate HSR correction, we cache the initial noise, historical reference latents and statistics, sampling coefficients, and per-step model predictions. This allows users to recompute HSR and sampling updates and generate corrected videos with only the original VAE, without loading the full generator, SAM3, or MYRIAD.

For other generative models, download the corresponding model weights along with the SAM3 and MYRIAD weights to localize objects, predict trajectories, and prepare historical references. Then adapt the HSR implementation to the model’s state representation and sampling procedure to generate corrected videos.

#### 1. Cached data and VAE

The commands below automatically download the cached example data and extract them to `data/generative/<case>/trace/`.

HSR and sampling operate in latent space, so the resulting latents still need to be decoded into video. Download the VAE from the [official Skywork model repository](https://huggingface.co/Skywork/SkyReels-V2-T2V-14B-540P/blob/7031b32f2537572c1da0ce4de2b36ca69cb489f0/Wan2.1_VAE.pth) to decode them into corrected videos. Both examples share the same VAE.

#### 2. Run HSR and export videos

Accept the [dataset access conditions](https://huggingface.co/datasets/limingwan/PhyEvo-Bench), then run:

```bash
hf auth login
python scripts/generative_demo.py --case ie_examples --vae /path/to/Wan2.1_VAE.pth
python scripts/generative_demo.py --case sp_examples --vae /path/to/Wan2.1_VAE.pth
```

Each command recomputes HSR and sampling, then decodes the result with your local VAE. The corrected video is saved to `runs/generative/<case>/corrected.mp4`. For an already extracted package, replace `--case ...` with `--trace /path/to/ie_examples/trace`.

The erroneous videos to be corrected are in `generative_models/original_videos`.

## Acknowledgments

We thank the authors and developers of all models evaluated in PhyEvo-Bench:

- **Predictive models:** DDLP, G-SWM, OCVP-Seq, SAVi + Transformer, SlotFormer, V-JEPA 2 (ViT-G and ViT-L), VideoMAE-V2, and DINO-Foresight.
- **Generative models:** Wan2.2, HunyuanVideo, CogVideoX1.5-5B, SkyReels-V2, LTX-Video, Alice, Jimeng3.0, Kling 3.0, and Hailuo2.3.

We also thank the SAM3 and MYRIAD teams for the tools used in HSR. This repository incorporates code from [DDLP](https://github.com/taldatech/ddlp), [G-SWM](https://github.com/zhixuan-lin/G-SWM), and [SkyReels-V2](https://github.com/SkyworkAI/SkyReels-V2). Their original [MIT](predictive_models/ddlp/LICENSE), [GPL-3.0](predictive_models/G-SWM/LICENSE), and [SkyReels-V2 license](generative_models/skyreels/LICENSE) notices are retained. Model weights retain their upstream terms.
