# PedestrianDiffusion

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11.0-blue.svg)](https://pytorch.org/)

## Overview

<p align="center">
  <img src="docs/figures/architecture_overview.png" alt="PedestrianDiffusion architecture overview" width="720">
</p>
<p align="center"><em>PedestrianDiffusion maps IMU windows to dense motion states.</em></p>

**PedestrianDiffusion (PD)** is a spectral noise-conditioned diffusion framework
for dense pedestrian inertial motion estimation. Given a finite window of
consumer-grade MEMS IMU samples, PD predicts a **dense frame-wise linear
velocity** and **Euler-angle rate** sequence. Observations and target states are
transformed with the short-time Fourier transform (STFT), and a conditional
denoising network reconstructs the motion state under spectral, temporal,
accumulated-motion, and directional constraints (dual-domain consistency).

Key properties (from the paper):

- **Dense output**: velocity and Euler-angle rate for every predicted frame
  (100 frames per inference block), not a single per-window displacement.
- **Gravity-aligned inputs**: the reported accuracy characterizes externally
  gravity-aligned IMU data (dataset-provided orientation from VICON/Tango/
  ARCore/VIO). PD is intended for systems that provide a reliable
  gravity-aligned frame. The paper's "+ EKF alignment" rows are an ablation in
  which the dataset-provided *orientation* is replaced at test time by an EKF
  gravity estimate initialized from the first reference orientation; the EKF is
  **not** applied to PD's final output — PD's dense velocity/Euler-rate output
  is the final output in all rows.
- **Efficiency**: 37.26 M parameters; on a Raspberry Pi 5 the exported
  denoiser forward pass takes 212.3 ms per 100-frame block (amortized
  2.12 ms per state; a lower bound, excluding STFT preprocessing and inverse
  reconstruction).

## Scope of this release

- Implemented datasets: **RoNIN**, **RoNINs** (RoNIN Seen + Unseen), and
  **RIDI**, selected with `-d` (see [Training](#training)). Data loading uses
  the official RoNIN/RIDI loaders bundled in `utils/ronin/source/`.
- **OxIOD** and **TLIO** are excluded because of organizational authorization
  restrictions. Experiments on those datasets are reported in the paper but are
  not part of this release.
- Baseline replications (IoNet, RoNIN-ResNet/LSTM/TCN, TLIO, LLIO, DeepILS)
  are **not** included; baseline rows in the benchmark tables below are quoted
  verbatim from the paper.

## Paper benchmark (Tables I, II, III)

All numbers are quoted verbatim from the paper (mean ± std over test sequences;
entries without ± are single reported values). Lower ATE/RTE are better; TLR
closer to 1 is better; higher MCS is better. **Ox-V** = OxIOD (VICON),
**Ox-T** = OxIOD (Tango), **RoNIN-U** = RoNIN Unseen; "Out." lists each
method's native output (v = velocity, θ = orientation, σ = uncertainty,
θ̇ = Euler-angle rate).

### Table I — PD vs. reproduced baselines and ablations on RoNIN (controlled 3-D protocol)

| Method | Seen ATE (m) ↓ | Seen RTE ↓ | Seen TLR → 1 | Seen MCS ↑ | Unseen ATE (m) ↓ | Unseen RTE ↓ | Unseen TLR → 1 | Unseen MCS ↑ |
|---|---|---|---|---|---|---|---|---|
| *Baseline comparison* ||||||||
| IONet-based (AAAI'18) | 5.11 ± 2.03 | 2.75 ± 1.32 | 0.98 ± 0.04 | — | 6.13 ± 4.46 | 4.04 ± 1.69 | 0.91 ± 0.08 | — |
| RoNIN-ResNet (ICRA'20) | 4.14 ± 2.00 | 2.38 ± 1.28 | 0.97 ± 0.03 | — | 5.91 ± 3.24 | 3.79 ± 1.64 | 0.91 ± 0.07 | — |
| RoNIN-TCN (ICRA'20) | 4.75 ± 2.25 | 2.80 ± 1.33 | 1.27 ± 0.16 | 0.58 ± 0.57 | 5.57 ± 3.59 | 4.12 ± 2.05 | 1.25 ± 0.17 | 0.52 ± 0.60 |
| RoNIN-LSTM (ICRA'20) | 4.47 ± 1.93 | 2.93 ± 1.41 | 1.27 ± 0.14 | 0.54 ± 0.58 | 6.18 ± 2.66 | 4.43 ± 2.11 | 1.24 ± 0.17 | 0.49 ± 0.60 |
| TLIO (RA-L'20) | 3.78 ± 1.78 | 2.56 ± 1.26 | 0.95 ± 0.03 | — | 4.90 ± 2.88 | 4.00 ± 1.87 | 0.89 ± 0.07 | — |
| LLIO (IoT-J'23) | 4.66 ± 2.03 | 3.42 ± 1.50 | 0.92 ± 0.06 | — | 6.14 ± 3.76 | 4.77 ± 2.38 | 0.84 ± 0.10 | — |
| *Ablations and controls* ||||||||
| PD Regression + Gaussian | 3.37 ± 1.51 | 2.16 ± 1.28 | 1.00 ± 0.03 | 0.78 ± 0.45 | 5.36 ± 3.73 | 3.76 ± 1.87 | 0.94 ± 0.08 | 0.73 ± 0.49 |
| PD Time Regr. | 3.48 ± 1.66 | 2.31 ± 1.20 | 0.97 ± 0.03 | 0.79 ± 0.44 | 5.14 ± 3.80 | 3.67 ± 1.80 | 0.91 ± 0.06 | 0.76 ± 0.47 |
| PD Regression | 3.74 ± 1.56 | 2.42 ± 1.32 | 1.02 ± 0.04 | 0.79 ± 0.44 | 5.69 ± 4.06 | 3.91 ± 2.02 | 0.96 ± 0.09 | 0.75 ± 0.46 |
| PD Time | 3.29 ± 1.41 | 2.25 ± 1.17 | 0.97 ± 0.03 | 0.79 ± 0.44 | 5.08 ± 2.55 | 3.69 ± 1.74 | 0.91 ± 0.06 | 0.76 ± 0.46 |
| *Main model* ||||||||
| **PD (Ours)** | **3.17 ± 1.32** | **2.24 ± 1.23** | **0.99 ± 0.03** | **0.80 ± 0.44** | **4.82 ± 3.24** | **3.71 ± 1.76** | **0.93 ± 0.07** | **0.76 ± 0.46** |

### Table II — Joint multi-dataset benchmark (one jointly trained model on OxIOD, RIDI, RoNIN, TLIO)

Per-subset columns report ATE; the pooled columns report ATE, one-minute RTE,
and TLR. Bold marks the best mean in each column among the reproduced baselines
and the main PD model (the EKF-aligned variant is an ablation, not a
competitor). OxIOD and TLIO rows are quoted for completeness but those datasets
are not part of this release (see [Scope](#scope-of-this-release)).

*Position benchmark (ATE in m)*

| Method | Out. | Ox-V | Ox-T | RIDI | RoNIN | RoNIN-U | TLIO | ATE ↓ (total) | RTE ↓ (total) | TLR → 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| IONet-based (AAAI'18) | v, θ | 2.00 ± 1.89 | 1.92 ± 1.05 | 1.75 ± 0.88 | 4.50 ± 2.31 | 5.76 ± 3.55 | 1.83 ± 1.25 | 3.53 ± 2.88 | 2.51 ± 1.97 | 0.94 ± 0.08 |
| RoNIN-ResNet (ICRA'20) | v | 3.18 ± 4.04 | 2.53 ± 1.36 | 1.57 ± 0.55 | 4.05 ± 1.81 | 5.40 ± 4.22 | 1.76 ± 1.31 | 3.32 ± 2.99 | 2.34 ± 1.87 | 0.92 ± 0.08 |
| RoNIN-LSTM (ICRA'20) | v | 0.95 ± 0.66 | 1.61 ± 0.19 | 2.14 ± 1.08 | 4.25 ± 2.14 | 5.22 ± 3.13 | 1.70 ± 1.32 | 3.31 ± 2.60 | 2.51 ± 2.02 | 1.36 ± 0.22 |
| RoNIN-TCN (ICRA'20) | v | 1.65 ± 1.19 | 2.43 ± 0.06 | 2.02 ± 0.88 | 4.88 ± 2.66 | 6.17 ± 3.86 | 2.08 ± 1.45 | 3.84 ± 3.11 | 2.66 ± 2.09 | 1.26 ± 0.17 |
| TLIO (RA-L'20) | v, σ | 1.86 ± 2.40 | **1.57** ± 0.72 | 1.66 ± 0.69 | 3.87 ± 1.87 | 5.05 ± 2.77 | 1.48 ± 1.30 | 3.06 ± 2.43 | 2.37 ± 1.96 | 0.91 ± 0.08 |
| LLIO (IoT-J'23) | v, σ | 2.21 ± 3.09 | 3.85 ± 0.53 | 2.20 ± 1.25 | 4.67 ± 1.96 | 6.06 ± 3.69 | 2.21 ± 1.56 | 3.86 ± 2.91 | 2.99 ± 2.16 | 0.89 ± 0.11 |
| **PedestrianDiffusion (Ours)** | v, θ̇ | **0.56 ± 0.20** | 1.60 ± 0.88 | **1.38 ± 0.79** | **3.02 ± 1.40** | **4.79 ± 2.79** | **1.21 ± 1.24** | **2.61 ± 2.30** | **2.02 ± 1.91** | **0.97 ± 0.06** |
| PedestrianDiffusion + EKF alignment | v, θ̇ | 0.73 ± 0.52 | 1.73 ± 0.96 | 1.35 ± 0.77 | 3.08 ± 1.45 | 4.97 ± 2.86 | 1.30 ± 1.26 | 2.70 ± 2.36 | 2.05 ± 1.91 | 0.97 ± 0.06 |

*Orientation benchmark (ATE in rad)*

| Method | Out. | Ox-V | Ox-T | RIDI | RoNIN | RoNIN-U | TLIO | ATE ↓ (total) | RTE ↓ (total) | TLR → 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| IONet-based (AAAI'18) | θ | 2.13 ± 0.21 | 2.17 ± 0.01 | 2.11 ± 0.12 | 2.28 ± 0.10 | 2.27 ± 0.07 | 2.06 ± 0.24 | 2.18 ± 0.18 | 2.04 ± 0.38 | 2.15 ± 1.62 |
| **PedestrianDiffusion (Ours)** | v, θ̇ | **0.59 ± 0.48** | **1.54 ± 0.34** | **0.13 ± 0.05** | **2.24 ± 0.11** | **2.26 ± 0.09** | **0.12 ± 0.06** | **1.26 ± 1.05** | **1.21 ± 0.99** | **0.92 ± 0.07** |
| PedestrianDiffusion + EKF alignment | v, θ̇ | 0.60 ± 0.47 | 1.51 ± 0.41 | 0.12 ± 0.05 | 2.22 ± 0.11 | 2.25 ± 0.10 | 0.13 ± 0.05 | 1.25 ± 1.04 | 1.21 ± 0.99 | 0.92 ± 0.07 |

As reported in the paper: PD lowers pooled position ATE by **14.7%** and
one-minute RTE by **13.7%** relative to the best reproduced baseline for each
metric. Replacing the dataset-provided orientation at test time with an EKF
gravity estimate (initialized from the first reference orientation, gain
g = 10⁻²) increases pooled position ATE from 2.61 to 2.70 m (3.4%); the EKF is
used only to supply the gravity-aligned input frame, not to post-process PD's
output.

### Table III — PD vs. published planar methods on RoNIN (2-D position space)

| Method | Native output | Output granularity | Seen ATE (m) ↓ | Seen RTE (m) ↓ | Unseen ATE (m) ↓ | Unseen RTE (m) ↓ |
|---|---|---|---|---|---|---|
| CTIN (AAAI'22)\* | v, σ | single state | 4.62 | 2.81 | 5.61 | 4.48 |
| DiffusionIMU (IJCAI'25)\* | v, σ | single state | 3.64 | 2.72 | 5.27 | 4.31 |
| EqNIO (ICLR'25)† | v, σ | single state | 3.45 | 2.78 | **4.57** | 4.26 |
| DeepILS (IoT-J'25)‡ | Δp | 1/200 samples | 4.29 ± 1.92 | 6.02 ± 3.52 | 6.73 ± 4.22 | 9.95 ± 7.12 |
| **PD (ours)** | v, θ̇ | 100/100 samples | **3.17** | **2.24** | 4.82 | **3.71** |
| **PD gain versus best prior** | — | — | **+8.1%** | **+17.6%** | −5.5%\* | **+12.9%** |

\* Values taken from the original papers; included only as contextual references.
† EqNIO values reproduced using its official codebase and released weights.
‡ DeepILS reproduced from its official implementation; a 200-sample input
produces one planar displacement vector (not dense frame-wise output).
The −5.5% entry is a regression, not a gain: PD's unseen ATE (4.82 m) is 5.5%
higher than EqNIO's (4.57 m). Relative gain is
100·(E_best prior − E_PD)/E_best prior per column.

## Repository layout

```text
.
├── trainScript.py            # single entry point: training + evaluation
├── config.json               # default hyperparameters (auto-exposed as CLI flags)
├── envsetup.sh               # interactive conda environment installer (zsh)
├── utils/
│   ├── parser.py             # CLI/config parsing and overrides
│   ├── data/                 # datamodule + official RoNIN/RIDI loaders
│   ├── ronin/                # upstream RoNIN loaders (source/) and split lists (lists/)
│   ├── mmodules/             # PedestrianDiffusion, VAESpectrum, diffusion modules
│   ├── mloss/               # loss functions
│   └── mcallbacks/           # Lightning callbacks (checkpointing, metrics)
├── weight/                   # pretrained checkpoints (git-ignored, see below)
├── datasets/                 # place RoNIN/RIDI data here (git-ignored)
├── cache/                    # runtime feature/CLIP cache (git-ignored, created on first run)
└── logs_PDFamily/            # TensorBoard logs + checkpoints (git-ignored, created on first run)
```

## Environment setup

Prerequisites: **zsh**, **conda/mamba**, and (for GPU mode) an NVIDIA driver.

`envsetup.sh` is an interactive installer written for **zsh**; it prompts you to
choose **1) CUDA** or **2) CPU-only**, then creates a conda environment named
`diffusion_202605post1` with **Python 3.13** and installs:

- **CUDA mode**: CUDA toolkit 13.2, PyTorch 2.11.0 (+ torchvision 0.26.0,
  torchaudio 2.11.0) built for cu132, the full RAPIDS 26.04 stack (cuDF,
  cuML, cuGraph, ...), `mamba_ssm` and `causal_conv1d` wheels, plus general
  dependencies (transformers, lightning, wandb, onnx, ...). This is a large
  download.
- **CPU mode** (option 2): CPU-only PyTorch 2.11.0 and general dependencies;
  RAPIDS and the Mamba/causal-conv1d CUDA kernels are skipped. Suitable for
  Raspberry Pi or machines without an NVIDIA GPU.

```shell
zsh envsetup.sh        # or: source envsetup.sh (requires zsh + conda on PATH)
```

If the environment already exists, the script asks whether to recreate it. On
failure it removes the partial environment automatically.

## Datasets

The paper evaluates on four pedestrian inertial datasets. This release
implements loaders for **RoNIN** and **RIDI** only; **OxIOD** and **TLIO** are
excluded because of organizational authorization restrictions (see
[Scope](#scope-of-this-release)).

| Dataset | Source |
|---|---|
| RoNIN | Wang et al., ICRA 2020 — [doi:10.20383/102.0543](https://doi.org/10.20383/102.0543) |
| RIDI | Yan, Shan & Furukawa, ECCV 2018 — [Kaggle](https://www.kaggle.com/datasets/kmader/ridi-robust-imu-double-integration) |
| OxIOD | Chen et al., 2018 — [arXiv:1809.07491](https://arxiv.org/abs/1809.07491), [request form](https://forms.gle/wjE7u5AonoyyrgXJ7), project page [deepio.cs.ox.ac.uk](http://deepio.cs.ox.ac.uk/) |
| TLIO | Liu et al., RA-L 2020 — [arXiv:2007.01867](https://arxiv.org/abs/2007.01867), [dataset release](https://drive.google.com/file/d/14YKW7PsozjHo_EdxivKvumsQB7JMw1eg/view?usp=share_link), project page [cathias.github.io/TLIO](https://cathias.github.io/TLIO/) |

Download the datasets and organize them under `datasets/` as follows. RoNIN and
TLIO ship with default train/val/test split lists; for RIDI (and OxIOD), copy
the train, val, and test list files into the dataset directory:

```text
datasets/
├── RoNIN/                          # loaders read the bundled split lists
│   ├── Data/                        #   from utils/ronin/lists/ — nothing
│   ├── lists/                        #   to copy here
│   ├── CITATION.txt
│   ├── LICENSE.txt
│   ├── README.txt
│   └── ...
├── RIDI/
│   ├── datasets/
│   │   └── data_publish_v2/          # RIDI raw sequences
│   ├── train_list.txt                # you provide these list files
│   ├── val_list.txt
│   └── test_list.txt
├── TLIO/                             # paper-only (excluded from this release)
│   └── tlio_golden/
└── OxIOD/                              # paper-only (excluded from this release)
    ├── datasets/
    └── lists/
        ├── train_list.txt
        ├── val_list.txt
        └── test_list.txt
```

Notes:

- The RoNIN train/val/test (seen and unseen) split lists are **bundled** in
  `utils/ronin/lists/` and loaded from there; only the raw `Data/` directory
  under `datasets/RoNIN/` is needed.
- Decoded sequences are cached under `cache/ronin_minimal/` and CLIP assets
  under `cache/` on first run; these directories are created automatically.

## Pretrained weights

Pretrained weights are distributed as **GitHub Release assets** (no Google
Drive required). The release contains:

| Asset | Description |
|---|---|
| `RoNIN_sole_weight.ckpt` | Full PedestrianDiffusion checkpoint trained on RoNINs (RoNIN Seen + Unseen) |
| `hybrid_weight.ckpt` | Full PedestrianDiffusion checkpoint trained on the hybrid set (RoNIN + RIDI + OxIOD + TLIO) |
| `VAESpectrum_weight.ckpt` | Consolidated single-file VAE spectrum-encoder weights (`config.json` → `vae_weight_path`) |
| `PedestrianDiffusion_RoNIN.onnx` | ONNX export of the RoNIN checkpoint (see [ONNX inference](#onnx-inference)) |
| `PedestrianDiffusion_hybrid.onnx` | ONNX export of the hybrid checkpoint (see [ONNX inference](#onnx-inference)) |

Download all assets into `weight/` with the GitHub CLI:

```shell
gh release download v1.0.0 -R jacklu333333/PedestrianDiffusion -D weight/
```

or from the browser at
`https://github.com/jacklu333333/PedestrianDiffusion/releases/tag/v1.0.0`.

The full-model checkpoints (~427 MB each) also carry the optimizer state and
training loops; only `state_dict` + `hyper_parameters` are needed for inference.
The VAE encoder weights are embedded in both full-model checkpoints;
`VAESpectrum_weight.ckpt` is the consolidated single-file version that the
default `config.json` references via `vae_weight_path`, so keep all five assets
in `weight/` when training or evaluating with the default configuration. To
evaluate a full checkpoint, point `-w/--base_weight_path` (or the corresponding
`base_weight_path` key in `config.json`) at it.

## ONNX inference

The released ONNX exports implement the deterministic single-step test-time
denoising graph (opset 18) and were verified against the official PyTorch
`sequential_forward` test path: measured agreement `max|ORT − PyTorch| = 6.8e-06`
(RoNIN) and `1.8e-06` (hybrid).

### Graph contract

Inputs (batch-first, `B` dynamic):

| Name | Type | Shape | Meaning |
|---|---|---|---|
| `dataX` | float32 | `[B, 6, 16, 8, 2]` | Input IMU window in the STFT domain: 6 channels (3 accel, 3 gyro), 16 frequency bins, 8 frames, real/imaginary parts |
| `encoding` | float32 | `[B, 77, 512]` | CLIP text encoding of the dataset attributes (see `utils/data/encoding.py`) |
| `timesteps` | int64 | `[B]` | Diffusion timestep; use `999` (the test-time setting, `target_time_steps = 1`) |
| `noise` | float32 | `[B, 6, 16, 8, 2]` | Initial diffusion noise (`randn_like` in the PyTorch pipeline) |
| `dataL` | int32 | `[B]` | Valid sample length per window (masks the output) |

Output: `trajectory` float32 `[B, 6, 100]` — channels 0:3 are linear velocity
(m/s), channels 3:6 are Euler-angle rate (rad/s) for the 100-frame window,
zero-padded beyond each sample's `dataL`.

Notes:

- The graph consumes the **frequency-domain** contract directly: `dataX` is the
  STFT spectrum the datamodule feeds the model, and `torch.stft`/`torch.istft`
  are not ONNX-exportable in the current PyTorch release. The inverse STFT
  (spectrum → time domain) is implemented as exact matrix multiplies extracted
  from `torch.istft` and verified against it (max abs diff ≤ 2e-6).
- The CLIP `attention_mask` is not a graph input: it is empirically inert for
  this model (output diff 0.0 for all-ones, all-zeros, and heterogeneous
  masks), and the exporter drops it as an unused input.
- The VAE reparameterization sampling (`mu + eps * std`) is replaced by its
  mean `mu` (deterministic). Measured effect on the output: ≤ 2.1e-3 max-abs.
- The test-time scheduler step is exactly the identity for these checkpoints
  (`sigmas = [4096, 0]`, `prediction_type = "sample"`), so the graph performs
  a single denoising step with no scheduler state.

## Training

```shell
python trainScript.py --config config.json
```

The default configuration (`config.json`) trains on **RoNINs** (RoNIN Seen +
Unseen) and writes TensorBoard logs to
`logs_PDFamily/PedestrianDiffusion/diffusion_<dataset>_euler/`, with the top-3
checkpoints saved as
`model_metric_naive_distance_error_XY_val<metric>_step<step>_epoch<epoch>` under
that log directory's `checkpoints/` subfolder.

Select the dataset with `-d`:

| `-d` value | Meaning |
|---|---|
| `RoNIN` | RoNIN seen users only |
| `RoNINs` | RoNIN seen + unseen (default) |
| `RIDI` | RIDI |
| `RoNIN_unseen` | RoNIN unseen users only (test split) |
| `hybrid` | RoNIN + RIDI concatenated |

`RoNIN`, `RoNINs`, and `RIDI` resolve their data under `datasets/RoNIN/` and
`datasets/RIDI/` automatically. For `RoNIN_unseen` and `hybrid`, create the
expected subdirectories with symlinks first:

```shell
mkdir -p datasets/RoNIN_unseen datasets/hybrid
ln -s ../RoNIN datasets/RoNIN_unseen/RoNIN
ln -s ../RoNIN datasets/hybrid/RoNIN
ln -s ../RIDI  datasets/hybrid/RIDI
```

Override batch size and any hyperparameter from the CLI:

```shell
python trainScript.py --config config.json -d RoNIN -b 128 --lr 5e-5
```

`utils/parser.py` auto-generates one CLI flag per key in `config.json`
(for example `--lr`, `--window_size`, `--num_time_steps`,
`--gradient_clip_val`), overriding the JSON value when provided. Flags
`--model`, `--dataset` (`-d`), `--base_weight_path` (`-w`),
`--vae_weight_path`, and `--batch_size` (`-b`) are always available.

Notes on the training procedure:

- **Time caps**: runs are bounded by wall time — 5 hours for any dataset whose
  name contains "RoNIN", 12 hours otherwise (e.g. `RIDI`, `hybrid`).
- **Dual-stage flow**: with the default `"dual_stage": true`, the script trains,
  tests the best checkpoint, then fine-tunes from that best checkpoint (writing
  to a `second_stage` log version) and tests again.
- **Multi-GPU**: the trainer uses DDP and automatically divides the effective
  batch size by the number of processes; launch with, e.g.,
  `torchrun --nproc_per_node=4 trainScript.py --config config.json`.
- **Early stopping**: monitoring `metric_naive_distance_error_XY/val_mean`
  (patience 10).

## Evaluation

There is no standalone evaluation script in this release: **evaluation runs as
part of `trainScript.py`**. After (dual-stage) training completes, the script
automatically calls the Lightning test loop on the best checkpoint for the
selected `-d` dataset, using batch size `4×` the training batch size, and
reports the trajectory test metrics via the callbacks in `utils/mcallbacks/`
(`TrajectoryTestResultHandler`, `TrajectoryTestMetricsSummaryCallback`). Results
are logged under the run's TensorBoard log directory.

## Citation

**Published in:** *IEEE Internet of Things Journal*, Vol. 13, Issue 24, 15 December 2026, pp. 67708-67720.
Published 02 November 2026. Electronic ISSN 2327-4662. DOI: [10.1109/JIOT.2026.3749094](https://doi.org/10.1109/JIOT.2026.3749094). Publisher: IEEE.

```bibtex
@ARTICLE{11769972,
  author={Lu, I.-Hao and Han, Dongsoo},
  journal={IEEE Internet of Things Journal},
  title={PedestrianDiffusion: Spectral Noise-Conditioned Dense Pedestrian Inertial Motion Estimation},
  year={2026},
  volume={13},
  number={24},
  pages={67708-67720},
  keywords={Modeling;Personal digital devices;Training;Internet of Things;Noise reduction;Noise;Metadata;Trajectory;Timing;Measurement;Inertial measurement unit (IMU);inertial odometry;Internet of Things (IoT);metadata conditioning;Pedestrian inertial navigation;spectral denoising;wearable sensing},
  doi={10.1109/JIOT.2026.3749094}}
```

Also cite the underlying datasets when using them: RoNIN
(doi:[10.20383/102.0543](https://doi.org/10.20383/102.0543)), RIDI (Yan,
Shan & Furukawa, ECCV 2018), OxIOD (arXiv:[1809.07491](https://arxiv.org/abs/1809.07491)),
and TLIO (doi:[10.1109/LRA.2020.3007421](https://doi.org/10.1109/LRA.2020.3007421)).

## License

This project is licensed under the **GNU Affero General Public License v3.0**
— see [LICENSE](LICENSE).

## Contact

- Authors: I.-Hao Lu, Dongsoo Han
- Issues / discussions:
  [github.com/jacklu333333/PedestrianDiffusion/issues](https://github.com/jacklu333333/PedestrianDiffusion/issues)
- [CONTRIBUTING.md](CONTRIBUTING.md) ·
  [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) ·
  [SECURITY.md](SECURITY.md)
