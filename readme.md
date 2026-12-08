# PedestrianDiffusion (minimal release)

Spectral noise-conditioned diffusion for dense pedestrian inertial motion
estimation. The model predicts dense linear velocity and Euler-angle rate from
IMU windows and enforces dual-domain motion consistency.

This branch is a **minimal, self-contained release** that keeps the core
PedestrianDiffusion model and its training/evaluation pipeline.

## Scope of this release

- Implemented datasets: **RoNIN**, **RoNINs** (RoNIN Seen + Unseen), and **RIDI**.
- Data loading uses the official RoNIN/RIDI loaders in `utils/ronin/source/`.
- No `utils/mdatasets` package is shipped.
- No baseline replications (IoNet, RoNIN-ResNet/LSTM/TCN, TLIO, LLIO, DeepILS)
  are included.

## Dataset availability note

This release does **not** include the **OxIOD** and **TLIO** datasets or their
loaders because of organizational authorization restrictions. Those experiments
are reported in the paper but are not part of this release.

## Paper results (faithful excerpt)

The numbers below are copied faithfully from the paper. They characterize the
full trained model, including its auxiliary metadata branch. The minimal release
does not reproduce the baseline rows listed below.

### Joint multi-dataset benchmark — position (paper Table)

| Method | ATE (m) | RTE | TLR |
|---|---|---|---|
| TLIO (best reproduced baseline) | 3.06 ± 2.43 | 2.37 ± 1.96 | 0.91 ± 0.08 |
| **PedestrianDiffusion** | **2.61 ± 2.30** | **2.02 ± 1.91** | **0.97 ± 0.06** |
| PedestrianDiffusion + EKF alignment | 2.70 ± 2.36 | 2.05 ± 1.91 | 0.97 ± 0.06 |

The paper reports that PedestrianDiffusion lowers pooled position ATE by
**14.7%** and one-minute RTE by **13.7%** relative to the best reproduced
baseline for each metric. Replacing the dataset-provided orientation at test
time with an EKF initialized from the first reference orientation increases
pooled position ATE by only **3.4%**.

### RoNIN controlled 3-D protocol (paper Table)

| Split | ATE (m) | RTE | TLR | MCS |
|---|---|---|---|---|
| RoNIN Seen | **3.17 ± 1.32** | **2.24 ± 1.23** | **0.99 ± 0.03** | **0.80 ± 0.44** |
| RoNIN Unseen | **4.82 ± 3.24** | **3.71 ± 1.76** | **0.93 ± 0.07** | **0.76 ± 0.46** |

### RoNIN 2-D comparison with published methods (paper Table)

| Method | RoNIN Seen ATE (m) | Seen RTE (m) | RoNIN Unseen ATE (m) | Unseen RTE (m) |
|---|---|---|---|---|
| CTIN (AAAI'22) | 4.62 | 2.81 | 5.61 | 4.48 |
| DiffusionIMU (IJCAI'25) | 3.64 | 2.72 | 5.27 | 4.31 |
| EqNIO (ICLR'25) | 3.45 | 2.78 | **4.57** | 4.26 |
| DeepILS (IoT-J'25) | 4.29 ± 1.92 | 6.02 ± 3.52 | 6.73 ± 4.22 | 9.95 ± 7.12 |
| **PD (ours)** | **3.17** | **2.24** | 4.82 | **3.71** |
| **PD gain versus best prior** | **+8.1%** | **+17.6%** | **−5.5%** | **+12.9%** |

### Model complexity and runtime (paper Table)

| Property | Value |
|---|---|
| Parameters | 37.26 M |
| FLOPs | 23.37 G |
| Predicted frames per block (N) | 100 |
| RTX 3090 VRAM | 444.09 MB |
| RTX 3090 block latency | 107.71 ms (1.08 ms/frame) |
| Raspberry Pi 5 peak RAM | 263.01 MB |
| Raspberry Pi 5 ONNX block latency | 212.31 ms (2.12 ms/frame) |

The Raspberry Pi 5 entry times only the exported denoiser forward pass,
excluding STFT preprocessing and inverse-STFT reconstruction; it is therefore a
lower bound on block latency.

### Metadata availability on RIDI (paper Table)

| Metadata | Euler ATE (rad) | Euler RTE (rad) | Position ATE (m) | Position RTE (m) |
|---|---|---|---|---|
| Unknown | 0.29 ± 0.34 | 0.34 ± 0.35 | 1.70 ± 1.10 | 1.60 ± 0.80 |
| Known | **0.13 ± 0.05** | **0.17 ± 0.09** | **1.38 ± 0.79** | **1.39 ± 0.73** |

## Citation

If you use **PedestrianDiffusion** in your research, please cite our paper:

> I.-H. Lu and D. Han, "PedestrianDiffusion: Spectral Noise-Conditioned Dense
> Pedestrian Inertial Motion Estimation," *IEEE Internet of Things Journal*,
> 2026, doi: [10.1109/JIOT.2026.3749094](https://doi.org/10.1109/JIOT.2026.3749094).

```bibtex
@article{11769972,
  author  = {Lu, I-Hao and Han, Dongsoo},
  journal = {IEEE Internet of Things Journal},
  title   = {PedestrianDiffusion: Spectral Noise-Conditioned Dense Pedestrian Inertial Motion Estimation},
  year    = {2026},
  volume  = {},
  number  = {},
  pages   = {1-1},
  doi     = {10.1109/JIOT.2026.3749094}
}
```

## Environment setup

```shell
./envsetup.sh
```

Required model weights are stored under `weight/`:

- `weight/VAESpectrum_weight.ckpt` — VAE spectrum encoder weights

Download link:

```shell
gdown 1vQP0zt6s2oYgjrdWdDAqWg4m5zoYhjUn
```

or:

`https://drive.google.com/file/d/1vQP0zt6s2oYgjrdWdDAqWg4m5zoYhjUn/view?usp=sharing`

## Datasets

- [RIDI dataset](https://www.kaggle.com/datasets/kmader/ridi-robust-imu-double-integration)
- [RoNIN dataset](https://doi.org/10.20383/102.0543)

Organize the datasets as follows. RoNIN provides the default train/val/test
lists. For RIDI, copy `train_list.txt`, `val_list.txt`, and `test_list.txt`
into the RIDI dataset directory.

```text
./datasets/RIDI
├── datasets
├── test_list.txt
├── train_list.txt
└── val_list.txt

./datasets/RoNIN
├── Data
├── lists
└── ...
```

## Training

```shell
python trainScript.py --config config.json
```

To train on RoNIN only:

```shell
python trainScript.py --config config.json -d RoNIN
```

The default configuration trains on RoNINs and writes TensorBoard logs under
`logs_PDFamily/`.
