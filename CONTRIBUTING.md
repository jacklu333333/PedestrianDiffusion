# Contributing to PedestrianDiffusion

Thanks for your interest in improving **PedestrianDiffusion** — a diffusion-based
pedestrian inertial navigation framework. This document explains how to set up
the project, run it, and submit changes.

Please read and follow our [Code of Conduct](CODE_OF_CONDUCT.md) in all
interactions with the project.

## Ways to contribute

- **Report a bug** — open an issue using the *Bug report* template.
- **Request a feature** — open an issue using the *Feature request* template.
- **Improve documentation** — fixes to the README, docstrings, or examples.
- **Submit code** — bug fixes, new baselines, or dataset loaders via a pull request.

For security vulnerabilities, **do not open a public issue** — see
[SECURITY.md](SECURITY.md).

## Development setup

1. Clone the repository:

   ```shell
   git clone https://github.com/jacklu333333/PedestrianDiffusion.git
   cd PedestrianDiffusion
   ```

2. Create the environment with the provided script (requires Conda):

   ```shell
   source envsetup.sh
   ```

   The script prompts for **CUDA** (default, NVIDIA GPU) or **CPU-only** mode and
   pins Python 3.13, PyTorch 2.11, CUDA 13.2, PyTorch-Lightning + DeepSpeed,
   Mamba and causal-conv1d. Use `source` (not `./`) so the environment stays
   active afterwards.

3. Download the datasets and lay them out as described in the
   [Datasets](readme.md#datasets) section of the README (RIDI, RoNIN, TLIO,
   OxIOD). Dataset files are **not** committed to this repository.

## Running training and tests

Refer to [Basic Usage](readme.md#basic-usage) in the README for the full list of
commands. In short:

```shell
# Train the diffusion model
python trainScript.py --config config.json

# Test a checkpoint
python testScript.py -d hybrid -b 256 --model PedestrianDiffusion -w [weight_path]

# Recompute 2-D metrics from a 3-D result
python recompute_metrics.py /[path to version/] --2d
```

## Coding guidelines

- Keep changes focused: one logical change per pull request.
- Match the existing structure under `utils/` (`mdatasets/`, `mmodules/`,
  `mmodels/`, `mcallbacks/`, `parser.py`) and the style of neighbouring code.
- Do not reformat unrelated code or files.
- Do not modify the default `config.json` in ways that break its role as the
  parameter template — use an alternative config file or CLI flags instead
  (see the *Notice* section in the README).
- Never commit datasets, checkpoints, training logs, or large artifacts
  (e.g. the `testing/`, `logs/`, `cache/`, `plots/` directories or `*.pt`,
  `*.log`, `*.csv` files). These are covered by `.gitignore`.

## Submitting a pull request

1. Fork the repository and create a topic branch from `master`:

   ```shell
   git checkout -b fix/short-description master
   ```

2. Make your changes and verify that the affected training/test commands still
   run.

3. Commit with a clear message describing the change and the reason for it.

4. Push your branch and open a pull request against `master`. Fill in the PR
   template, link any related issues, and describe how you tested the change.

5. Be responsive to review feedback. A maintainer will merge once the change is
   approved.

## License

By contributing, you agree that your contributions will be licensed under the
[GNU Affero General Public License v3.0](LICENSE), the same license that covers
this project.
