# SpecMoE-Mamba

This repository contains a PyTorch implementation of SpecMoE-Mamba. The main training entrypoint is `train.py`, and the
benchmark evaluation utilities are in `eval.py` and `eval_gflops.py`.


## Method Overview

The core model is defined in `models/specmoe_mamba.py`. It uses an
encoder-decoder architecture with `SpecMoEMambaBlock` modules from
`models/specmoe_mamba_layers.py`, multi-scale residual outputs, optional MoE gating,
and an optional spectral stream. Training uses a multi-output perceptual loss
from `losses/perceptual_loss.py`, combining VGG perceptual terms with L1 losses
at multiple output scales.

## Repository Structure

```text
.
|-- configs/        # YAML experiment configuration files
|-- datasets/       # Dataset loaders for UIEB/EUVP/UW benchmark formats
|-- losses/         # Training loss definitions
|-- models/         # Model blocks and SpecMoE-Mamba definitions
|-- utils/          # Full-reference and no-reference image quality metrics
|-- docs/           # Legacy notes and additional documentation
|-- assets/         # Small README assets only
|-- train.py        # Main training script
|-- eval.py         # Benchmark evaluation script
|-- eval_gflops.py  # Complexity and inference-time measurement script
`-- setup.py        # Optional package metadata
```

## Installation

Create a clean environment, then install dependencies:

```bash
conda env create -f environment.yml
conda activate specmoe-mamba
```

Or install with pip:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA driver and platform if the
default package index does not provide the desired CUDA version.

## Dataset Preparation

Set `dataset_root` in `configs/default_config_UIE_Dataset_ablation.yml` to your
local dataset path, for example:

```yaml
dataset_root: /path/to/dataset
```

The UW benchmark loader expects the following layout:

```text
/path/to/dataset/
|-- train/
|   |-- input/
|   `-- target/
`-- testset(ref)/
    |-- test-UIEB/
    |   |-- input/
    |   `-- target/
    |-- test-EUVP/
    |   |-- input/
    |   `-- target/
    `-- test-LSUI/
        |-- input/
        `-- target/
```

`eval.py` also expects non-reference test folders under `testset(non-ref)/` when
running unpaired no-reference evaluation.

## Training

```bash
python train.py --config configs/default_config_UIE_Dataset_ablation.yml --spatial_mode mamba
```

Before reporting ablation numbers, confirm that the selected CLI switches are
connected to the exact model source used for the experiment.

Checkpoints are written under `samples/<experiment_name>/`, and validation
images are written under `results/<experiment_name>/`. These generated folders
are ignored by git.

## Evaluation

Run benchmark evaluation with a trained checkpoint:

```bash
python eval.py \
  --config configs/default_config_UIE_Dataset_ablation.yml \
  --checkpoint /path/to/checkpoint.pth \
  --device cuda:0 \
  --method_name SpecMoE-Mamba
```

## Complexity and Inference Time

```bash
python eval_gflops.py
```

This reports parameter count, THOP-based GFLOPs, additional selective-scan
estimates, latency, and FPS for the ablation settings in `eval_gflops.py`.

## Directional Top-K configuration

`eval.py` and `train.py` accept `--moe_k {1,2,3,4}` (default: `2`).
The Python model accepts `moe_topk=2`. This setting is passed to each AMM
module and controls the actual location-wise selection and renormalization.
All four directional SSM responses are computed before fusion. At K=4,
all responses retain their learned router weights; they are not uniformly averaged.
This option adds no parameters or buffers and does not change checkpoint keys.
Changing K for evaluation changes fusion for that run; it does not reproduce
separately trained ablation checkpoints or establish the provenance of published results.
