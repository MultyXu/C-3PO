# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

C-3PO is a change-detection baseline codebase implementing the paper "How to Reduce Change Detection to Semantic Segmentation". It also serves as a **baseline runner** for comparison against `VGGTOmegaCD` (the parent project at `../../`).

The key idea: frame change detection as semantic segmentation by processing T0/T1 image pairs through a shared backbone, then merging temporal features via MTF (Merge Temporal Features) and multi-scale features via MSF.

## Setup

The package is installable. Install once in the `rscd` conda environment:
```bash
conda run -n rscd pip install -e .
```

## Running

All commands are run from the repo root (use `rscd` conda env).

**Training (multi-GPU):**
```bash
python3 -m torch.distributed.launch --nproc_per_node=4 --use_env c3po/train.py \
    --train-dataset VL_CMU_CD --test-dataset VL_CMU_CD \
    --input-size 512 --model resnet18_mtf_msf_deeplabv3 \
    --mtf id --msf 4 --warmup --loss bi --loss-weight
```

**Testing only:**
```bash
python3 c3po/train.py --test-only \
    --model resnet18_mtf_msf_deeplabv3 --mtf id --msf 4 \
    --train-dataset VL_CMU_CD --test-dataset VL_CMU_CD \
    --input-size 512 --resume <checkpoint.pth>
```

Experiment shell scripts under `exp/` define the exact commands used in the paper (e.g. `exp/sota/resnet18_mtf_id_msf4_deeplabv3_cmu.sh`). Source a script and run `train` or `test`:
```bash
source exp/sota/resnet18_mtf_id_msf4_deeplabv3_cmu.sh
train
```

## Architecture

### Core modules (`c3po/model/`)

- **`Backbone.py`** — `backbone_mtf_msf(backbone_name, fpn_num, mode)` builds the feature extractor. Wraps a torchvision backbone with:
  - **MTF (Merge Temporal Features)** — merges T0/T1 features at a specific stage. `mode` selects the merge strategy (`id`, `iade`, etc.)
  - **MSF (Multi-Scale Features)** — FPN-style aggregation over `fpn_num` scales
- **`DeepLabV3.py`** / **`FCN.py`** — segmentation heads wired to the MTF+MSF backbone. Factory functions like `resnet18_mtf_msf_deeplabv3(args)` build the full model.
- **`TANet.py`**, `siamunet_conc.py`, `siamunet_diff.py`, `unet.py`, `changenet.py` — baseline models (FC-EF, FC-Siam-diff/conc, DR-TANet, etc.)
- **`__init__.py`** — `model_dict` maps string names to factory functions. Also defines `C3POModelWrapper` and `get_C3PO_model_for_vggt()` for drop-in use inside the VGGT-Omega evaluation pipeline.

### Datasets (`c3po/dataset/`)

- **`path_config.py`** — central place to configure dataset root paths. Edit `data_path` entries here for your machine. Currently only `ChangeSim` path is set to a real local path (`/home/multyxu/Data/ChangeSimData`); others use placeholder `/data_path/...`.
- **`changesim.py`**, `vl_cmu_cd.py`, `pcd.py`, `coco.py` — per-dataset loaders
- **`dataset.py`** — `dataset_dict` maps dataset name strings (e.g. `VL_CMU_CD`, `ChangeSim_Binary`) to dataset classes
- **`transforms.py`** — paired augmentations for T0/T1 images

### Training (`c3po/train.py`)

Single training/eval script. Key CLI args:
- `--model` — key into `model_dict`
- `--mtf` — temporal merge mode (e.g. `id`, `iade`)
- `--msf` — number of FPN scales (e.g. `4`)
- `--train-dataset` / `--test-dataset` — key into `dataset_dict`
- `--loss` — `bi` (binary cross-entropy) or others
- `--loss-weight` — enables positive class weighting
- `--warmup` — enables LR warmup
- `--resume` — path to checkpoint for resume or test-only eval

Outputs go to `output/<model_name>_<dataset>_<timestamp>/`.

### VGGT-Omega integration (`c3po/model/__init__.py`)

`C3POModelWrapper` adapts any C-3PO model to the VGGT-Omega batch format:
- Input: `images (B, 2, C, H, W)` 
- Output: `{"change_prob": (B, 2, H, W)}` — prediction in frame slot 1, zeros in slot 0

`get_C3PO_model_for_vggt(model_name, args, ckpt)` builds and loads a wrapped model for use in the parent project's eval pipeline.

## Checkpoints

Pretrained weights are on [HuggingFace (Flourish/C-3PO)](https://huggingface.co/Flourish/C-3PO). One local checkpoint is already present at `checkpoints/resnet18_iade_4_deeplabv3_ChangeSim_Binary.pth`.
