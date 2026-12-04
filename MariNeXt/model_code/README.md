# MariNeXt (clean copy)

MariNeXt semantic segmentation model for the MADOS Sentinel-2 marine pollution dataset,
extracted from https://github.com/gkakogeorgiou/mados and reduced to only what is needed
to train and evaluate the model.

Paper: Kikaki K., Kakogeorgiou I., Hoteit I., Karantzalos K. *Detecting Marine Pollutants and
Sea Surface Features with Deep Learning in Sentinel-2 Imagery.* ISPRS J. Photogramm. Remote Sens., 2024.

## Folder layout

```
MariNeXt/
├── README.md
├── requirements.txt              pinned dependencies (from the original repo)
├── LICENSE
├── data/                         put the MADOS dataset here  -> data/MADOS/
├── logs/                         training/evaluation logs + TensorBoard runs are written here
├── marinext/
│   ├── train.py                  train MariNeXt from scratch
│   ├── evaluation.py             evaluate (with test-time augmentation) on test/val split
│   ├── marinext_wrapper.py       MariNext nn.Module = MSCAN backbone + LightHamHead decoder
│   ├── configs/
│   │   └── marinext.tiny.240x240.mados.py   model config (11 bands in, 15 classes out)
│   ├── mmseg/                    trimmed mmsegmentation v0.24 (only what MariNeXt uses)
│   │   ├── models/backbones/mscan.py         MSCAN encoder (SegNeXt)
│   │   ├── models/decode_heads/ham_head.py   LightHamHead (Hamburger / NMF decoder)
│   │   ├── models/decode_heads/decode_head.py
│   │   ├── models/segmentors/                EncoderDecoder (used only to build the model)
│   │   ├── models/losses/                    cross-entropy + accuracy (decode-head defaults)
│   │   ├── models/builder.py                 registries / build_segmentor
│   │   ├── core/ , ops/                      small helpers (resize, pixel sampler, add_prefix)
│   │   └── __init__.py , version.py          mmcv version check
│   └── trained_models/           the 5 pretrained runs
│       ├── 1/marinext_1.pth
│       ├── ...
│       └── 5/marinext_5.pth
└── utils/
    ├── dataset.py                MADOS Dataset, band mean/std, class weights
    ├── metrics.py                evaluation metrics (F1, IoU, confusion matrix)
    ├── assets.py                 class labels / mappings, cosine LR schedule, helpers
    ├── test_time_aug.py          TTA (flips/rotations)
    ├── vscp.py                   VSCP augmentation used during training
    ├── stack_patches.py          optional: stack patches into multispectral images
    └── spectral_extraction.py    optional: extract spectral signatures to dataset.h5
```

## What was removed from the original repo

- Git/GitHub files: `.git/`, `.github/` (logo image), `.gitignore`, `empty` placeholder files.
- About 85 unused mmsegmentation files: every backbone except MSCAN (ResNet, Swin, ViT, BEiT,
  MiT, HRNet, UNet, …), every decode head except LightHamHead (ASPP, PSP, UPer, OCR, KNet, …),
  all necks, `models/utils`, the Dice/Focal/Lovász losses, the cascade segmentor,
  `core/evaluation`, `core/optimizers`, `core/builder.py`, `ops/encoding.py` and `mmseg/utils`.
  The package `__init__.py` files were edited so that they import only the kept modules.

The model code itself (MSCAN, LightHamHead, wrapper, config, train/eval scripts) is unchanged.

## Installation (from the original repo)

```bash
conda create -n mados python=3.8.12
conda activate mados
conda install -c conda-forge gdal==3.3.2
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu113 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11/index.html
conda install pytables==3.7.0
```

`mmcv-full` must be between 1.3.13 and 1.6.0 (checked in `marinext/mmseg/__init__.py`).

## Usage (run from inside this `MariNeXt` folder)

Download MADOS from https://doi.org/10.5281/zenodo.10664073 and extract it to `data/MADOS`
(it contains the `Scene_*` folders and `splits/`).

Evaluate one pretrained run (repeat for runs 1–5):

```bash
python marinext/evaluation.py --path ./data/MADOS --model_path marinext/trained_models/1
```

`--model_path` is a folder. Every `*.pth` file in it is loaded, so keep one checkpoint per folder.
Use `--split val` to evaluate on the validation split. Predicted masks go to `data/predicted_marinext/`.

Train from scratch:

```bash
python marinext/train.py --path ./data/MADOS
```

Checkpoints are saved under `marinext/trained_models/`. Logs and TensorBoard runs are written to `logs/`.

Optional data tools:

```bash
python utils/stack_patches.py --path ./data/MADOS              # creates data/MADOS_nearest
python utils/spectral_extraction.py --path ./data/MADOS_nearest
```

## Using the model in your own code

```python
import sys; sys.path.append('marinext')
from marinext_wrapper import MariNext
import torch

model = MariNext(in_chans=11, num_classes=15)
model.load_state_dict(torch.load('marinext/trained_models/1/marinext_1.pth', map_location='cpu'))
model.eval()
# input: (B, 11, H, W) normalised Sentinel-2 bands -> output logits at 1/4 resolution;
# upsample to (H, W) as evaluation.py does.
```

## Acknowledgment

Based on MARIDA, SegNeXt, mmsegmentation v0.24.1, SegFormer and Enjoy-Hamburger (see LICENSE).
