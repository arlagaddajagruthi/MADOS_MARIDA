# MariNeXt on the consolidated MADOS classes, 11 bands only

This folder trains MariNeXt on the 11 Sentinel-2 bands of MADOS, the original MariNeXt input with no spectral indices, and evaluates it on the same 6 consolidated classes as the Random Forest experiment. All outputs go to `MariNeXt/results_consolidated_11band/`.

The folder is self-contained:

- It imports nothing from the other MariNeXt folders.
- It does not need the 19-channel `.npy` cache.
- It writes no cache of its own. The data are read straight from the MADOS GeoTIFFs into RAM, like the original `../utils/dataset.py`. About 5.3 GB of RAM is used during training.

## Class mapping (identical to the Random Forest experiment)

| Index | Consolidated class | Original MADOS classes |
|---|---|---|
| 0 | Marine Debris | Marine Debris |
| 1 | Oil Spill | Oil Spill |
| 2 | Algae | Dense Sargassum, Sparse Floating Algae |
| 3 | Water | Marine Water, Turbid Water, Shallow Water, Foam, Waves & Wakes |
| 4 | Sediment-Laden Water | Sediment-Laden Water |
| 5 | Non-Pollutants | Natural Organic Material, Ship, Oil Platform, Jellyfish, Sea snot |

## Input

The 11 bands, ordered by wavelength: B1, B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12.

- The 20 m and 60 m bands are upsampled to 10 m by nearest neighbour.
- NaN values are replaced by the band mean.
- Each band is standardised as (x − mean) / std, with the original MariNeXt mean and std.

## Recipe (same as the 15-class runs and the 19-channel consolidated run)

- **Training:**
  - 80 epochs, batch 5 + 2 VSCP copy-paste patches.
  - Adam, lr 2e-4, MultiStepLR at epochs 45 and 65 (×0.1).
  - Weighted cross-entropy with weights 1 / ln(1.03 + p). Here p is the original MariNeXt pixel distribution summed over the merged classes.
  - Random flip and 90° rotation.
  - EMA of the weights with decay 0.999.
- **Checkpoint selection:** the EMA model of the epoch with the best validation macro F1.
- **Test:** 8× TTA with a majority vote, on annotated pixels only.
- **Seeds:** run *k* uses seed *k − 1*.

## Files

| File | Origin |
|---|---|
| `config.py` | New. Its values are copied from `../marinext_indices/config.py` (bands, mean/std, recipe, seeds) and `../marinext_consolidated/config.py` (classes, mapping). |
| `data.py` | New. The MADOS GeoTIFF reader from `../marinext_indices/data_prep.py`, plus the mapping checks and class-distribution report from `../marinext_consolidated/class_mapping.py`. |
| `model.py`, `metrics.py` | Copied unchanged from `../marinext_indices`. `model.py` is MariNeXt in plain PyTorch, because the original `../marinext` code needs mmcv-full 1.x, which is not installed here. |
| `engine.py` | Copy of `../marinext_indices/engine.py`. Its only change is that it also accepts in-memory arrays (`_array`). |
| `visualize.py` | Copy of `../marinext_indices/visualize.py`, with the 6 class colours. |
| `eval_utils.py` | Copied unchanged from `../marinext_consolidated`, which took it from the RF `evaluation/eval_utils.py`. It writes the `rf_format/` folders. |
| `run_pipeline.py` | New. It has the stages `labels model_summary train test compare` and is based on `../marinext_consolidated/run_pipeline.py`. |

## Run

```bash
cd MariNeXt/model_code/marinext_consolidated_11band
python run_pipeline.py --mados C:/PROJECT/marine_pollution_detection/MADOS --out ../../results_consolidated_11band --runs 1
```

- `--runs 1 2 3 4 5` runs more seeds.
- Training resumes from `run_k/checkpoints/resume_checkpoint.pth` if it is interrupted.
- Smoke test: `--max_patches 6 --epochs 1 --out <tmp>`.

## Comparison (`99_comparison/comparison_report.md`)

Every model is scored on the same 361,147 annotated MADOS test pixels and the same 6 classes. The comparison reads the following result files and never changes them:

1. The 19-channel MariNeXt trained on the 6 classes (`results_consolidated_19ch`).
2. The published 11-band MariNeXt, 15 classes merged to 6 (`Test_Evaluation/five_runs`).
3. The 19-channel MariNeXt, 15 classes merged to 6 (`results_19ch_indices`).
4. The consolidated Random Forest.

If one of these folders is missing, its row is left out.
