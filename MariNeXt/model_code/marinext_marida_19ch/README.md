# 19-channel MariNeXt on MARIDA, 11 classes

This is the MADOS 19-channel model (`../marinext_indices`) applied to MARIDA. It uses 19 input features: the 11 Sentinel-2 bands plus 8 spectral indices (NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI). It is trained on the original MARIDA 11-class setup, where Waves, Cloud Shadows, Wakes and Mixed Water are merged into Marine Water. All outputs go to `MariNeXt/results_marida_19ch_11class/`.

| Folder | Features | Classes |
|---|---|---|
| `../marinext_marida` | 11 bands | 11 |
| `../marinext_marida_consolidated` | 11 bands | 5 consolidated |
| **`marinext_marida_19ch`** (this one) | 19 (11 bands + 8 indices) | 11 |
| `../marinext_marida_19ch_consolidated` | 19 (11 bands + 8 indices) | 5 consolidated |

The two 19-channel folders have the same code; only `config.py` differs.

## Run

```bash
cd MariNeXt/model_code/marinext_marida_19ch
python run_pipeline.py                      # run 1 (seed 0), all stages
python run_pipeline.py --runs 1 2 3 4 5     # five runs
```

- Training resumes from `run_k/checkpoints/resume_checkpoint.pth` if it is interrupted.
- The data are read straight from the MARIDA GeoTIFFs into RAM, so no cache is written. Training needs about 5 GB of RAM, more than the 11-band version because there are 19 channels.

## Features

The features are the same as in the MADOS 19-channel model:

- **Index formulas:** `spectral_indices.py` is a copy of `../marinext_indices/spectral_indices.py`. It keeps that model's wavelength constants (665, 833 and 1610 nm), and its output is bit-identical to the original.
- **Index computation:** the indices are computed from the reflectance after NaN imputation. Normalised-difference indices are clipped to [−1, 1].
- **Bands:** standardised as (x − mean) / std, using the mean and std of the MARIDA training split.
- **Indices:** standardised as (x − mean) / std, using the mean and std of the MARIDA training split, then clipped to ±10.
- **Checks:** all of these statistics are stored in `config.py`. The `labels` stage recomputes them from the data and stops if they differ.

The MARIDA Random Forest (`Random Forest/MARIDA/random_forest/engineering_patches.py`) computes FDI and NRD slightly differently. Its FDI slope uses 740 and 1614 nm, and its NRD is B8 − B4. The indices here follow the MariNeXt 19-channel model, so the MADOS and MARIDA versions match.

## Recipe

The training recipe, checkpoint selection and test are the same as for all the other MariNeXt runs:

- 80 epochs, batch 5 + 2 VSCP copy-paste patches.
- Adam, lr 2e-4, MultiStepLR at epochs 45 and 65.
- Weighted cross-entropy with weights 1 / ln(1.03 + p), where p is the class pixel distribution of the training split.
- EMA of the weights with decay 0.999.
- The checkpoint is the EMA model of the epoch with the best validation macro F1.
- Test with 8× TTA and a majority vote.

## Comparison (`99_comparison/comparison_report.md`)

Every model is scored on the same MARIDA test pixels. The comparison reads the following result files and never changes them:

1. This model.
2. The 11-band MariNeXt on the same classes (`results_marida_11class`), if it has been run.
3. The Random Forest (`Random Forest/MARIDA/metrics/test`), 25 features.

## Files

| File | Origin |
|---|---|
| `config.py` | Classes, mapping, features, band and index statistics, paths, references. |
| `spectral_indices.py` | Copy of `../marinext_indices/spectral_indices.py`, with fixed wavelength constants. |
| `data.py`, `run_pipeline.py` | From `../marinext_marida`, extended to 19 features, index-statistics checks and the 11-band reference. |
| `model.py`, `metrics.py`, `engine.py`, `visualize.py`, `eval_utils.py` | Unchanged copies from `../marinext_marida`. |
