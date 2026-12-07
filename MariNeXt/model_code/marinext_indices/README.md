# MariNeXt with 11 bands + 8 spectral indices (19 input channels)

This folder extends the original MariNeXt code (`../marinext`, `../utils`, unchanged) so the model uses
the **11 Sentinel-2 bands plus 8 spectral indices**. It runs **5 independent training runs** and evaluates
them on the untouched MADOS test split. The original training and evaluation recipe is kept. The only
architectural change is the number of input channels of the first convolution, from 11 to 19, which adds 1,152 parameters.

## Files

| File | Purpose |
|---|---|
| `MariNeXt_19ch_indices_Colab.ipynb` | **Start here.** Colab notebook that runs everything (self-test, smoke test, 5 runs, comparison) |
| `run_pipeline.py` | Command-line pipeline, stages `prepare features model_summary train test compare` |
| `config.py` | Bands, index formulas, classes, training hyper-parameters, run seeds |
| `spectral_indices.py` | NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI from reflectance |
| `data_prep.py` | Stage 1 (GeoTIFF → cube) and stage 2 (indices, standardisation, reports) |
| `model.py` | MariNeXt in plain PyTorch (no mmcv/mmseg); parameter names identical to the original |
| `engine.py` | Data loader with the original augmentation, VSCP, EMA, training loop, TTA test |
| `metrics.py` | Metrics from confusion matrices (same conventions as sklearn / `Test_Evaluation`) |
| `visualize.py` | All figures |
| `selftest.py` + `selftest_reference.npz` | Checks the PyTorch model against the published checkpoint |

## Spectral indices (MARIDA set)

The indices are computed from Rayleigh-corrected reflectance, after NaN imputation and before standardisation.

| Index | Formula |
|---|---|
| NDVI | (B8 − B4) / (B8 + B4) |
| FAI | B8 − [B4 + (B11 − B4)·(833 − 665)/(1610 − 665)] |
| FDI | B8 − [B6 + (B11 − B6)·(833 − 665)/(1610 − 665)·10] |
| SI | ((1 − B2)(1 − B3)(1 − B4))^(1/3) |
| NDWI | (B3 − B8) / (B3 + B8) |
| NRD | (B8 − B5) / (B8 + B5) (red-edge normalised difference, NDRE form) |
| NDMI | (B8 − B11) / (B8 + B11) |
| BSI | ((B11 + B4) − (B8 + B2)) / ((B11 + B4) + (B8 + B2)) |

Numerical handling:

- Normalised-difference indices are clipped to [−1, 1].
- Divisions with |denominator| < 1e-6 give 0.
- The bands use the original MariNeXt mean/std.
- The indices are standardised with mean/std from the training split only, then clipped to ±10 σ.

## Recipe (identical to `../marinext/train.py` / `evaluation.py`)

- **Training:**
  - 80 epochs, batch 5 + 2 VSCP copy-paste patches.
  - Adam, lr 2e-4, MultiStepLR at epochs 45 and 65 (×0.1).
  - Weighted cross-entropy with weights 1/ln(1.03 + class frequency).
  - Random flip and 90° rotation.
  - EMA of the weights with decay 0.999.
- **Checkpoint selection:** the EMA model of the epoch with the best validation macro F1.
- **Test:** 8× test-time augmentation with a majority vote, on annotated pixels only. Single-pass results and the last-epoch model are reported too.
- **Seeds:** run *k* uses seed *k − 1*.

## Output structure (`results_19ch_indices/`)

```
00_config/                pipeline_config_*.json, code snapshot
01_data_preparation/      dataset_summary.json, class_pixel_counts_per_split.csv/.png, band_statistics_train.csv
02_feature_extraction/    feature_dimensions.json, feature_normalisation_statistics.json, spectral_index_definitions.csv,
                          feature_clipping_report.csv, feature_statistics_by_class_train.csv, correlation matrix,
                          index box plots, class-mean heat map, sample_processed_patches/ (.npz + .png)
03_model_architecture/    model_summary.json, parameter_counts.csv, layer_output_shapes.csv, architecture.txt
run_1 … run_5/
  logs/run_k.log
  training/               run_configuration.json, training_history.csv (loss, lr, val metrics per epoch),
                          training_curves.png, TRAINING_COMPLETE.json
  validation/             val_classwise_metrics_per_epoch.csv, best_epoch_val_*, final_val_evaluation/ (8× TTA)
  checkpoints/            best_model_ema.pth, final_model(.pth|_ema.pth), epoch_045_model_ema.pth
                          (resume_checkpoint.pth is deleted once the run is tested; --keep_resume keeps it)
  test_predictions/       full prediction maps (.npz: TTA vote, single pass, vote agreement, confidence),
                          per-patch results (.csv), sample_predictions_*.png
  test_evaluation/        best_val_ema/ and final_epoch_ema/: confusion matrices (counts, row %, column %; .csv/.npy/.png),
                          classwise_metrics_*.csv/.png, overall_metrics_*.json, table2_confusion_*.md
  intermediate_features/  encoder/decoder activations of 3 test patches (.npz + .png), dimensions .json
99_comparison/            per_run_overall_metrics_test.csv, overall_metrics_mean_std_test.csv,
                          classwise_metrics_mean_std_test.csv, pooled and mean confusion matrices,
                          classwise_metrics_19ch_runs.csv (same layout as Test_Evaluation/five_runs/classwise_metrics_5runs.csv),
                          comparison_19ch_vs_11band_baseline.csv, comparison_report.md, figures
logs/pipeline.log
MODEL_FOR_SHAP.json       run with the best test macro F1: checkpoint path, in_chans, feature order,
                          normalisation statistics, z-clip (input for the SHAP step)
```

Git: checkpoints (`.pth`), full prediction maps, activations and sample-patch `.npz` files are ignored; reports,
small confusion-matrix `.npy` files and the logs are committed. Keep the `--cache` folder outside the repository.

## Run without Colab

```bash
pip install torch numpy pandas matplotlib scikit-learn tifffile
python selftest.py --checkpoint ../marinext/trained_models/1/marinext_1.pth
python run_pipeline.py --mados ../../../MADOS --cache /fast/disk/cache --out ../../results_19ch_indices \
       --stages all --runs 1 2 3 4 5 --baseline_dir ../../Test_Evaluation/five_runs
```
You need about 20 GB of free disk for the cache. Expect roughly 1 h per run on a T4 GPU.
