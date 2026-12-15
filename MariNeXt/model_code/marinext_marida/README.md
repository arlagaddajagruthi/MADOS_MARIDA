# MariNeXt on MARIDA, 11 classes

This folder trains MariNeXt on the 11 Sentinel-2 bands of MARIDA, using the original MARIDA 11-class setup. Waves, Cloud Shadows, Wakes and Mixed Water are merged into Marine Water, as in the default of the MARIDA Random Forest. All outputs go to `MariNeXt/results_marida_11class/`.

The 5-class variant is the folder `../marinext_marida_consolidated`. It has the same code and only its `config.py` differs.

## Run

```bash
cd MariNeXt/model_code/marinext_marida
python run_pipeline.py                      # run 1 (seed 0), all stages
python run_pipeline.py --runs 1 2 3 4 5     # five runs
python run_pipeline.py --stages compare     # rebuild the comparison only
```

- Training resumes from `run_k/checkpoints/resume_checkpoint.pth` if it is interrupted.
- The data path and output folder are set in `config.py`.

## Data

The data come from `C:/PROJECT/marine_pollution_detection/MARIDA`, which has `patches/` and `splits/`:

- 694 train, 328 validation and 359 test patches.
- Each patch is 256 × 256 pixels with 11 bands.

They are read straight from the GeoTIFFs into RAM, so no cache is written. Training needs about 3 GB of RAM.

Processing:

- NaN values are replaced by the band mean. The validation split has about 0.77 M NaN values.
- Each band is standardised as (x − mean) / std.
- The mean and std come from the MARIDA training split. The mean equals the MARIDA `bands_mean` used by the Random Forest code.
- Labels go from the `_cl.tif` values to model index 0..10 through `config.MAPPING`. Unlabelled pixels become −1.
- The annotation confidence (`_conf.tif`) is not used.

The `labels` stage checks the mapping. It also checks that the training-split statistics in `config.py` (band mean and std, class pixel counts) match the data, and stops if they don't.

## Recipe (as the MADOS MariNeXt runs)

- 80 epochs, batch 5 + 2 VSCP copy-paste patches.
- Adam, lr 2e-4, MultiStepLR at epochs 45 and 65 (×0.1).
- Weighted cross-entropy with weights 1 / ln(1.03 + p), where p is the class pixel distribution of the training split.
- Random flip and 90° rotation, EMA of the weights with decay 0.999.
- The checkpoint is the EMA model of the epoch with the best validation macro F1.
- Test with 8× TTA and a majority vote.

## Files

| File | Origin |
|---|---|
| `config.py` | Everything specific to this experiment: classes, mapping, data path, output folder, statistics, Random Forest reference. |
| `data.py` | New: MARIDA GeoTIFF reader, plus the mapping checks and class report. The report follows `../marinext_consolidated_11band/data.py`. |
| `model.py`, `metrics.py`, `eval_utils.py` | Copied unchanged from `../marinext_consolidated_11band`. Before that, `model.py` and `metrics.py` came from `../marinext_indices`, and `eval_utils.py` from `../marinext_consolidated`. |
| `engine.py` | Copy of `../marinext_consolidated_11band/engine.py`. In this copy, the test prediction size comes from the data (256) and is no longer fixed at 240. |
| `visualize.py` | Copy of `../marinext_consolidated_11band/visualize.py`. Its class colours come from `config.py`. |
| `run_pipeline.py` | The stages `labels model_summary train test compare`. |

## Output (`results_marida_11class/`)

```
00_config/              pipeline config + code snapshot
class_distribution/     mapping, class counts, band statistics, loss weights, report
03_model_architecture/  model_summary.json, parameter_counts.csv, architecture.txt
run_k/                  training/, validation/, checkpoints/, test_evaluation/ (+ rf_format/), test_predictions/, intermediate_features/
99_comparison/          comparison_report.md: MariNeXt vs the Random Forest (Random Forest/MARIDA/metrics/test), same test pixels
MODEL_FOR_SHAP.json     best run's checkpoint + normalisation
```
