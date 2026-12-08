# Random Forest on the consolidated MARIDA classes (5 classes)

New, self-contained experiment next to the existing implementation in `Random Forest/MARIDA/`
(which is only **read**: its `random_forest/random_forest.py` model definition and
`random_forest/engineering_patches.py` index formulas are imported, nothing there is changed).
All outputs go to `results_consolidated/`.

## Class mapping

| New ID | Consolidated class | Original MARIDA classes |
|---|---|---|
| 0 | Ignored (excluded from training, evaluation and importance) | Clouds |
| 1 | Marine Debris | Marine Debris |
| 2 | Algae | Dense Sargassum, Sparse Sargassum |
| 3 | Water | Marine Water, Turbid Water, Shallow Water, Mixed Water, Foam, Waves, Wakes, Cloud Shadows |
| 4 | Sediment-Laden Water | Sediment-Laden Water |
| 5 | Non-Pollutants | Natural Organic Material, Ship |

The mapping lives in `configuration/config.py` (`MAPPING`) and is validated by `class_mapping.py`
(every original class mapped exactly once, every consolidated class non-empty, pixel counts preserved).
Clouds pixels are mapped to 0 and dropped before training, evaluation and feature importance; unlabelled pixels (class 0 in `_cl.tif`) are never extracted.

## Folder layout

```
consolidated_classes/
├── configuration/config.py        # dataset path, classes, mapping, band means, features, seeds, K list
├── dataset_io.py                  # reads one patch of the original dataset (read only)
├── glcm_vectorized.py             # the 6 GLCM textures, identical to engineering_patches.texture(), vectorised
├── cc_utils.py                    # paths, logging, label mapping, NaN handling, resumable RF fitting / prediction
├── extract_features.py            # step 1: 25 features of every labelled pixel (original labels kept)
├── class_mapping.py               # step 2: mapping validation + class distribution report (before training)
├── train_eval_consolidated.py     # step 3: train, evaluate (val + test), MDI + permutation importance
├── top_k_analysis/top_k_analysis.py   # step 4: Top-5/10/15/20 models vs the full 25-feature model
├── predict_maps.py                # step 5: prediction maps of every test patch
├── run_pipeline.py                # runs steps 1-5 in order, writes logs/timing.json
├── evaluation/eval_utils.py       # metrics, confusion matrices, heatmaps
├── evaluation/feature_importance.py
└── results_consolidated/
    ├── features/              # features_original_labels.h5, feature_extraction_summary.json, feature_order.txt
    ├── class_distribution/    # class_mapping.csv, original/consolidated_class_counts.csv, report .md, plot
    ├── models/                # rf_consolidated_all25.joblib, rf_consolidated_top{5,10,15,20}.joblib
    ├── metrics/               # {val,test}_overall_metrics.json, *_per_class_metrics.csv, *_classification_report.txt,
    │                          # dataset_preparation_summary.json (incl. leakage checks), summary_overall_by_split.csv
    ├── confusion_matrices/    # {val,test}_confusion_matrix_{counts,row_normalized_pct,col_normalized_pct}.csv + .png (300 dpi)
    ├── feature_importance/    # feature_ranking.csv, MDI / permutation / Top-5 / Top-10 / category / class-wise plots
    ├── top_k_results/         # top_<k>/ (metrics + confusion matrices), comparison/ (tables, plots, top_k_report.md)
    ├── predictions/           # maps/*_rf_consolidated.tif, previews/*.png, test_pixel_predictions.h5, summary json
    └── logs/                  # one log per step, run_pipeline_console.log, timing.json
```

## Run

From this folder, with the existing `marida` conda environment (needs also `tabulate` for the Markdown reports):

```
python run_pipeline.py                       # everything, in order
python run_pipeline.py --stages train topk   # selected steps (they need the earlier outputs)
python run_pipeline.py --budget 150          # stop cleanly after ~150 s; run again to continue
```

The dataset is expected at `MADOS_MARIDA/MARIDA` (two levels above `Random Forest`); otherwise set the environment
variable `MARIDA_PATH` to the dataset folder.

## Method notes

- **Features**: the existing 25 features in the existing order: 11 bands (`nm440` … `nm2200`), 8 indices
  (NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI; formulas imported from `../random_forest/engineering_patches.py`)
  and 6 GLCM textures (CON, DIS, HOMO, ENER, COR, ASM; 13×13 window, 17 grey levels, 4 directions, averaged).
  `glcm_vectorized.py` computes the textures for many pixels at once with numpy; it is checked against the
  original per-pixel skimage code at run time (maximum difference 0 / ~1e-29 on 300 pixels per split). Only labelled
  pixels are computed for training; full patchs for the maps. No intermediate rasters are written.
- **Same preprocessing everywhere**: NaN/inf band values → dataset band mean, NaN/inf index/texture values → 0
  (as in the existing predicted-mask code), applied identically to train, val, test and maps; the StandardScaler is
  fitted on train only (sklearn Pipeline). No non-finite values occurred in the labelled pixels.
- **Model**: a clone of the existing pipeline (StandardScaler + RF: 125 trees, gini, max_depth 20,
  `class_weight='balanced_subsample'`, `random_state=5`) with the existing confidence weights (1 / confidence level).
  `oob_score` is switched off (it does not influence the trees). The forest can be grown in resumable chunks with
  `warm_start`; sklearn seeds the later trees exactly as in a single fit, so the result is the same forest.
- **Leakage checks** (`metrics/dataset_preparation_summary.json`): split lists disjoint, every pixel from a patch of its
  own split, no duplicate pixel keys, scaler/RF fitted on train only.
- **Feature importance**: MDI (impurity, train) is the primary ranking and the only input to Top-K selection.
  Permutation importance on a class-stratified validation sample (≤2000 px/class, 5 repeats, drop in macro F1)
  validates it; the per-class F1 drops of the same shuffles give the class-wise importance. The test split is never
  used to choose features; Top-K val scores are the selection-free comparison, test scores are reported.
- **Seeds**: numpy / sampling seed 0, RF `random_state=5`.
- **Prediction maps**: `predictions/maps/<patch>_rf_consolidated.tif` keep the georeferencing of the MARIDA patch; values 1–5.

