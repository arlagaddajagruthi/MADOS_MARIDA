# Random Forest on the consolidated MADOS classes (6 classes)

New, self-contained experiment next to the existing implementation in `Random Forest/MADOS/`
(which is only **read**: its `random_forest/random_forest.py` model definition and
`random_forest/engineering_patches.py` index formulas are imported, nothing there is changed).
All outputs go to `results_consolidated/`.

## Class mapping

| New ID | Consolidated class | Original MADOS classes |
|---|---|---|
| 1 | Marine Debris | Marine Debris |
| 2 | Oil Spill | Oil Spill |
| 3 | Algae | Dense Sargassum, Sparse Floating Algae |
| 4 | Water | Marine Water, Turbid Water, Shallow Water, Foam, Waves & Wakes |
| 5 | Sediment-Laden Water | Sediment-Laden Water |
| 6 | Non-Pollutants | Natural Organic Material, Ship, Oil Platform, Jellyfish, Sea snot |

The mapping lives in `configuration/config.py` (`MAPPING`) and is validated by `class_mapping.py`
(every original class mapped exactly once, every consolidated class non-empty, pixel counts preserved).
No MADOS class is ignored; label 0 only marks unlabelled pixels, which are never extracted.

## Folder layout

```
consolidated_classes/
├── configuration/config.py        # dataset path, classes, mapping, band means, features, seeds, K list
├── dataset_io.py                  # reads one crop of the original dataset (read only)
├── glcm_vectorized.py             # the 6 GLCM textures, identical to engineering_patches.texture(), vectorised
├── cc_utils.py                    # paths, logging, label mapping, NaN handling, resumable RF fitting / prediction
├── extract_features.py            # step 1: 25 features of every labelled pixel (original labels kept)
├── class_mapping.py               # step 2: mapping validation + class distribution report (before training)
├── train_eval_consolidated.py     # step 3: train, evaluate (val + test), MDI + permutation importance
├── top_k_analysis/top_k_analysis.py   # step 4: Top-5/10/15/20 models vs the full 25-feature model
├── predict_maps.py                # step 5: prediction maps of every test crop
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

The dataset is expected at `MADOS_MARIDA/MADOS` (two levels above `Random Forest`); otherwise set the environment
variable `MADOS_PATH` to the dataset folder.

## Method notes

- **Features**: the existing 25 features in the existing order: 11 bands (`nm440` … `nm2200`), 8 indices
  (NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI; formulas imported from `../random_forest/engineering_patches.py`)
  and 6 GLCM textures (CON, DIS, HOMO, ENER, COR, ASM; 13×13 window, 17 grey levels, 4 directions, averaged).
  `glcm_vectorized.py` computes the textures for many pixels at once with numpy; it is checked against the
  original per-pixel skimage code at run time (maximum difference 0 / ~1e-29 on 300 pixels per split). Only labelled
  pixels are computed for training; full crops for the maps. No intermediate rasters are written.
- **Same preprocessing everywhere**: NaN/inf band values → dataset band mean, NaN/inf index/texture values → 0
  (as in the existing predicted-mask code), applied identically to train, val, test and maps; the StandardScaler is
  fitted on train only (sklearn Pipeline). No non-finite values occurred in the labelled pixels.
- **Model**: a clone of the existing pipeline (StandardScaler + RF: 125 trees, gini, max_depth 20,
  `class_weight='balanced_subsample'`, `random_state=5`) with the existing confidence weights (1 / confidence level).
  `oob_score` is switched off (it does not influence the trees). The forest can be grown in resumable chunks with
  `warm_start`; sklearn seeds the later trees exactly as in a single fit, so the result is the same forest.
- **Leakage checks** (`metrics/dataset_preparation_summary.json`): split lists disjoint, every pixel from a crop of its
  own split, no duplicate pixel keys, scaler/RF fitted on train only.
- **Feature importance**: MDI (impurity, train) is the primary ranking and the only input to Top-K selection.
  Permutation importance on a class-stratified validation sample (≤2000 px/class, 5 repeats, drop in macro F1)
  validates it; the per-class F1 drops of the same shuffles give the class-wise importance. The test split is never
  used to choose features; Top-K val scores are the selection-free comparison, test scores are reported.
- **Seeds**: numpy / sampling seed 0, RF `random_state=5`.
- **Band stacking**: the 20 m / 60 m bands are upsampled to 10 m with nearest neighbour and stacked in wavelength order in memory, exactly as the existing `utils/stack_patches.py` (nothing is written).
- **Excluded crop**: `Scene_1_2` (train split) has no 10 m label file (`Scene_1/10/Scene_1_L2R_cl_2.tif`) in this copy of MADOS. Like the existing pipeline, which also reads the labels only from the 10 m folder, it is skipped; it is listed under `excluded_crops_without_labels` in `features/feature_extraction_summary.json`.
- **Prediction maps**: MADOS crops are not georeferenced; the maps carry the metadata of the crop's 10 m band; values 1–6.

