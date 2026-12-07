# Baseline Random Forest + SHAP analysis (MARIDA)

This trains a pixel-level Random Forest on the MARIDA dataset. It is based on the official MARIDA random forest code by I. Kakogeorgiou, and the trained model is used later for SHAP analysis.

> MADOS is **not** supported yet. These scripts expect MARIDA's folder layout and class names.

## 1. Folder layout

```
├── baseline-shap-analysis\Random Forest\MARIDA\   <- this folder (code + everything the code generates)
│   ├── environment.yml
│   ├── random_forest\
│   │   ├── engineering_patches.py   # makes spectral-index / GLCM texture rasters
│   │   ├── random_forest.py         # RF model definition (scaler + RF pipeline)
│   │   ├── rf_metrics.py            # metrics, tables and plots -> metrics\
│   │   └── train_eval.py            # training, evaluation, predicted masks
│   ├── utils\
│   │   ├── assets.py                # class names, feature lists, mappings
│   │   ├── metrics.py               # confusion matrix and metrics
│   │   └── spectral_extraction.py   # turns rasters into .h5 feature tables
│   ├── top_k_analysis\              # top-k SHAP feature retraining + comparison (step 9)
│   ├── metrics\                     # created by rf_metrics.py (see section 3b)
│   ├── shap_analysis\               # shap_analysis.py + result sub-folders (see section 4)
│   ├── outputs\                     # created by the pipeline (indices, texture, .h5, predicted masks)
│   └── logs\                        # created by train_eval.py
└── marine_pollution_detection\
    └── MARIDA\                      <- dataset (original release, READ-ONLY: nothing is written here)
        ├── patches\                 # 1381 patches (+ _cl / _conf label files)
        ├── splits\                  # train_X.txt / val_X.txt / test_X.txt
        ├── shapefiles\
        └── labels_mapping.txt
```

All scripts look for the dataset at `C:/PROJECT/marine_pollution_detection/MARIDA` by default (the `marida_path` variable in each script). If your dataset is somewhere else, either change `marida_path` or pass `--path <your MARIDA folder>` to every command below.

The dataset folder is only **read** (patches and splits). Every generated file goes to `Random Forest\MARIDA\outputs\` (the `out_path` variable in each script).

## 2. Environment setup (one time)

1. Install **Miniforge** (conda) from https://github.com/conda-forge/miniforge/releases. Use the Windows x86_64 installer and choose a "Just Me" install.
2. Open **Miniforge Prompt** from the Start menu, or a PowerShell where `conda init powershell` has been run.
3. Create and activate the environment:

   ```
   cd "C:\PROJECT\baseline-shap-analysis\Random Forest\MARIDA"
   conda env create -f environment.yml
   conda activate marida
   ```

   If `environment.yml` changes later, update an existing environment with:

   ```
   conda env update -n marida -f environment.yml
   ```

Main packages (all from conda-forge): Python 3.13, numpy 2, pandas 2.3, pytables, GDAL, rasterio, scikit-image, scikit-learn, joblib, tqdm, shap, matplotlib.

## 3. Running the pipeline

Run every command from this folder (`C:\PROJECT\baseline-shap-analysis\Random Forest\MARIDA`) with the `marida` environment active. **Run the steps in this order**, because each step uses files made by the one before it.

| # | Command | What it does | Writes to (inside `outputs\`) |
|---|---------|--------------|----------------------------------|
| 1 | `python utils/spectral_extraction.py --type s2` | Extracts the 11 Sentinel-2 band values for every labelled pixel | `dataset.h5` |
| 2 | `python random_forest/engineering_patches.py --type indices` | Computes 8 spectral indices per patch (NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI) | `indices\` |
| 3 | `python random_forest/engineering_patches.py --type texture` | Computes 6 GLCM texture features per patch (CON, DIS, HOMO, ENER, COR, ASM). **Very slow** (per-pixel loop), runs in parallel on all but one CPU core | `texture\` |
| 4 | `python utils/spectral_extraction.py --type indices` | Extracts index values for labelled pixels | `dataset_si.h5` |
| 5 | `python utils/spectral_extraction.py --type texture` | Extracts texture values for labelled pixels | `dataset_glcm.h5` |
| 6 | `python random_forest/train_eval.py` | Trains the RF on 25 features (11 bands + 8 indices + 6 textures), evaluates on the test set, writes predicted masks | `predicted_rf\` |
| 7 | `python random_forest/rf_metrics.py` | Metrics + plots for the **saved** model (no retraining). Also runs automatically at the end of step 6 | `metrics\` (in this folder) |
| 8 | `python shap_analysis/shap_analysis.py` | SHAP analysis of the trained RF (see section 4) | `shap_analysis\...` |
| 9 | `python top_k_analysis/top_k_analysis.py` | Retrains the RF on the top 5 / 10 / 15 SHAP features (+ all 25) and compares metrics (see `top_k_analysis\README.md`) | `top_k_analysis\results\` |

Steps 1–5 only need to be run **once**. After that you can re-run step 6 (and 7–9) as often as you like. Step 7 alone is enough to regenerate metrics and plots from the saved `rf_classifier.joblib`.

### The 25 features

| Group | Features |
|-------|----------|
| Sentinel-2 bands (11) | nm440, nm490, nm560, nm665, nm705, nm740, nm783, nm842, nm865, nm1600, nm2200 |
| Spectral indices (8) | NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI |
| GLCM texture (6) | CON (contrast), DIS (dissimilarity), HOMO (homogeneity), ENER (energy), COR (correlation), ASM (angular second moment) |

### Outputs

| Output | Location |
|--------|----------|
| Trained model | `random_forest\rf_classifier.joblib` (in this repo) |
| Log incl. confusion matrix, IoU, precision, recall, F1, OA | `logs\evaluation_rf.log` (in this repo, created automatically) |
| Feature tables | `outputs\dataset.h5`, `dataset_si.h5`, `dataset_glcm.h5` |
| Derived rasters | `outputs\indices\`, `outputs\texture\` |
| Predicted test masks | `outputs\predicted_rf\*_rf.tif` |
| Metrics, tables and plots | `metrics\` (see section 3b) |
| SHAP results | `shap_analysis\` sub-folders |

### Useful options for `train_eval.py`

| Option | Default | Meaning |
|--------|---------|---------|
| `--eval_set` | `test` | `val` evaluates on the validation split instead |
| `--predict_masks` | `True` | `False` skips writing predicted masks (faster) |
| `--gen_masks_path` | `outputs\predicted_rf` | Where predicted masks are written |
| `--agg_to_water` | `'["Mixed Water", "Wakes", "Cloud Shadows", "Waves"]'` | Classes merged into *Marine Water* (as in the MARIDA paper, which leaves 11 classes) |
| `--save_metrics` | `True` | `False` skips the `metrics\` folder (see section 3b) |
| `--path` | MARIDA folder | Dataset location |

Example:

```
python random_forest/train_eval.py --eval_set val --predict_masks False
```

### Optional extra features (not used by the RF)

`engineering_patches.py` also supports `--type spatial` (20 multiscale features) and `--type lbp` (local binary patterns). These are **not** part of the default 25-feature RF and are not needed to run the pipeline.

## 3b. Metrics and plots (`rf_metrics.py`)

Evaluates the saved model on the chosen splits and stores every metric as CSV/JSON/text plus PNG plots in `metrics\`:

```
python random_forest/rf_metrics.py                        # val + test (default)
python random_forest/rf_metrics.py --splits train val test
python random_forest/rf_metrics.py --perm_per_class 0     # skip permutation importance (faster)
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--splits` | `val test` | Any of `train`, `val`, `test` |
| `--perm_per_class` | `2000` | Test pixels per class used for permutation importance; `0` skips it |
| `--model` | `random_forest\rf_classifier.joblib` | Model to evaluate |
| `--out` | `metrics\` | Output folder |
| `--agg_to_water` | same as `train_eval.py` | Must match what the model was trained with |

**Metrics.** Overall: OA, balanced accuracy (mPA), Cohen's kappa, MCC, macro and weighted precision/recall/F1, mIoU, weighted IoU, macro ROC-AUC and average precision (one-vs-rest), log loss, and the forest's OOB score. Per class: precision, recall, F1, IoU, ROC-AUC, average precision, true and predicted pixel counts.

| File | Contents |
|------|----------|
| `summary_overall.csv`, `metrics_summary.json`, `metrics_report.txt` | All overall + per-class metrics for every split |
| `overall_metrics_by_split.png`, `per_class_f1_by_split.png` (+ `.csv`) | Split comparison (overfitting check) |
| `feature_importance_mdi.png/.csv` | Impurity-based importance of the 25 features, coloured by group |
| `permutation_importance.png/.csv` | Drop in macro F1 when each feature is shuffled (test split, stratified sample) |
| `<split>\per_class_metrics.csv`, `classification_report.txt` | Per-class table, sklearn report and the MARIDA-style confusion table |
| `<split>\confusion_matrix.csv`, `confusion_matrix_normalized.csv` | Raw and row-normalised confusion matrices |
| `<split>\confusion_matrix_counts.png`, `confusion_matrix_normalized.png` | Confusion-matrix heatmaps (log counts / % of true class) |
| `<split>\per_class_precision_recall_f1.png`, `per_class_iou.png` | Per-class scores |
| `<split>\roc_curves.png`, `pr_curves.png` | One-vs-rest ROC and precision-recall curves, one panel per class |
| `<split>\class_support.png` | True vs predicted pixels per class |
| `<split>\prediction_confidence.png` | Confidence (tree vote share) of correct vs misclassified pixels |

## 4. SHAP analysis

Run after step 6 (it needs `random_forest\rf_classifier.joblib` and the `.h5` tables in `outputs\`):

```
python shap_analysis/shap_analysis.py
```

**What it explains:** pixels from the **test set**, up to **1000 per class** (11 classes after the water aggregation, fixed seed 0). The RF inside the saved pipeline is explained with `shap.TreeExplainer` on scaled features. Plots show the original (unscaled) feature values.

**Settings** (top of `shap_analysis.py`):

| Setting | Default | Meaning |
|---------|---------|---------|
| `SAMPLES_PER_CLASS` | 1000 | Test pixels explained per class |
| `INTERACTION_PER_CLASS` | 100 | Pixels per class for interaction values (slow); `0` skips them |
| `TOP_DEPENDENCE` | 5 | Dependence plots for the top-N features of each class |
| `TOP_K` | `[5, 10, 15]` | Top-k feature lists saved in `Results_and_Reports\` |
| `SEED` | 0 | Random seed for the pixel sample |

**Results:**

| Folder | Contents |
|--------|----------|
| `Global_Feature_Importance\` | Overall feature ranking (mean \|SHAP\| over all classes): bar chart, chart split by class, CSV |
| `Class_Wise_Analysis\` | Class × feature importance heatmap + CSV, one bar chart per class; `class_drivers_table.md/.csv`: features that support / oppose each class (mean signed SHAP), with `classwise_mean_signed_shap.csv/_heatmap.png`. Regenerate from saved SHAP values with `python shap_analysis/class_drivers.py` |
| `Summary_Plots\` | One beeswarm plot per class (how high/low feature values push towards or away from that class) |
| `Dependence_Plots\` | SHAP value vs. feature value for the top 5 features of each class (55 plots) |
| `Individual_Predictions\` | Waterfall plot explaining one correctly classified pixel per class + CSV of which pixels |
| `Feature_Interactions\` | 25×25 heatmap of how strongly feature pairs act together, CSV matrix, top 15 pairs |
| `Results_and_Reports\` | Top 5 / 10 / 15 features (`top_5_features.csv/.png`, `top_10_…`, `top_15_…`), raw SHAP values (`shap_values.npz`), list of explained pixels, text summary `shap_report.txt` (global and per-class top 5 / 10 / 15) |

**Runtime:** the interaction values are the slowest part (roughly 25× the work per pixel compared with normal SHAP values, hence the smaller sample).

## 5. Changes from the original MARIDA code

- Paths: the scripts were moved up one folder level (no `semantic_segmentation\` parent), so the root path was changed from `up(up(up(...)))` to `up(up(...))`. The dataset path now defaults to the external MARIDA folder.
- Outputs redirected: the scripts read patches/splits from MARIDA but write and read all generated files (`indices\`, `texture\`, `.h5` tables, `predicted_rf\`) in this repo's `outputs\` folder (`out_path` variable), so the dataset folder is never modified.
- The `logs\` folder is created automatically.
- `--predict_masks False` now works (before, it was treated as `True`).
- Updated for current libraries: scikit-image `graycomatrix`/`graycoprops` (with a fallback to the old names), rasterio `dst.write(arr, band)` instead of the deprecated `write_band`, GLCM input cast to `uint8`.
- `environment.yml` reduced to only the packages used, updated to current versions, plus `shap` and `matplotlib`.
