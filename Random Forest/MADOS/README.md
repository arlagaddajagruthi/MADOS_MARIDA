# Baseline Random Forest + SHAP analysis (MADOS)

The same pixel-level Random Forest pipeline as `..\MARIDA`, run on the **MADOS** dataset (15 classes).
It is built from the official MADOS code by I. Kakogeorgiou (`utils/stack_patches.py`, `utils/metrics.py`,
class mappings and band statistics in `utils/assets.py`) and the MARIDA RF code (feature engineering,
training, evaluation). The trained model is then explained with SHAP, as for MARIDA.

## 1. Folder layout

```
├── baseline-shap-analysis\Random Forest\MADOS\   <- this folder (code + everything the code generates)
│   ├── environment.yml
│   ├── utils\
│   │   ├── assets.py                # MADOS classes, band statistics, RF feature lists, file-name helpers
│   │   ├── metrics.py               # official MADOS metrics (confusion table in %)
│   │   ├── stack_patches.py         # official MADOS: upsample 20/60 m bands, stack 11 bands per crop
│   │   └── spectral_extraction.py   # turns rasters into .h5 feature tables
│   ├── random_forest\
│   │   ├── engineering_patches.py   # spectral-index / GLCM texture rasters
│   │   ├── random_forest.py         # RF model definition (scaler + RF pipeline)
│   │   ├── rf_metrics.py            # metrics, tables and plots -> metrics\
│   │   └── train_eval.py            # training, evaluation, predicted masks
│   ├── shap_analysis\               # shap_analysis.py, class_drivers.py + result sub-folders
│   ├── top_k_analysis\              # top-k SHAP feature retraining + comparison (step 10)
│   ├── metrics\                     # created by rf_metrics.py
│   ├── outputs\                     # created by the pipeline (patches, indices, texture, .h5, predicted masks)
│   └── logs\                        # created by train_eval.py
└── marine_pollution_detection\
    └── MADOS\                       <- dataset (READ-ONLY: nothing is written here)
        ├── Scene_0 ... Scene_173\   # 10\, 20\, 60\ folders with one GeoTIFF per band and crop
        └── splits\                  # train_X.txt / val_X.txt / test_X.txt  (Scene_<s>_<crop>)
```

All scripts look for the dataset at `C:/PROJECT/marine_pollution_detection/MADOS` (the `mados_path`
variable). If it is elsewhere, pass `--path <your MADOS folder>` to `stack_patches.py`,
`spectral_extraction.py` and `train_eval.py`. Only the scenes and the split lists are read; every
generated file goes to `outputs\` in this folder.

## 2. What is different from MARIDA

| | MARIDA | MADOS |
|---|---|---|
| Input | one 11-band GeoTIFF per 256×256 patch | one file per band, 10 / 20 / 60 m folders; **step 0 stacks them** into 11-band 240×240 crops (nearest-neighbour upsampling, as MariNeXt) |
| Classes | 15, merged to 11 (Wakes, Cloud Shadows, Waves, Mixed Water → Marine Water) | **all 15 kept**, as in MariNeXt |
| Pixel key | Date, Tile, Image, map X/Y | Scene, Crop, column / row in the crop (crops are not georeferenced) |
| Band centres | 440 … 2200 nm | ≈442–443 … 2186–2202 nm (Sentinel-2A vs 2B); the feature names (`nm440` …) are kept identical so both RFs and SHAP results line up |
| NaN filling in predicted masks | MARIDA band means | MADOS band means (official `dataset.py`) |
| SHAP split | test | **val** by default (`SHAP_SPLIT`): matches the MariNeXt SHAP analysis, keeps test unbiased for top-k |

The RF hyper-parameters, confidence weights, 25 features (11 bands + 8 indices + 6 GLCM textures),
metrics, SHAP analysis and top-k analysis are the same as for MARIDA.

## 3. Environment

The same `marida` conda environment as the MARIDA folder (`environment.yml` is identical):

```
cd "C:\PROJECT\baseline-shap-analysis\Random Forest\MADOS"
conda activate marida
```

## 4. Running the pipeline

Run every command from this folder with the `marida` environment active, **in this order**:

| # | Command | What it does | Writes to |
|---|---------|--------------|-----------|
| 0 | `python utils/stack_patches.py` | Upsamples the 20 m / 60 m bands and stacks the 11 bands of every crop; copies `_cl_`, `_conf_`, `_rep_` | `outputs\patches\` |
| 1 | `python utils/spectral_extraction.py --type s2` | 11 band values of every labelled pixel | `outputs\dataset.h5` |
| 2 | `python random_forest/engineering_patches.py --type indices` | 8 spectral indices per crop (NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI) | `outputs\indices\` |
| 3 | `python random_forest/engineering_patches.py --type texture` | 6 GLCM textures per crop. **Slowest step** (per-pixel loop, all but one CPU core). Re-running resumes where it stopped | `outputs\texture\` |
| 4 | `python utils/spectral_extraction.py --type indices` | Index values of labelled pixels | `outputs\dataset_si.h5` |
| 5 | `python utils/spectral_extraction.py --type texture` | Texture values of labelled pixels | `outputs\dataset_glcm.h5` |
| 6 | `python random_forest/train_eval.py` | Trains the RF on 25 features, evaluates on test, writes `metrics\` and predicted masks | `random_forest\rf_classifier.joblib`, `logs\`, `metrics\`, `outputs\predicted_rf\` |
| 7 | `python random_forest/rf_metrics.py` | Metrics + plots for the **saved** model (no retraining); also runs at the end of step 6 | `metrics\` |
| 8 | `python shap_analysis/shap_analysis.py` | SHAP analysis (see section 5) | `shap_analysis\...` |
| 9 | `python shap_analysis/class_drivers.py` | Support / oppose table from the saved SHAP values; also runs at the end of step 8 | `shap_analysis\Class_Wise_Analysis\` |
| 10 | `python top_k_analysis/top_k_analysis.py` | Retrains the RF on the top 5 / 10 / 15 SHAP features (+ all 25) and compares metrics | `top_k_analysis\results\` |

Steps 0–5 only need to be run **once**. The options of `train_eval.py`, `rf_metrics.py` and
`top_k_analysis.py` are the same as in the MARIDA README, except `--agg_to_water`, which defaults to
`[]` (no merging).

Runtime: step 3 (GLCM texture) took about 2.7 s per crop on a 12-core machine, i.e. roughly **2 hours**
for all 2,803 crops; steps 0–2 and 4–5 take minutes. MADOS has 1.48 million labelled pixels (762k train / 358k val / 361k test), about 1.8× MARIDA, so
training (step 6) and each top-k model take a few minutes.

## 5. SHAP analysis

Settings at the top of `shap_analysis/shap_analysis.py`:

| Setting | Default | Meaning |
|---------|---------|---------|
| `SHAP_SPLIT` | `val` | Split whose pixels are explained (`test` = exactly the MARIDA set-up) |
| `SAMPLES_PER_CLASS` | 1000 | Pixels explained per class (all if fewer) |
| `INTERACTION_PER_CLASS` | 100 | Pixels per class for interaction values; `0` skips them |
| `TOP_DEPENDENCE` | 3 | Dependence plots for the top-N features of each class |
| `TOP_K` | `[5, 10, 15]` | Top-k feature lists for `top_k_analysis` |

Result folders are the same as for MARIDA: `Global_Feature_Importance\`, `Class_Wise_Analysis\`
(incl. `class_drivers_table.md`), `Summary_Plots\`, `Dependence_Plots\`, `Individual_Predictions\`,
`Feature_Interactions\`, `Results_and_Reports\`. File names use `_and_` for "Waves & Wakes".

## 6. Notes

- **Rare classes.** Jellyfish, Oil Platform and Natural Organic Material have very few labelled
  pixels, so their scores and SHAP values are less stable than for the large water classes.
- **Comparing with MariNeXt.** The splits, the 15 classes and (with `SHAP_SPLIT = 'val'`) the
  explained split match the MariNeXt SHAP analysis in `..\..\MariNeXt\SHAP_Analysis`. RF SHAP values
  are in probability units and MariNeXt's in logits, so compare feature rankings and signs, not magnitudes.
