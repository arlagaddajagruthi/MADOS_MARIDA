# LightGBM vs Random Forest on the consolidated MARIDA and MADOS classes

**Bottom line.** LightGBM matches the Random Forest but does not beat it on the test sets, and it does not
improve the pollutant classes. On MARIDA, RF stays slightly ahead (test macro F1 0.910 vs 0.903). On MADOS,
LightGBM with validation-tuned class weights is about 0.01 higher overall (macro F1 0.795 vs 0.783), driven
mainly by Algae; Marine Debris (+0.011) and Oil Spill (+0.008) move by less than run-to-run noise. The main
pollutant error, Oil Spill predicted as Water (30.5% of oil pixels with LightGBM, 28.3% with RF), is unchanged,
so a stronger per-pixel tree model does not fix it.

Both models use exactly the same 25 features (11 bands, 8 spectral indices, 6 GLCM textures), splits,
consolidated labels, ignored-pixel exclusion, NaN handling and confidence weights.

## 1. Setup

| | MARIDA | MADOS |
|---|---|---|
| Classes | 5 (Clouds ignored) | 6 |
| Train / val / test pixels | 364,117 / 193,840 / 162,020 | 761,717 / 358,121 / 361,147 |
| Class weighting chosen on val | `sqrt` (val macro F1 0.915 vs 0.869 for `balanced`) | `balanced` (0.846 vs 0.842 for `sqrt`) |
| Boosting rounds (early stopping on val macro F1) | 15 | 253 (1,518 trees) |
| Tuned class weights (val only) | close to 1 for every class | Marine Debris 0.20, Oil Spill 0.65, Algae 0.87, Water 1.56, SLW 10.0, Non-Pollutants 0.53 |
| Variant used for maps | `lgbm_tuned` | `lgbm_tuned` |

Parameters: learning rate 0.05, 63 leaves, min 40 samples per leaf, 80% feature and row subsampling, L2 1.0,
seed 0, deterministic. The test split was never used for any choice. Note that LightGBM's early stopping,
weighting rule and tuned weights were all chosen on validation, so its validation scores are optimistic
(MARIDA val macro F1 0.918 vs RF 0.882; MADOS 0.860 vs 0.820). The test scores below are the fair comparison.

## 2. Overall test results

| Dataset | Model | OA | Macro F1 | mIoU | Kappa |
|---|---|---|---|---|---|
| MARIDA | Random Forest | 0.9915 | **0.9099** | **0.8491** | 0.9831 |
| MARIDA | LightGBM | 0.9948 | 0.9028 | 0.8395 | 0.9898 |
| MARIDA | LightGBM (val-tuned) | 0.9944 | 0.9032 | 0.8400 | 0.9889 |
| MADOS | Random Forest | 0.8341 | 0.7834 | 0.6721 | 0.7376 |
| MADOS | LightGBM | 0.8347 | 0.7821 | 0.6724 | 0.7403 |
| MADOS | LightGBM (val-tuned) | **0.8437** | **0.7953** | **0.6885** | **0.7504** |

The two datasets have different class structures, so compare models within a dataset, not across datasets.

## 3. Per-class test F1

| Class | MARIDA RF | MARIDA LGBM | MARIDA LGBM tuned | MADOS RF | MADOS LGBM | MADOS LGBM tuned |
|---|---|---|---|---|---|---|
| **Marine Debris** | **0.769** | 0.756 | 0.758 | 0.567 | 0.532 | **0.578** |
| **Oil Spill** | – | – | – | 0.568 | **0.578** | 0.576 |
| Algae | **0.981** | 0.974 | 0.974 | 0.834 | 0.871 | **0.883** |
| Water | 0.990 | **0.994** | **0.994** | 0.845 | 0.845 | **0.856** |
| Sediment-Laden Water | 0.996 | **0.999** | **0.999** | 0.993 | **0.995** | 0.992 |
| Non-Pollutants | **0.813** | 0.790 | 0.791 | **0.893** | 0.872 | 0.886 |

Main confusions of the tuned LightGBM (test, % of the true class):

- MARIDA Marine Debris: 80.6% correct, 15.2% predicted as Water. Non-Pollutants: 81.7% correct, 10.2% as Water.
- MADOS Marine Debris: 81.3% correct, 14.0% predicted as Non-Pollutants (debris next to ships, see Section 6).
- MADOS Oil Spill: 69.2% correct, 30.5% predicted as Water; and 18.0% of Water is predicted as Oil Spill.

## 4. Feature importance

LightGBM's gain ranking agrees closely with the RF's impurity ranking (Spearman 0.79 on MARIDA, 0.86 on MADOS).

| | Top-10 features by LightGBM gain |
|---|---|
| MARIDA | FDI, nm665, CON, NDVI, nm560, nm842, NRD, NDWI, BSI, DIS |
| MADOS | NDVI, NRD, FDI, CON, FAI, nm440, NDMI, SI, NDWI, nm490 |

FDI, NDVI, NRD and the GLCM contrast (CON) are in the top 10 of both models on both datasets. Permutation
importance on validation agrees less well with gain (Spearman 0.69 on MARIDA, 0.56 on MADOS), as it did for RF.
Class-wise importances are in `feature_importance/classwise_permutation_importance.csv` and its heatmap.

## 5. Top-K features (test macro F1)

| K | MARIDA RF | MARIDA LGBM | MADOS RF | MADOS LGBM |
|---|---|---|---|---|
| 5 | **0.856** | 0.851 | 0.607 | **0.615** |
| 10 | **0.889** | 0.873 | **0.728** | 0.690 |
| 15 | **0.894** | 0.888 | 0.730 | **0.769** |
| 20 | **0.906** | 0.889 | **0.783** | 0.775 |
| 25 | **0.910** | 0.903 | **0.783** | 0.782 |

Each model uses its own ranking (RF: impurity; LightGBM: gain). Neither model reaches its full-feature score
with fewer than 20 features on MADOS.

## 6. Example maps by class

For each class, the three test patches with the most labelled pixels of that class are shown as
RGB | ground truth | Random Forest map | LightGBM map, in
`<DATASET>/consolidated_classes/results_consolidated/predictions/sample_maps_by_class/<class>/`.
The table gives the share of that class's labelled pixels each model gets right on the patch.

| Dataset | Class | Patch | Class px | RF % correct | LGBM % correct |
|---|---|---|---|---|---|
| MARIDA | Marine Debris | 22-12-20_18QYF_0 | 28 | 100.0 | 100.0 |
| MARIDA | Marine Debris | 17-7-16_51PTS_0 | 26 | 100.0 | 76.9 |
| MARIDA | Marine Debris | 27-1-19_16PCC_28 | 20 | 95.0 | 70.0 |
| MARIDA | Algae | 30-8-18_16PCC_23 | 237 | 100.0 | 100.0 |
| MARIDA | Water | 19-9-18_16PDC_16 | 5,281 | 87.3 | 99.8 |
| MARIDA | Non-Pollutants | 14-9-18_16PCC_39 | 165 | 98.2 | 98.8 |
| MADOS | Marine Debris | Scene_161_8 | 164 | 31.1 | 32.9 |
| MADOS | Marine Debris | Scene_167_12 | 59 | 79.7 | 88.1 |
| MADOS | Marine Debris | Scene_167_8 | 50 | 94.0 | 94.0 |
| MADOS | Oil Spill | Scene_156_8 | 3,931 | 96.4 | 98.5 |
| MADOS | Oil Spill | Scene_145_17 | 3,893 | 57.9 | 55.5 |
| MADOS | Oil Spill | Scene_155_6 | 3,845 | 25.2 | 19.5 |
| MADOS | Algae | Scene_152_27 | 401 | 4.5 | 22.2 |
| MADOS | Water | Scene_156_16 | 9,624 | 0.0 | 0.0 |
| MADOS | Non-Pollutants | Scene_150_2 | 612 | 46.9 | 20.3 |

(The full 15 + 18 rows, including the patches both models get fully right, are in each `sample_maps_index.csv`.)

What the failures show:

- **Oil Spill, Scene_155_6:** both models find only the bright core of the slick and call its fainter edges Water.
- **Water, Scene_156_16:** both models label the whole crop Oil Spill. The crop is uniform open water with no
  visible slick, so this is the reverse oil-water confusion seen in the confusion matrix.
- **Marine Debris, Scene_161_8:** bright ships with wakes; both models label the ships as Non-Pollutants (correct)
  but also most of the annotated debris beside them, so debris next to vessels is the main debris error on MADOS.

RF and LightGBM fail on the same patches in the same way, which again points to the per-pixel features rather
than the classifier as the limit.

## 7. Run time

| Step | MARIDA | MADOS | Where |
|---|---|---|---|
| Training (2 weighting rules) + evaluation + tuning | 0.9 min | 7.0 min | Claude cloud workspace, 2 CPUs |
| Feature importance (gain + permutation) | 0.1 min | 3.0 min | same |
| Top-K (4 models) | 0.8 min | 8.7 min | same |
| **Train + evaluate total** | **1.8 min** | **18.8 min** | same |
| Prediction maps | 17.5 min, all 359 test patches | 26.6 min for 170 crops, then stopped on request | user computer, 4-CPU VM |

MADOS is slower because it has twice the training pixels and early stopping kept 253 rounds (1,518 trees),
which also makes each map take about 9 s per crop (vs 2.3 s for the RF). MARIDA kept only 15 rounds.
MADOS full-map coverage is partial: 197 of 728 crops are in `predictions/maps/` (182 from the stopped run plus
15 computed for the per-class examples).

## 8. Checks

- Confusion matrices are 5 × 5 (MARIDA) and 6 × 6 (MADOS); predictions contain only valid class IDs.
- MARIDA maps agree exactly with the pixel-level test evaluation on all 162,020 labelled test pixels; 0 invalid IDs.
- Same features, feature order, preprocessing and splits as the RF (read from `Random Forest/<DATASET>/consolidated_classes/`).
- No test data was used for early stopping, class weighting, tuned weights or feature selection.

## 9. What this means for the next step

Per-pixel models have reached about the same ceiling on these features: RF and LightGBM differ by around 0.01
macro F1 and make the same pollutant errors. Further gains on Marine Debris and Oil Spill need spatial context
(MariNeXt, U-Net, SegFormer, as in the earlier model review) or another sensor (Sentinel-1 for oil), not another
tree ensemble. Of the cheap levers tested here, validation-tuned class weights helped MADOS overall a little
and should be kept for any tree model; they did not help MARIDA.
