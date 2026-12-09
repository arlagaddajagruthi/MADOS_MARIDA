# SVM vs Random Forest and LightGBM on the consolidated classes: MARIDA

*MADOS: not run yet (folder and scripts are ready in `SVM/MADOS/consolidated_classes/`).*

**Bottom line.** The RBF SVM is the best of the three models on Marine Debris (test F1 0.780 vs 0.769 for
Random Forest and 0.758 for LightGBM) but the weakest overall (macro F1 0.878 vs 0.910 and 0.903), because it
over-predicts Non-Pollutants (precision 0.51, F1 0.659 vs 0.813 for RF). Its recall is very high on every class
(macro recall 0.962), so it trades false alarms for missed pixels.

All three models use the same 25 features (11 bands, 8 spectral indices, 6 GLCM textures), splits, consolidated
labels, ignored-pixel exclusion (Clouds), NaN handling and confidence weights.

## 1. Setup

| Item | Value |
|---|---|
| Model | StandardScaler (full training split) + `SVC(kernel='rbf', class_weight='balanced')`, confidence weights |
| Training sample | 12,904 of 364,117 training pixels: all Marine Debris (1,943) and Algae (1,961), 3,000 each of Water, Sediment-Laden Water and Non-Pollutants (seed 0) |
| C / gamma | C = 10, gamma = 0.04, chosen on a class-stratified validation sample from a 3 x 3 grid (`models/grid_search_val.csv`) |
| Support vectors | 1,251 |
| Tuned variant | per-class score offsets chosen on validation: Marine Debris -1.0, Algae -0.1, Water +1.0, Sediment-Laden Water +1.3, Non-Pollutants 0 (val macro F1 0.882 -> 0.907) |
| Evaluation | all 193,840 validation and 162,020 test pixels |

The test split was never used for any choice. Kernel SVMs scale roughly quadratically with the number of samples,
so training on all 364k pixels is not practical; the class-balanced sample keeps every rare-class pixel.

## 2. Overall test results

| Model | OA | Macro precision | Macro recall | Macro F1 | mIoU | Kappa |
|---|---|---|---|---|---|---|
| Random Forest | 0.9915 | **0.8920** | 0.9350 | **0.9099** | **0.8491** | 0.9831 |
| LightGBM (val-tuned) | **0.9944** | 0.8886 | 0.9191 | 0.9032 | 0.8400 | **0.9889** |
| SVM | 0.9862 | 0.7660 | **0.9687** | 0.8386 | 0.7524 | 0.9728 |
| SVM (val-tuned) | 0.9885 | 0.8259 | 0.9622 | 0.8777 | 0.8066 | 0.9773 |

## 3. Per-class test F1

| Class | Random Forest | LightGBM (val-tuned) | SVM | SVM (val-tuned) |
|---|---|---|---|---|
| **Marine Debris** | 0.769 | 0.758 | 0.643 | **0.780** |
| Algae | **0.981** | 0.974 | 0.908 | 0.966 |
| Water | 0.990 | **0.994** | 0.984 | 0.986 |
| Sediment-Laden Water | 0.996 | **0.999** | 0.998 | 0.997 |
| Non-Pollutants | **0.813** | 0.791 | 0.660 | 0.659 |

Tuned SVM, test (% of the true class): Marine Debris 90.8% correct (RF 90.6%, LightGBM 80.6%), with 3.7% to Water
and 3.1% to Algae; Non-Pollutants 94.1% correct; Water 97.4% correct, with 1.6% predicted as Non-Pollutants.
That last 1.6% is about 1,050 water pixels, which outnumber the 1,223 true Non-Pollutants pixels and explain the
low Non-Pollutants precision.

## 4. Feature importance (permutation, validation)

| | Top-10 features |
|---|---|
| SVM | nm865, NDWI, NDVI, nm783, CON, DIS, nm740, nm1600, NDMI, nm2200 |
| Random Forest (MDI) | NRD, NDVI, FDI, BSI, CON, NDWI, NDMI, nm665, FAI, nm1600 |

The SVM leans more on raw bands than the tree models do (total permutation importance: bands 0.68, indices 0.53,
textures 0.24), and its ranking agrees only weakly with RF's (Spearman 0.35 with RF's impurity ranking, 0.32 with
RF's permutation ranking). NDVI, NDWI and CON are important for all three models.

## 5. Top-K features (test)

| K | Macro F1 | mIoU | Marine Debris F1 |
|---|---|---|---|
| 5 | 0.691 | 0.623 | 0.098 |
| 10 | 0.828 | 0.746 | 0.601 |
| 15 | 0.838 | 0.756 | 0.644 |
| 20 | 0.840 | 0.755 | 0.649 |
| 25 | 0.839 | 0.752 | 0.643 |

(Plain SVM, ranked by validation permutation importance, same C and gamma.) The SVM needs about 15 features; with
5 it almost loses Marine Debris. For comparison, RF and LightGBM reach 0.856 and 0.851 macro F1 with 5 features.

## 6. Example maps by class

`SVM/MARIDA/consolidated_classes/results_consolidated/predictions/sample_maps_by_class/<class>/` holds one figure
per patch: RGB | ground truth | Random Forest | LightGBM | SVM, for the 3 test patches with the most labelled
pixels of each class (the same patches as the LightGBM examples). Only these 15 patches were mapped with the SVM.

| Class | Patch | Class px | RF % | LightGBM % | SVM % |
|---|---|---|---|---|---|
| Marine Debris | 22-12-20_18QYF_0 | 28 | 100.0 | 100.0 | 96.4 |
| Marine Debris | 17-7-16_51PTS_0 | 26 | 100.0 | 76.9 | 88.5 |
| Marine Debris | 27-1-19_16PCC_28 | 20 | 95.0 | 70.0 | 95.0 |
| Water | 19-9-18_16PDC_16 | 5,281 | 87.3 | 99.8 | 99.2 |
| Non-Pollutants | 14-9-18_16PCC_39 | 165 | 98.2 | 98.8 | 100.0 |
| Non-Pollutants | 30-8-18_16PCC_10 | 80 | 97.5 | 100.0 | 100.0 |

All three models get every Algae and Sediment-Laden Water example right, as well as the remaining Water and
Non-Pollutants examples (full list in `sample_maps_index.csv`). The ship examples show the SVM's characteristic
error: it outlines ships as visibly larger blobs than RF and LightGBM, catching every ship pixel but also
labelling the water around them as Non-Pollutants.

## 7. Run time

| Step | Time | Where |
|---|---|---|
| Load + grid search (9 fits) | 0.3 min | Claude cloud workspace, 2 CPUs |
| Final fit + scores for all val/test pixels | 0.4 min | same |
| Evaluation + offset tuning | 0.2 min | same |
| Permutation importance | 0.6 min | same |
| Top-K (4 models) | 1.4 min | same |
| **Train + evaluate total** | **2.9 min** | same |
| Example maps (15 patches) | under 2.5 min | user computer, 4-CPU VM |

## 8. Checks

- Confusion matrices are 5 x 5; predictions contain only valid class IDs (1-5).
- `argmax` of the one-vs-rest scores agrees with `SVC.predict` on 100% of 20,000 test pixels checked.
- No test data was used for C, gamma, offsets, or Top-K feature selection.

## 9. Takeaway

The SVM is worth keeping as a candidate for Marine Debris specifically (best F1 and recall among the three), and
as an ensemble member, since its errors differ from the tree models' (raw-band driven, over-segments ships rather
than missing pixels). As the main model it is not competitive with RF on MARIDA.
