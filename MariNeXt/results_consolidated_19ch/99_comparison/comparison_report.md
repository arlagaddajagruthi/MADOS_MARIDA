# Consolidated-class MariNeXt (bands11_indices8, 6 classes): MADOS test results

Untouched MADOS test split, annotated pixels only (the same pixels as the Random Forest consolidated experiment), EMA checkpoint with the best validation macro F1, 8x test-time augmentation.

Class mapping (as the Random Forest experiment): **Marine Debris** = Marine Debris; **Oil Spill** = Oil Spill; **Algae** = Dense Sargassum, Sparse Floating Algae; **Water** = Marine Water, Foam, Turbid Water, Shallow Water, Waves & Wakes; **Sediment-Laden Water** = Sediment-Laden Water; **Non-Pollutants** = Natural Organic Material, Ship, Oil Platform, Jellyfish, Sea snot

## Table 1: consolidated MariNeXt per run

| Run | Seed | Best epoch | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Single pass F1 (%) | Last epoch F1 (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| run_1 | 0 | 80 | 82.5 | 74.1 | 92.2 | 78.7 | 90.6 | 0.874 | 83.0 | 82.5 |

## Table 2: all models on the same test pixels, 6 classes

Models trained on 15 classes are evaluated after merging their predictions and labels into the 6 classes (sum of the confusion-matrix blocks), so every row uses the same classes and pixels. mean ± std over runs where there are several.

| Model | Runs | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Test pixels |
|---|---|---|---|---|---|---|---|---|
| MariNeXt 19ch, trained on 6 classes | 1 | 82.5 | 74.1 | 92.2 | 78.7 | 90.6 | 0.874 | 361,147 |
| MariNeXt 19ch, trained on 15 classes, merged to 6 | 5 | 84.8 ± 0.9 | 76.5 ± 1.1 | 90.6 ± 1.0 | 82.4 ± 1.5 | 89.1 ± 0.4 | 0.848 | 361,147 |
| MariNeXt 19ch, trained on 15 classes, merged to 6 (run_1, same seed) | 1 | 84.8 | 76.5 | 89.6 | 82.1 | 89.8 | 0.834 | 361,147 |
| MariNeXt 11-band (published), 15 classes, merged to 6 | 5 | 85.4 ± 0.9 | 77.7 ± 1.1 | 93.6 ± 0.5 | 85.8 ± 1.0 | 86.8 ± 0.7 | 0.892 | 361,147 |
| Random Forest 25 features, trained on 6 classes | 1 | 78.3 | 67.2 | 83.4 | 78.5 | 81.5 | 0.738 | 361,147 |

## Table 3: class-wise F1 (%)

| Model | Marine Debris | Oil Spill | Algae | Water | Sediment-Laden Water | Non-Pollutants |
|---|---|---|---|---|---|---|
| MariNeXt 19ch, trained on 6 classes | 44.6 | 79.8 | 97.6 | 93.2 | 99.9 | 80.1 |
| MariNeXt 19ch, trained on 15 classes, merged to 6 | 55.4 ± 2.6 | 73.7 ± 2.9 | 96.1 ± 1.0 | 91.5 ± 1.1 | 99.3 ± 0.5 | 92.8 ± 2.1 |
| MariNeXt 19ch, trained on 15 classes, merged to 6 (run_1, same seed) | 56.5 | 71.4 | 96.7 | 90.4 | 99.9 | 93.8 |
| MariNeXt 11-band (published), 15 classes, merged to 6 | 50.8 ± 4.4 | 78.2 ± 2.0 | 96.2 ± 1.0 | 94.7 ± 0.5 | 99.5 ± 1.0 | 92.7 ± 1.2 |
| Random Forest 25 features, trained on 6 classes | 56.7 | 56.8 | 83.4 | 84.5 | 99.3 | 89.3 |

## Table 4: class-wise IoU (%)

| Model | Marine Debris | Oil Spill | Algae | Water | Sediment-Laden Water | Non-Pollutants |
|---|---|---|---|---|---|---|
| MariNeXt 19ch, trained on 6 classes | 28.7 | 66.4 | 95.3 | 87.3 | 99.9 | 66.8 |
| MariNeXt 19ch, trained on 15 classes, merged to 6 | 38.4 ± 2.5 | 58.4 ± 3.7 | 92.5 ± 1.8 | 84.4 ± 1.8 | 98.7 ± 1.1 | 86.6 ± 3.7 |
| MariNeXt 19ch, trained on 15 classes, merged to 6 (run_1, same seed) | 39.3 | 55.5 | 93.6 | 82.4 | 99.8 | 88.2 |
| MariNeXt 11-band (published), 15 classes, merged to 6 | 34.2 ± 4.1 | 64.3 ± 2.7 | 92.7 ± 1.9 | 90.0 ± 0.8 | 99.0 ± 1.9 | 86.4 ± 2.0 |
| Random Forest 25 features, trained on 6 classes | 39.6 | 39.7 | 71.5 | 73.2 | 98.5 | 80.7 |

## Confusion matrix of the consolidated MariNeXt (row-normalised, %, runs pooled)

| GT \ Pred | MD | Oil | Algae | Water | SLWater | NonPoll | GT pixels | Recall (%) |
|---|---|---|---|---|---|---|---|---|
| **MD** | **81.7** | 0.0 | 0.5 | 2.6 | 0.0 | 15.2 | 973 | 81.7 |
| **Oil** | 0.2 | **86.7** | 0.0 | 13.0 | 0.1 | 0.1 | 51,528 | 86.7 |
| **Algae** | 0.8 | 0.0 | **97.1** | 1.9 | 0.0 | 0.2 | 3,089 | 97.1 |
| **Water** | 0.3 | 7.7 | 0.0 | **90.2** | 0.0 | 1.7 | 201,153 | 90.2 |
| **SLWater** | 0.0 | 0.0 | 0.0 | 0.0 | **100.0** | 0.0 | 93,254 | 100.0 |
| **NonPoll** | 9.7 | 1.5 | 0.0 | 0.7 | 0.1 | **88.1** | 11,150 | 88.1 |

## Validation (best epoch, single pass, EMA)

| Run | Best epoch | Val macro F1 (%) | Val mIoU (%) | Training time (min) |
|---|---|---|---|---|
| run_1 | 80 | 87.8 | 80.4 | 253 |

Notes: metrics follow the MariNeXt conventions (../marinext_indices/metrics.py); with all 6 classes present they equal the sklearn values of the Random Forest scripts. The Random Forest is a pixel classifier (25 features incl. GLCM textures); MariNeXt is a segmentation network on 19 channels.
