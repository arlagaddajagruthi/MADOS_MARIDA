# Consolidated-class MariNeXt (11 bands, 6 classes): MADOS test results

Input: the 11 Sentinel-2 bands only (original MariNeXt input and normalisation, no spectral indices). Untouched MADOS test split, annotated pixels only (the same pixels as the Random Forest consolidated experiment), EMA checkpoint with the best validation macro F1, 8x test-time augmentation.

Class mapping (as the Random Forest experiment): **Marine Debris** = Marine Debris; **Oil Spill** = Oil Spill; **Algae** = Dense Sargassum, Sparse Floating Algae; **Water** = Marine Water, Foam, Turbid Water, Shallow Water, Waves & Wakes; **Sediment-Laden Water** = Sediment-Laden Water; **Non-Pollutants** = Natural Organic Material, Ship, Oil Platform, Jellyfish, Sea snot

## Table 1: 11-band consolidated MariNeXt per run

| Run | Seed | Best epoch | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Single pass F1 (%) | Last epoch F1 (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| run_1 | 0 | 61 | 81.8 | 73.5 | 91.5 | 80.0 | 88.0 | 0.861 | 81.1 | 79.3 |

## Table 2: all models on the same test pixels, 6 classes

Models trained on 15 classes are evaluated after merging their predictions and labels into the 6 classes (sum of the confusion-matrix blocks), so every row uses the same classes and pixels. mean ± std over runs where there are several.

| Model | Runs | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Test pixels |
|---|---|---|---|---|---|---|---|---|
| MariNeXt 11-band, trained on 6 classes | 1 | 81.8 | 73.5 | 91.5 | 80.0 | 88.0 | 0.861 | 361,147 |
| MariNeXt 19ch (11 bands + 8 indices), trained on 6 classes | 1 | 82.5 | 74.1 | 92.2 | 78.7 | 90.6 | 0.874 | 361,147 |
| MariNeXt 11-band (published), 15 classes, merged to 6 | 5 | 85.4 ± 0.9 | 77.7 ± 1.1 | 93.6 ± 0.5 | 85.8 ± 1.0 | 86.8 ± 0.7 | 0.892 | 361,147 |
| MariNeXt 19ch, trained on 15 classes, merged to 6 | 5 | 84.8 ± 0.9 | 76.5 ± 1.1 | 90.6 ± 1.0 | 82.4 ± 1.5 | 89.1 ± 0.4 | 0.848 | 361,147 |
| Random Forest 25 features, trained on 6 classes | 1 | 78.3 | 67.2 | 83.4 | 78.5 | 81.5 | 0.738 | 361,147 |

## Table 3: class-wise F1 (%)

| Model | Marine Debris | Oil Spill | Algae | Water | Sediment-Laden Water | Non-Pollutants |
|---|---|---|---|---|---|---|
| MariNeXt 11-band, trained on 6 classes | 40.7 | 75.1 | 97.2 | 93.0 | 99.6 | 85.4 |
| MariNeXt 19ch (11 bands + 8 indices), trained on 6 classes | 44.6 | 79.8 | 97.6 | 93.2 | 99.9 | 80.1 |
| MariNeXt 11-band (published), 15 classes, merged to 6 | 50.8 ± 4.4 | 78.2 ± 2.0 | 96.2 ± 1.0 | 94.7 ± 0.5 | 99.5 ± 1.0 | 92.7 ± 1.2 |
| MariNeXt 19ch, trained on 15 classes, merged to 6 | 55.4 ± 2.6 | 73.7 ± 2.9 | 96.1 ± 1.0 | 91.5 ± 1.1 | 99.3 ± 0.5 | 92.8 ± 2.1 |
| Random Forest 25 features, trained on 6 classes | 56.7 | 56.8 | 83.4 | 84.5 | 99.3 | 89.3 |

## Table 4: class-wise IoU (%)

| Model | Marine Debris | Oil Spill | Algae | Water | Sediment-Laden Water | Non-Pollutants |
|---|---|---|---|---|---|---|
| MariNeXt 11-band, trained on 6 classes | 25.5 | 60.1 | 94.6 | 86.9 | 99.3 | 74.6 |
| MariNeXt 19ch (11 bands + 8 indices), trained on 6 classes | 28.7 | 66.4 | 95.3 | 87.3 | 99.9 | 66.8 |
| MariNeXt 11-band (published), 15 classes, merged to 6 | 34.2 ± 4.1 | 64.3 ± 2.7 | 92.7 ± 1.9 | 90.0 ± 0.8 | 99.0 ± 1.9 | 86.4 ± 2.0 |
| MariNeXt 19ch, trained on 15 classes, merged to 6 | 38.4 ± 2.5 | 58.4 ± 3.7 | 92.5 ± 1.8 | 84.4 ± 1.8 | 98.7 ± 1.1 | 86.6 ± 3.7 |
| Random Forest 25 features, trained on 6 classes | 39.6 | 39.7 | 71.5 | 73.2 | 98.5 | 80.7 |

## Confusion matrix of the 11-band consolidated MariNeXt (row-normalised, %, runs pooled)

| GT \ Pred | MD | Oil | Algae | Water | SLWater | NonPoll | GT pixels | Recall (%) |
|---|---|---|---|---|---|---|---|---|
| **MD** | **79.1** | 0.4 | 1.0 | 4.2 | 0.0 | 15.2 | 973 | 79.1 |
| **Oil** | 0.4 | **79.3** | 0.0 | 20.3 | 0.0 | 0.1 | 51,528 | 79.3 |
| **Algae** | 0.6 | 0.0 | **95.9** | 3.1 | 0.0 | 0.3 | 3,089 | 95.9 |
| **Water** | 0.3 | 7.9 | 0.0 | **91.5** | 0.0 | 0.3 | 201,153 | 91.5 |
| **SLWater** | 0.0 | 0.0 | 0.0 | 0.0 | **99.4** | 0.6 | 93,254 | 99.4 |
| **NonPoll** | 10.6 | 4.8 | 0.1 | 0.5 | 1.2 | **82.9** | 11,150 | 82.9 |

## Validation (best epoch, single pass, EMA)

| Run | Best epoch | Val macro F1 (%) | Val mIoU (%) | Training time (min) |
|---|---|---|---|---|
| run_1 | 61 | 85.0 | 76.7 | 354 |

Notes: metrics follow the MariNeXt conventions (metrics.py); with all 6 classes present they equal the sklearn values of the Random Forest scripts. The Random Forest is a pixel classifier (25 features incl. GLCM textures); MariNeXt is a segmentation network on 11 bands (this model) or 19 channels (11 bands + 8 indices). The reference rows are read from the result folders of those experiments.
