# MariNeXt 19ch on MARIDA, 5 consolidated classes: test results

Input: 19 features = the 11 Sentinel-2 bands + 8 spectral indices (NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI), standardised with MARIDA training-split statistics. Untouched MARIDA test split, labelled pixels only (ignored classes excluded), EMA checkpoint with the best validation macro F1, 8x test-time augmentation.

Classes: **Marine Debris** = Marine Debris; **Algae** = Dense Sargassum, Sparse Sargassum; **Water** = Marine Water, Foam, Turbid Water, Shallow Water, Waves, Cloud Shadows, Wakes, Mixed Water; **Sediment-Laden Water** = Sediment-Laden Water; **Non-Pollutants** = Natural Organic Material, Ship; ignored: Clouds

## Table 1: MariNeXt per run

| Run | Seed | Best epoch | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Single pass F1 (%) | Last epoch F1 (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| run_1 | 0 | 62 | 82.9 | 76.5 | 99.0 | 79.4 | 94.3 | 0.980 | 82.8 | 83.2 |

## Table 2: all models on the same test pixels

| Model | Runs | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Test pixels |
|---|---|---|---|---|---|---|---|---|
| MariNeXt 19ch, 11 bands + 8 indices (5 classes) | 1 | 82.9 | 76.5 | 99.0 | 79.4 | 94.3 | 0.980 | 162,020 |
| MariNeXt 11-band (same classes) | 1 | 82.1 | 76.1 | 99.1 | 79.5 | 90.4 | 0.983 | 162,020 |
| Random Forest (MARIDA, 5 consolidated classes) | 1 | 91.0 | 84.9 | 99.1 | 89.2 | 93.5 | 0.983 | 162,020 |

## Table 3: class-wise F1 (%)

| Model | Marine Debris | Algae | Water | Sediment-Laden Water | Non-Pollutants |
|---|---|---|---|---|---|
| MariNeXt 19ch, 11 bands + 8 indices (5 classes) | 38.1 | 97.2 | 98.9 | 99.9 | 80.2 |
| MariNeXt 11-band (same classes) | 35.2 | 98.7 | 99.1 | 100.0 | 77.7 |
| Random Forest (MARIDA, 5 consolidated classes) | 76.9 | 98.1 | 99.0 | 99.6 | 81.3 |

## Table 4: class-wise IoU (%)

| Model | Marine Debris | Algae | Water | Sediment-Laden Water | Non-Pollutants |
|---|---|---|---|---|---|
| MariNeXt 19ch, 11 bands + 8 indices (5 classes) | 23.6 | 94.5 | 97.8 | 99.9 | 66.9 |
| MariNeXt 11-band (same classes) | 21.4 | 97.5 | 98.2 | 100.0 | 63.5 |
| Random Forest (MARIDA, 5 consolidated classes) | 62.5 | 96.3 | 98.1 | 99.2 | 68.5 |

## Confusion matrix of MariNeXt (row-normalised, %, runs pooled)

| GT \ Pred | MD | Algae | Water | SLWater | NonPoll | GT pixels | Recall (%) |
|---|---|---|---|---|---|---|---|
| **MD** | **91.9** | 1.6 | 6.6 | 0.0 | 0.0 | 381 | 91.9 |
| **Algae** | 0.6 | **99.1** | 0.0 | 0.0 | 0.3 | 1,641 | 99.1 |
| **Water** | 1.4 | 0.1 | **97.9** | 0.1 | 0.4 | 65,738 | 97.9 |
| **SLWater** | 0.0 | 0.0 | 0.0 | **100.0** | 0.0 | 93,037 | 100.0 |
| **NonPoll** | 14.0 | 0.4 | 2.3 | 0.5 | **82.8** | 1,223 | 82.8 |

## Validation (best epoch, single pass, EMA)

| Run | Best epoch | Val macro F1 (%) | Val mIoU (%) | Training time (min) |
|---|---|---|---|---|
| run_1 | 62 | 88.6 | 81.8 | 329 |

Notes: metrics follow the MariNeXt conventions (metrics.py); with all classes present they equal the sklearn values of the Random Forest scripts. The Random Forest is a pixel classifier (25 features incl. GLCM textures, trained with annotation-confidence weights); its confusion matrix is read from its result folder. The 11-band MariNeXt row is read from that run's results.
