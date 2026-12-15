# MariNeXt 19ch on MARIDA, 11 classes: test results

Input: 19 features = the 11 Sentinel-2 bands + 8 spectral indices (NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI), standardised with MARIDA training-split statistics. Untouched MARIDA test split, labelled pixels only (ignored classes excluded), EMA checkpoint with the best validation macro F1, 8x test-time augmentation.

Classes: **Marine Debris** = Marine Debris; **Dense Sargassum** = Dense Sargassum; **Sparse Sargassum** = Sparse Sargassum; **Natural Organic Material** = Natural Organic Material; **Ship** = Ship; **Clouds** = Clouds; **Marine Water** = Marine Water, Waves, Cloud Shadows, Wakes, Mixed Water; **Sediment-Laden Water** = Sediment-Laden Water; **Foam** = Foam; **Turbid Water** = Turbid Water; **Shallow Water** = Shallow Water

## Table 1: MariNeXt per run

| Run | Seed | Best epoch | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Single pass F1 (%) | Last epoch F1 (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| run_1 | 0 | 63 | 75.1 | 66.3 | 93.6 | 76.2 | 78.1 | 0.907 | 74.5 | 74.9 |
| run_2 | 1 | 47 | 76.0 | 67.6 | 93.1 | 76.7 | 78.7 | 0.900 | 76.1 | 76.8 |
| run_3 | 2 | 42 | 74.2 | 65.1 | 92.5 | 74.2 | 77.1 | 0.892 | 74.5 | 75.3 |
| run_4 | 3 | 51 | 68.4 | 58.3 | 93.4 | 71.5 | 72.6 | 0.904 | 68.2 | 68.9 |
| run_5 | 4 | 80 | 74.1 | 64.4 | 93.3 | 74.2 | 77.3 | 0.903 | 73.8 | 74.1 |

## Table 2: all models on the same test pixels

| Model | Runs | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Test pixels |
|---|---|---|---|---|---|---|---|---|
| MariNeXt 19ch, 11 bands + 8 indices (11 classes) | 5 | 73.6 ± 3.0 | 64.3 ± 3.6 | 93.2 ± 0.4 | 74.6 ± 2.1 | 76.8 ± 2.4 | 0.901 | 194,863 |
| MariNeXt 11-band (same classes) | 5 | 71.6 ± 1.8 | 62.0 ± 2.2 | 92.2 ± 0.9 | 72.6 ± 1.4 | 73.6 ± 2.3 | 0.888 | 194,863 |
| Random Forest (MARIDA, 11 classes) | 1 | 79.5 | 69.6 | 94.3 | 80.9 | 79.2 | 0.917 | 194,863 |

## Table 3: class-wise F1 (%)

| Model | Marine Debris | Dense Sargassum | Sparse Sargassum | Natural Organic Material | Ship | Clouds | Marine Water | Sediment-Laden Water | Foam | Turbid Water | Shallow Water |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MariNeXt 19ch, 11 bands + 8 indices (11 classes) | 39.1 ± 4.0 | 83.5 ± 8.3 | 76.6 ± 18.5 | 0.0 ± 0.0 | 77.8 ± 2.8 | 91.4 ± 0.9 | 81.2 ± 2.0 | 100.0 ± 0.0 | 88.6 ± 4.3 | 90.5 ± 1.0 | 80.5 ± 6.4 |
| MariNeXt 11-band (same classes) | 31.2 ± 3.7 | 72.8 ± 13.2 | 75.6 ± 6.9 | 0.0 ± 0.0 | 79.0 ± 2.2 | 82.5 ± 2.6 | 81.2 ± 1.8 | 99.8 ± 0.2 | 91.1 ± 1.0 | 94.6 ± 0.9 | 80.0 ± 2.1 |
| Random Forest (MARIDA, 11 classes) | 78.9 | 93.3 | 91.8 | 37.5 | 80.7 | 91.5 | 86.0 | 99.7 | 75.2 | 94.1 | 45.5 |

## Table 4: class-wise IoU (%)

| Model | Marine Debris | Dense Sargassum | Sparse Sargassum | Natural Organic Material | Ship | Clouds | Marine Water | Sediment-Laden Water | Foam | Turbid Water | Shallow Water |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MariNeXt 19ch, 11 bands + 8 indices (11 classes) | 24.3 ± 3.2 | 72.4 ± 11.6 | 64.6 ± 21.3 | 0.0 ± 0.0 | 63.8 ± 3.7 | 84.1 ± 1.5 | 68.4 ± 2.8 | 99.9 ± 0.0 | 79.7 ± 6.8 | 82.7 ± 1.6 | 67.7 ± 9.0 |
| MariNeXt 11-band (same classes) | 18.5 ± 2.6 | 58.5 ± 15.2 | 61.1 ± 9.1 | 0.0 ± 0.0 | 65.3 ± 2.9 | 70.3 ± 3.8 | 68.4 ± 2.6 | 99.7 ± 0.5 | 83.6 ± 1.7 | 89.8 ± 1.7 | 66.7 ± 2.9 |
| Random Forest (MARIDA, 11 classes) | 65.2 | 87.5 | 84.8 | 23.1 | 67.7 | 84.3 | 75.4 | 99.5 | 60.3 | 88.9 | 29.4 |

## Confusion matrix of MariNeXt (row-normalised, %, runs pooled)

| GT \ Pred | MD | DenS | SpS | NatM | Ship | Clouds | MWater | SLWater | Foam | TWater | SWater | GT pixels | Recall (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **MD** | **82.6** | 0.0 | 0.9 | 0.2 | 0.3 | 0.0 | 15.7 | 0.0 | 0.0 | 0.3 | 0.0 | 1,905 | 82.6 |
| **DenS** | 0.7 | **90.0** | 9.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3,800 | 90.0 |
| **SpS** | 3.2 | 24.2 | **72.6** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4,405 | 72.6 |
| **NatM** | 76.3 | 0.0 | 10.6 | **0.0** | 0.0 | 0.0 | 13.1 | 0.0 | 0.0 | 0.0 | 0.0 | 245 | 0.0 |
| **Ship** | 12.6 | 0.0 | 0.0 | 0.5 | **83.4** | 0.0 | 1.5 | 0.5 | 0.0 | 1.4 | 0.0 | 5,870 | 83.4 |
| **Clouds** | 0.3 | 0.0 | 0.0 | 0.0 | 0.2 | **85.0** | 14.4 | 0.0 | 0.0 | 0.0 | 0.0 | 164,215 | 85.0 |
| **MWater** | 1.9 | 0.0 | 0.0 | 0.0 | 0.7 | 1.1 | **82.6** | 0.0 | 0.0 | 13.5 | 0.1 | 153,095 | 82.6 |
| **SLWater** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **100.0** | 0.0 | 0.0 | 0.0 | 465,185 | 100.0 |
| **Foam** | 0.6 | 0.0 | 0.0 | 0.1 | 11.9 | 4.8 | 0.1 | 0.9 | **81.6** | 0.2 | 0.0 | 1,935 | 81.6 |
| **TWater** | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 | 4.5 | 0.2 | 0.0 | **94.9** | 0.4 | 161,130 | 94.9 |
| **SWater** | 0.2 | 0.0 | 0.1 | 0.0 | 0.1 | 0.2 | 4.5 | 0.0 | 0.3 | 23.0 | **71.7** | 12,530 | 71.7 |

## Validation (best epoch, single pass, EMA)

| Run | Best epoch | Val macro F1 (%) | Val mIoU (%) | Training time (min) |
|---|---|---|---|---|
| run_1 | 63 | 73.5 | 63.5 | 155 |
| run_2 | 47 | 75.4 | 64.8 | 184 |
| run_3 | 42 | 77.0 | 68.6 | 190 |
| run_4 | 51 | 75.2 | 66.0 | 204 |
| run_5 | 80 | 77.2 | 68.7 | 215 |

Notes: metrics follow the MariNeXt conventions (metrics.py); with all classes present they equal the sklearn values of the Random Forest scripts. The Random Forest is a pixel classifier (25 features incl. GLCM textures, trained with annotation-confidence weights); its confusion matrix is read from its result folder. The 11-band MariNeXt row is read from that run's results.
