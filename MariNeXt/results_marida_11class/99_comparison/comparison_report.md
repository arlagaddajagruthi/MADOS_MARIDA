# MariNeXt on MARIDA, 11 classes: test results

Input: the 11 Sentinel-2 bands (MARIDA training-split normalisation). Untouched MARIDA test split, labelled pixels only (ignored classes excluded), EMA checkpoint with the best validation macro F1, 8x test-time augmentation.

Classes: **Marine Debris** = Marine Debris; **Dense Sargassum** = Dense Sargassum; **Sparse Sargassum** = Sparse Sargassum; **Natural Organic Material** = Natural Organic Material; **Ship** = Ship; **Clouds** = Clouds; **Marine Water** = Marine Water, Waves, Cloud Shadows, Wakes, Mixed Water; **Sediment-Laden Water** = Sediment-Laden Water; **Foam** = Foam; **Turbid Water** = Turbid Water; **Shallow Water** = Shallow Water

## Table 1: MariNeXt per run

| Run | Seed | Best epoch | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Single pass F1 (%) | Last epoch F1 (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| run_1 | 0 | 53 | 70.8 | 61.0 | 91.7 | 71.6 | 73.0 | 0.880 | 70.6 | 69.1 |
| run_2 | 1 | 80 | 68.9 | 58.6 | 91.5 | 71.1 | 70.3 | 0.878 | 69.3 | 68.9 |
| run_3 | 2 | 51 | 72.1 | 62.6 | 93.3 | 72.7 | 74.1 | 0.903 | 71.6 | 72.3 |
| run_4 | 3 | 63 | 73.4 | 64.0 | 93.1 | 72.6 | 76.6 | 0.900 | 72.1 | 73.0 |
| run_5 | 4 | 70 | 72.9 | 63.8 | 91.6 | 74.8 | 74.0 | 0.879 | 72.8 | 72.7 |

## Table 2: MariNeXt vs Random Forest, same test pixels

| Model | Runs | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Test pixels |
|---|---|---|---|---|---|---|---|---|
| MariNeXt 11-band (11 classes) | 5 | 71.6 ± 1.8 | 62.0 ± 2.2 | 92.2 ± 0.9 | 72.6 ± 1.4 | 73.6 ± 2.3 | 0.888 | 194,863 |
| Random Forest (MARIDA, 11 classes) | 1 | 79.5 | 69.6 | 94.3 | 80.9 | 79.2 | 0.917 | 194,863 |

## Table 3: class-wise F1 (%)

| Model | Marine Debris | Dense Sargassum | Sparse Sargassum | Natural Organic Material | Ship | Clouds | Marine Water | Sediment-Laden Water | Foam | Turbid Water | Shallow Water |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MariNeXt 11-band (11 classes) | 31.2 ± 3.7 | 72.8 ± 13.2 | 75.6 ± 6.9 | 0.0 ± 0.0 | 79.0 ± 2.2 | 82.5 ± 2.6 | 81.2 ± 1.8 | 99.8 ± 0.2 | 91.1 ± 1.0 | 94.6 ± 0.9 | 80.0 ± 2.1 |
| Random Forest (MARIDA, 11 classes) | 78.9 | 93.3 | 91.8 | 37.5 | 80.7 | 91.5 | 86.0 | 99.7 | 75.2 | 94.1 | 45.5 |

## Table 4: class-wise IoU (%)

| Model | Marine Debris | Dense Sargassum | Sparse Sargassum | Natural Organic Material | Ship | Clouds | Marine Water | Sediment-Laden Water | Foam | Turbid Water | Shallow Water |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MariNeXt 11-band (11 classes) | 18.5 ± 2.6 | 58.5 ± 15.2 | 61.1 ± 9.1 | 0.0 ± 0.0 | 65.3 ± 2.9 | 70.3 ± 3.8 | 68.4 ± 2.6 | 99.7 ± 0.5 | 83.6 ± 1.7 | 89.8 ± 1.7 | 66.7 ± 2.9 |
| Random Forest (MARIDA, 11 classes) | 65.2 | 87.5 | 84.8 | 23.1 | 67.7 | 84.3 | 75.4 | 99.5 | 60.3 | 88.9 | 29.4 |

## Confusion matrix of MariNeXt (row-normalised, %, runs pooled)

| GT \ Pred | MD | DenS | SpS | NatM | Ship | Clouds | MWater | SLWater | Foam | TWater | SWater | GT pixels | Recall (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **MD** | **61.1** | 0.0 | 0.9 | 0.0 | 0.0 | 0.0 | 37.7 | 0.0 | 0.0 | 0.3 | 0.0 | 1,905 | 61.1 |
| **DenS** | 1.6 | **70.5** | 27.7 | 0.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3,800 | 70.5 |
| **SpS** | 3.9 | 18.0 | **76.6** | 0.3 | 0.0 | 0.0 | 1.2 | 0.0 | 0.0 | 0.0 | 0.0 | 4,405 | 76.6 |
| **NatM** | 74.3 | 1.6 | 2.0 | **0.0** | 0.0 | 0.0 | 20.8 | 0.0 | 0.0 | 1.2 | 0.0 | 245 | 0.0 |
| **Ship** | 13.1 | 0.0 | 0.0 | 0.0 | **81.1** | 0.1 | 3.7 | 0.4 | 0.0 | 1.5 | 0.2 | 5,870 | 81.1 |
| **Clouds** | 0.1 | 0.0 | 0.0 | 0.0 | 0.1 | **71.3** | 28.4 | 0.0 | 0.0 | 0.0 | 0.1 | 164,215 | 71.3 |
| **MWater** | 1.9 | 0.0 | 0.1 | 0.0 | 0.7 | 1.3 | **93.0** | 0.0 | 0.0 | 3.1 | 0.0 | 153,095 | 93.0 |
| **SLWater** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **99.7** | 0.0 | 0.3 | 0.0 | 465,185 | 99.7 |
| **Foam** | 2.3 | 0.0 | 0.0 | 0.1 | 10.4 | 1.3 | 0.6 | 0.8 | **84.5** | 0.1 | 0.0 | 1,935 | 84.5 |
| **TWater** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4.3 | 0.1 | 0.0 | **94.3** | 1.2 | 161,130 | 94.3 |
| **SWater** | 0.1 | 0.0 | 0.0 | 0.0 | 0.3 | 0.7 | 4.9 | 0.0 | 0.1 | 16.4 | **77.5** | 12,530 | 77.5 |

## Validation (best epoch, single pass, EMA)

| Run | Best epoch | Val macro F1 (%) | Val mIoU (%) | Training time (min) |
|---|---|---|---|---|
| run_1 | 53 | 74.2 | 64.9 | 170 |
| run_2 | 80 | 63.6 | 55.8 | 181 |
| run_3 | 51 | 74.3 | 64.1 | 189 |
| run_4 | 63 | 75.6 | 65.4 | 201 |
| run_5 | 70 | 69.2 | 59.2 | 207 |

Notes: metrics follow the MariNeXt conventions (metrics.py); with all classes present they equal the sklearn values of the Random Forest scripts. The Random Forest is a pixel classifier (25 features incl. GLCM textures, trained with annotation-confidence weights); its confusion matrix is read from its result folder.
