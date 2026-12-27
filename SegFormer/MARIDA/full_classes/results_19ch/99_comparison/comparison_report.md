# SegFormer-B0 on MARIDA, 11 classes: test results

Model: SegFormer-B0 (HuggingFace transformers SegformerForSemanticSegmentation, 3.7M parameters, trained from scratch). Input: 11 Sentinel-2 bands + 8 spectral indices (19 channels; MARIDA GeoTIFFs: NaN -> band mean; 8 indices from the imputed reflectance; (x - mean) / std with MARIDA training-split statistics, indices clipped to +-10). Untouched MARIDA test split, labelled pixels only (ignored classes excluded), EMA checkpoint with the best validation macro F1, 8x test-time augmentation. Training recipe identical to MariNeXt.

Classes: **Marine Debris** = Marine Debris; **Dense Sargassum** = Dense Sargassum; **Sparse Sargassum** = Sparse Sargassum; **Natural Organic Material** = Natural Organic Material; **Ship** = Ship; **Clouds** = Clouds; **Marine Water** = Marine Water, Waves, Cloud Shadows, Wakes, Mixed Water; **Sediment-Laden Water** = Sediment-Laden Water; **Foam** = Foam; **Turbid Water** = Turbid Water; **Shallow Water** = Shallow Water

## Table 1: SegFormer per run

| Run | Seed | Best epoch | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Single pass F1 (%) | Last epoch F1 (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| run_1 | 0 | 76 | 75.5 | 66.2 | 94.8 | 73.9 | 78.9 | 0.925 | 75.5 | 75.5 |

## Table 2: all models on the same test pixels

Models trained on more classes are scored after merging their predictions and labels into these classes (sum of the confusion-matrix blocks). mean ± std over runs where there are several.

| Model | Runs | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Test pixels |
|---|---|---|---|---|---|---|---|---|
| SegFormer-B0, 11 Sentinel-2 bands + 8 spectral indices (11 classes) | 1 | 75.5 | 66.2 | 94.8 | 73.9 | 78.9 | 0.925 | 194,863 |
| MariNeXt 19ch, 11 classes | 5 | 73.6 ± 3.0 | 64.3 ± 3.6 | 93.2 ± 0.4 | 74.6 ± 2.1 | 76.8 ± 2.4 | 0.901 | 194,863 |
| MariNeXt 11-band, 11 classes | 5 | 71.6 ± 1.8 | 62.0 ± 2.2 | 92.2 ± 0.9 | 72.6 ± 1.4 | 73.6 ± 2.3 | 0.888 | 194,863 |
| Random Forest 25 features, 11 classes | 1 | 79.5 | 69.6 | 94.3 | 80.9 | 79.2 | 0.917 | 194,863 |

## Table 3: class-wise F1 (%)

| Model | Marine Debris | Dense Sargassum | Sparse Sargassum | Natural Organic Material | Ship | Clouds | Marine Water | Sediment-Laden Water | Foam | Turbid Water | Shallow Water |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SegFormer-B0, 11 Sentinel-2 bands + 8 spectral indices (11 classes) | 52.1 | 83.0 | 78.6 | 0.0 | 81.2 | 96.6 | 85.4 | 100.0 | 86.7 | 90.3 | 77.1 |
| MariNeXt 19ch, 11 classes | 39.1 ± 4.0 | 83.5 ± 8.3 | 76.6 ± 18.5 | 0.0 ± 0.0 | 77.8 ± 2.8 | 91.4 ± 0.9 | 81.2 ± 2.0 | 100.0 ± 0.0 | 88.6 ± 4.3 | 90.5 ± 1.0 | 80.5 ± 6.4 |
| MariNeXt 11-band, 11 classes | 31.2 ± 3.7 | 72.8 ± 13.2 | 75.6 ± 6.9 | 0.0 ± 0.0 | 79.0 ± 2.2 | 82.5 ± 2.6 | 81.2 ± 1.8 | 99.8 ± 0.2 | 91.1 ± 1.0 | 94.6 ± 0.9 | 80.0 ± 2.1 |
| Random Forest 25 features, 11 classes | 78.9 | 93.3 | 91.8 | 37.5 | 80.7 | 91.5 | 86.0 | 99.7 | 75.2 | 94.1 | 45.5 |

## Table 4: class-wise IoU (%)

| Model | Marine Debris | Dense Sargassum | Sparse Sargassum | Natural Organic Material | Ship | Clouds | Marine Water | Sediment-Laden Water | Foam | Turbid Water | Shallow Water |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SegFormer-B0, 11 Sentinel-2 bands + 8 spectral indices (11 classes) | 35.3 | 70.9 | 64.7 | 0.0 | 68.3 | 93.4 | 74.6 | 99.9 | 76.6 | 82.4 | 62.7 |
| MariNeXt 19ch, 11 classes | 24.3 ± 3.2 | 72.4 ± 11.6 | 64.6 ± 21.3 | 0.0 ± 0.0 | 63.8 ± 3.7 | 84.1 ± 1.5 | 68.4 ± 2.8 | 99.9 ± 0.0 | 79.7 ± 6.8 | 82.7 ± 1.6 | 67.7 ± 9.0 |
| MariNeXt 11-band, 11 classes | 18.5 ± 2.6 | 58.5 ± 15.2 | 61.1 ± 9.1 | 0.0 ± 0.0 | 65.3 ± 2.9 | 70.3 ± 3.8 | 68.4 ± 2.6 | 99.7 ± 0.5 | 83.6 ± 1.7 | 89.8 ± 1.7 | 66.7 ± 2.9 |
| Random Forest 25 features, 11 classes | 65.2 | 87.5 | 84.8 | 23.1 | 67.7 | 84.3 | 75.4 | 99.5 | 60.3 | 88.9 | 29.4 |

## Table 5: class-wise precision (%)

| Model | Marine Debris | Dense Sargassum | Sparse Sargassum | Natural Organic Material | Ship | Clouds | Marine Water | Sediment-Laden Water | Foam | Turbid Water | Shallow Water |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SegFormer-B0, 11 Sentinel-2 bands + 8 spectral indices (11 classes) | 39.9 | 72.8 | 90.3 | 0.0 | 76.5 | 98.7 | 90.2 | 99.9 | 85.6 | 85.9 | 72.9 |
| MariNeXt 19ch, 11 classes | 25.7 ± 3.4 | 80.2 ± 16.6 | 85.3 ± 6.1 | 0.0 ± 0.0 | 73.0 ± 3.3 | 98.8 ± 0.7 | 80.0 ± 1.3 | 99.9 ± 0.0 | 97.3 ± 1.7 | 86.6 ± 2.4 | 93.5 ± 7.6 |
| MariNeXt 11-band, 11 classes | 21.0 ± 2.8 | 77.2 ± 9.8 | 75.6 ± 9.8 | 0.0 ± 0.0 | 77.4 ± 6.4 | 98.2 ± 0.4 | 72.1 ± 2.9 | 100.0 ± 0.0 | 98.8 ± 1.2 | 94.9 ± 1.7 | 83.0 ± 5.2 |
| Random Forest 25 features, 11 classes | 70.9 | 93.6 | 91.3 | 48.4 | 79.8 | 98.0 | 79.2 | 99.5 | 75.5 | 96.0 | 57.4 |

## Table 6: class-wise recall (%)

| Model | Marine Debris | Dense Sargassum | Sparse Sargassum | Natural Organic Material | Ship | Clouds | Marine Water | Sediment-Laden Water | Foam | Turbid Water | Shallow Water |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SegFormer-B0, 11 Sentinel-2 bands + 8 spectral indices (11 classes) | 75.1 | 96.4 | 69.6 | 0.0 | 86.5 | 94.6 | 81.2 | 100.0 | 87.9 | 95.3 | 81.7 |
| MariNeXt 19ch, 11 classes | 82.6 ± 4.8 | 90.0 ± 6.6 | 72.6 ± 25.2 | 0.0 ± 0.0 | 83.4 ± 2.9 | 85.0 ± 1.5 | 82.6 ± 4.2 | 100.0 ± 0.0 | 81.6 ± 7.3 | 94.9 ± 1.0 | 71.7 ± 10.5 |
| MariNeXt 11-band, 11 classes | 61.1 ± 5.0 | 70.5 ± 18.3 | 76.6 ± 9.2 | 0.0 ± 0.0 | 81.1 ± 2.9 | 71.3 ± 4.0 | 93.0 ± 1.7 | 99.7 ± 0.5 | 84.5 ± 1.8 | 94.3 ± 0.6 | 77.5 ± 5.3 |
| Random Forest 25 features, 11 classes | 89.0 | 93.0 | 92.2 | 30.6 | 81.7 | 85.7 | 94.0 | 100.0 | 74.9 | 92.3 | 37.7 |

## Confusion matrix of SegFormer (row-normalised, %, runs pooled)

| GT \ Pred | MD | DenS | SpS | NatM | Ship | Clouds | MWater | SLWater | Foam | TWater | SWater | GT pixels | Recall (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **MD** | **75.1** | 0.0 | 0.0 | 0.3 | 0.0 | 0.0 | 24.1 | 0.0 | 0.3 | 0.3 | 0.0 | 381 | 75.1 |
| **DenS** | 0.0 | **96.4** | 2.9 | 0.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 760 | 96.4 |
| **SpS** | 1.0 | 28.8 | **69.6** | 0.0 | 0.0 | 0.0 | 0.6 | 0.0 | 0.0 | 0.0 | 0.0 | 881 | 69.6 |
| **NatM** | 44.9 | 40.8 | 2.0 | **0.0** | 0.0 | 0.0 | 12.2 | 0.0 | 0.0 | 0.0 | 0.0 | 49 | 0.0 |
| **Ship** | 5.1 | 0.0 | 0.0 | 0.0 | **86.5** | 0.3 | 4.3 | 0.5 | 1.4 | 1.3 | 0.7 | 1,174 | 86.5 |
| **Clouds** | 0.3 | 0.0 | 0.1 | 0.0 | 0.1 | **94.6** | 4.9 | 0.0 | 0.0 | 0.0 | 0.0 | 32,843 | 94.6 |
| **MWater** | 0.7 | 0.0 | 0.0 | 0.0 | 0.8 | 1.3 | **81.2** | 0.0 | 0.1 | 15.3 | 0.6 | 30,619 | 81.2 |
| **SLWater** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **100.0** | 0.0 | 0.0 | 0.0 | 93,037 | 100.0 |
| **Foam** | 0.3 | 0.0 | 0.0 | 0.0 | 10.3 | 0.3 | 0.0 | 1.3 | **87.9** | 0.0 | 0.0 | 387 | 87.9 |
| **TWater** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.7 | 0.2 | 0.0 | **95.3** | 1.7 | 32,226 | 95.3 |
| **SWater** | 0.0 | 0.0 | 0.4 | 0.0 | 0.0 | 0.0 | 3.2 | 0.0 | 0.9 | 13.8 | **81.7** | 2,506 | 81.7 |

## Validation (best epoch, single pass, EMA)

| Run | Best epoch | Val macro F1 (%) | Val mIoU (%) | Training time (min) |
|---|---|---|---|---|
| run_1 | 76 | 84.5 | 75.6 | 127 |

Notes: metrics follow the MariNeXt conventions (metrics.py); with all classes present they equal the sklearn values of the Random Forest scripts. Reference rows are read from their own result folders and never changed. MariNeXt (SegNeXt: convolutional attention) is trained with the same recipe and inputs; the Random Forest, LightGBM and SVM are pixel classifiers on 25 features (11 bands, 8 indices, 6 GLCM textures).
