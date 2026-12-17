# SegFormer-B0 on MARIDA, 11 classes: test results

Model: SegFormer-B0 (HuggingFace transformers SegformerForSemanticSegmentation, 3.7M parameters, trained from scratch). Input: 11 Sentinel-2 bands (11 channels; MARIDA GeoTIFFs: NaN -> band mean; (x - mean) / std with MARIDA training-split statistics). Untouched MARIDA test split, labelled pixels only (ignored classes excluded), EMA checkpoint with the best validation macro F1, 8x test-time augmentation. Training recipe identical to MariNeXt.

Classes: **Marine Debris** = Marine Debris; **Dense Sargassum** = Dense Sargassum; **Sparse Sargassum** = Sparse Sargassum; **Natural Organic Material** = Natural Organic Material; **Ship** = Ship; **Clouds** = Clouds; **Marine Water** = Marine Water, Waves, Cloud Shadows, Wakes, Mixed Water; **Sediment-Laden Water** = Sediment-Laden Water; **Foam** = Foam; **Turbid Water** = Turbid Water; **Shallow Water** = Shallow Water

## Table 1: SegFormer per run

| Run | Seed | Best epoch | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Single pass F1 (%) | Last epoch F1 (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| run_1 | 0 | 75 | 77.4 | 67.9 | 96.4 | 80.1 | 80.6 | 0.948 | 77.6 | 77.5 |

## Table 2: all models on the same test pixels

Models trained on more classes are scored after merging their predictions and labels into these classes (sum of the confusion-matrix blocks). mean ± std over runs where there are several.

| Model | Runs | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Test pixels |
|---|---|---|---|---|---|---|---|---|
| SegFormer-B0, 11 Sentinel-2 bands (11 classes) | 1 | 77.4 | 67.9 | 96.4 | 80.1 | 80.6 | 0.948 | 194,863 |
| SegFormer-B0, 11 Sentinel-2 bands + 8 spectral indices (11 classes) | 1 | 75.5 | 66.2 | 94.8 | 73.9 | 78.9 | 0.925 | 194,863 |
| MariNeXt 19ch, 11 classes | 5 | 73.6 ± 3.0 | 64.3 ± 3.6 | 93.2 ± 0.4 | 74.6 ± 2.1 | 76.8 ± 2.4 | 0.901 | 194,863 |
| MariNeXt 11-band, 11 classes | 5 | 71.6 ± 1.8 | 62.0 ± 2.2 | 92.2 ± 0.9 | 72.6 ± 1.4 | 73.6 ± 2.3 | 0.888 | 194,863 |
| Random Forest 25 features, 11 classes | 1 | 79.5 | 69.6 | 94.3 | 80.9 | 79.2 | 0.917 | 194,863 |

## Table 3: class-wise F1 (%)

| Model | Marine Debris | Dense Sargassum | Sparse Sargassum | Natural Organic Material | Ship | Clouds | Marine Water | Sediment-Laden Water | Foam | Turbid Water | Shallow Water |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SegFormer-B0, 11 Sentinel-2 bands (11 classes) | 52.5 | 74.9 | 75.4 | 17.9 | 81.6 | 97.2 | 91.7 | 99.9 | 91.4 | 94.3 | 75.0 |
| SegFormer-B0, 11 Sentinel-2 bands + 8 spectral indices (11 classes) | 52.1 | 83.0 | 78.6 | 0.0 | 81.2 | 96.6 | 85.4 | 100.0 | 86.7 | 90.3 | 77.1 |
| MariNeXt 19ch, 11 classes | 39.1 ± 4.0 | 83.5 ± 8.3 | 76.6 ± 18.5 | 0.0 ± 0.0 | 77.8 ± 2.8 | 91.4 ± 0.9 | 81.2 ± 2.0 | 100.0 ± 0.0 | 88.6 ± 4.3 | 90.5 ± 1.0 | 80.5 ± 6.4 |
| MariNeXt 11-band, 11 classes | 31.2 ± 3.7 | 72.8 ± 13.2 | 75.6 ± 6.9 | 0.0 ± 0.0 | 79.0 ± 2.2 | 82.5 ± 2.6 | 81.2 ± 1.8 | 99.8 ± 0.2 | 91.1 ± 1.0 | 94.6 ± 0.9 | 80.0 ± 2.1 |
| Random Forest 25 features, 11 classes | 78.9 | 93.3 | 91.8 | 37.5 | 80.7 | 91.5 | 86.0 | 99.7 | 75.2 | 94.1 | 45.5 |

## Table 4: class-wise IoU (%)

| Model | Marine Debris | Dense Sargassum | Sparse Sargassum | Natural Organic Material | Ship | Clouds | Marine Water | Sediment-Laden Water | Foam | Turbid Water | Shallow Water |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SegFormer-B0, 11 Sentinel-2 bands (11 classes) | 35.6 | 59.9 | 60.5 | 9.8 | 68.9 | 94.6 | 84.7 | 99.9 | 84.1 | 89.2 | 60.0 |
| SegFormer-B0, 11 Sentinel-2 bands + 8 spectral indices (11 classes) | 35.3 | 70.9 | 64.7 | 0.0 | 68.3 | 93.4 | 74.6 | 99.9 | 76.6 | 82.4 | 62.7 |
| MariNeXt 19ch, 11 classes | 24.3 ± 3.2 | 72.4 ± 11.6 | 64.6 ± 21.3 | 0.0 ± 0.0 | 63.8 ± 3.7 | 84.1 ± 1.5 | 68.4 ± 2.8 | 99.9 ± 0.0 | 79.7 ± 6.8 | 82.7 ± 1.6 | 67.7 ± 9.0 |
| MariNeXt 11-band, 11 classes | 18.5 ± 2.6 | 58.5 ± 15.2 | 61.1 ± 9.1 | 0.0 ± 0.0 | 65.3 ± 2.9 | 70.3 ± 3.8 | 68.4 ± 2.6 | 99.7 ± 0.5 | 83.6 ± 1.7 | 89.8 ± 1.7 | 66.7 ± 2.9 |
| Random Forest 25 features, 11 classes | 65.2 | 87.5 | 84.8 | 23.1 | 67.7 | 84.3 | 75.4 | 99.5 | 60.3 | 88.9 | 29.4 |

## Table 5: class-wise precision (%)

| Model | Marine Debris | Dense Sargassum | Sparse Sargassum | Natural Organic Material | Ship | Clouds | Marine Water | Sediment-Laden Water | Foam | Turbid Water | Shallow Water |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SegFormer-B0, 11 Sentinel-2 bands (11 classes) | 38.5 | 71.4 | 77.4 | 71.4 | 75.9 | 98.8 | 93.4 | 99.9 | 91.0 | 92.8 | 70.6 |
| SegFormer-B0, 11 Sentinel-2 bands + 8 spectral indices (11 classes) | 39.9 | 72.8 | 90.3 | 0.0 | 76.5 | 98.7 | 90.2 | 99.9 | 85.6 | 85.9 | 72.9 |
| MariNeXt 19ch, 11 classes | 25.7 ± 3.4 | 80.2 ± 16.6 | 85.3 ± 6.1 | 0.0 ± 0.0 | 73.0 ± 3.3 | 98.8 ± 0.7 | 80.0 ± 1.3 | 99.9 ± 0.0 | 97.3 ± 1.7 | 86.6 ± 2.4 | 93.5 ± 7.6 |
| MariNeXt 11-band, 11 classes | 21.0 ± 2.8 | 77.2 ± 9.8 | 75.6 ± 9.8 | 0.0 ± 0.0 | 77.4 ± 6.4 | 98.2 ± 0.4 | 72.1 ± 2.9 | 100.0 ± 0.0 | 98.8 ± 1.2 | 94.9 ± 1.7 | 83.0 ± 5.2 |
| Random Forest 25 features, 11 classes | 70.9 | 93.6 | 91.3 | 48.4 | 79.8 | 98.0 | 79.2 | 99.5 | 75.5 | 96.0 | 57.4 |

## Table 6: class-wise recall (%)

| Model | Marine Debris | Dense Sargassum | Sparse Sargassum | Natural Organic Material | Ship | Clouds | Marine Water | Sediment-Laden Water | Foam | Turbid Water | Shallow Water |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SegFormer-B0, 11 Sentinel-2 bands (11 classes) | 82.4 | 78.8 | 73.4 | 10.2 | 88.2 | 95.7 | 90.1 | 100.0 | 91.7 | 95.8 | 80.0 |
| SegFormer-B0, 11 Sentinel-2 bands + 8 spectral indices (11 classes) | 75.1 | 96.4 | 69.6 | 0.0 | 86.5 | 94.6 | 81.2 | 100.0 | 87.9 | 95.3 | 81.7 |
| MariNeXt 19ch, 11 classes | 82.6 ± 4.8 | 90.0 ± 6.6 | 72.6 ± 25.2 | 0.0 ± 0.0 | 83.4 ± 2.9 | 85.0 ± 1.5 | 82.6 ± 4.2 | 100.0 ± 0.0 | 81.6 ± 7.3 | 94.9 ± 1.0 | 71.7 ± 10.5 |
| MariNeXt 11-band, 11 classes | 61.1 ± 5.0 | 70.5 ± 18.3 | 76.6 ± 9.2 | 0.0 ± 0.0 | 81.1 ± 2.9 | 71.3 ± 4.0 | 93.0 ± 1.7 | 99.7 ± 0.5 | 84.5 ± 1.8 | 94.3 ± 0.6 | 77.5 ± 5.3 |
| Random Forest 25 features, 11 classes | 89.0 | 93.0 | 92.2 | 30.6 | 81.7 | 85.7 | 94.0 | 100.0 | 74.9 | 92.3 | 37.7 |

## Confusion matrix of SegFormer (row-normalised, %, runs pooled)

| GT \ Pred | MD | DenS | SpS | NatM | Ship | Clouds | MWater | SLWater | Foam | TWater | SWater | GT pixels | Recall (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **MD** | **82.4** | 0.0 | 1.0 | 0.3 | 0.3 | 0.0 | 15.7 | 0.0 | 0.3 | 0.0 | 0.0 | 381 | 82.4 |
| **DenS** | 0.0 | **78.8** | 21.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 760 | 78.8 |
| **SpS** | 0.5 | 25.1 | **73.4** | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 881 | 73.4 |
| **NatM** | 40.8 | 38.8 | 2.0 | **10.2** | 0.0 | 0.0 | 8.2 | 0.0 | 0.0 | 0.0 | 0.0 | 49 | 10.2 |
| **Ship** | 7.2 | 0.0 | 0.0 | 0.0 | **88.2** | 0.5 | 1.5 | 0.5 | 0.7 | 1.2 | 0.2 | 1,174 | 88.2 |
| **Clouds** | 0.3 | 0.0 | 0.0 | 0.0 | 0.1 | **95.7** | 3.9 | 0.0 | 0.0 | 0.0 | 0.0 | 32,843 | 95.7 |
| **MWater** | 0.9 | 0.0 | 0.0 | 0.0 | 0.8 | 1.2 | **90.1** | 0.0 | 0.0 | 6.4 | 0.5 | 30,619 | 90.1 |
| **SLWater** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **100.0** | 0.0 | 0.0 | 0.0 | 93,037 | 100.0 |
| **Foam** | 0.0 | 0.0 | 0.0 | 0.0 | 5.4 | 0.0 | 0.3 | 2.6 | **91.7** | 0.0 | 0.0 | 387 | 91.7 |
| **TWater** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.7 | 0.3 | 0.0 | **95.8** | 2.1 | 32,226 | 95.8 |
| **SWater** | 0.8 | 0.0 | 0.2 | 0.0 | 0.9 | 0.0 | 0.9 | 0.0 | 0.8 | 16.3 | **80.0** | 2,506 | 80.0 |

## Validation (best epoch, single pass, EMA)

| Run | Best epoch | Val macro F1 (%) | Val mIoU (%) | Training time (min) |
|---|---|---|---|---|
| run_1 | 75 | 83.3 | 74.2 | 239 |

Notes: metrics follow the MariNeXt conventions (metrics.py); with all classes present they equal the sklearn values of the Random Forest scripts. Reference rows are read from their own result folders and never changed. MariNeXt (SegNeXt: convolutional attention) is trained with the same recipe and inputs; the Random Forest, LightGBM and SVM are pixel classifiers on 25 features (11 bands, 8 indices, 6 GLCM textures).
