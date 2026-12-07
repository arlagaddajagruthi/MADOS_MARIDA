# MariNeXt – Test-set results (MADOS test split)

**Model:** MariNeXt run 1 (`marinext_1.pth`) · **Data:** MADOS test split only (728 patches, 240 × 240 px) ·
**Protocol:** `evaluation.py` defaults (8× test-time augmentation, majority vote)

## Table 1. Overall performance

| F1-score (Macro, %) | mIoU (%) | Overall Accuracy (OA, %) |
|---|---|---|
| 76.4 | 64.5 | 89.1 |

## Table 2. Confusion matrix and class-wise metrics

Rows are ground-truth classes and columns are predicted classes. Each cell is the percentage of that row's
ground-truth pixels assigned to the column class, so every row sums to 100%. The diagonal is in bold.

| GT \ Pred | MD | DenS | SpFA | NatM | Ship | Oil | MWater | SLWater | Foam | TWater | SWater | Waves | OilPlat | Jellyfish | Sea snot | Total pixels | Recall (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **MD** | **67.1** | 0.0 | 0.6 | 0.0 | 12.7 | 0.2 | 14.8 | 0.0 | 0.0 | 0.0 | 0.0 | 4.3 | 0.2 | 0.0 | 0.0 | 973 | 67.1 |
| **DenS** | 0.2 | **56.9** | 41.3 | 1.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1,303 | 56.9 |
| **SpFA** | 0.5 | 0.2 | **91.8** | 0.5 | 0.0 | 0.0 | 7.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1,786 | 91.8 |
| **NatM** | 21.2 | 0.0 | 2.9 | **64.0** | 6.1 | 0.0 | 4.3 | 0.0 | 0.0 | 0.0 | 0.0 | 1.4 | 0.0 | 0.0 | 0.0 | 278 | 64.0 |
| **Ship** | 2.8 | 0.0 | 0.0 | 0.0 | **54.9** | 2.2 | 0.3 | 0.2 | 0.0 | 0.3 | 0.0 | 1.7 | 37.7 | 0.0 | 0.0 | 3,574 | 54.9 |
| **Oil** | 0.1 | 0.0 | 0.0 | 0.0 | 0.1 | **74.2** | 24.4 | 0.0 | 0.0 | 0.1 | 0.2 | 0.8 | 0.0 | 0.0 | 0.0 | 51,528 | 74.2 |
| **MWater** | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 1.8 | **95.3** | 0.0 | 0.0 | 2.3 | 0.2 | 0.3 | 0.0 | 0.0 | 0.0 | 139,465 | 95.3 |
| **SLWater** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **95.7** | 0.0 | 4.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 93,254 | 95.7 |
| **Foam** | 1.0 | 0.0 | 0.0 | 0.0 | 6.7 | 0.0 | 0.3 | 0.0 | **84.0** | 0.8 | 0.0 | 7.2 | 0.0 | 0.0 | 0.0 | 387 | 84.0 |
| **TWater** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.5 | 0.0 | 0.0 | **96.1** | 2.2 | 0.2 | 0.0 | 0.0 | 0.0 | 42,168 | 96.1 |
| **SWater** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 39.5 | 0.0 | 0.0 | 1.5 | **58.6** | 0.4 | 0.0 | 0.0 | 0.0 | 12,732 | 58.6 |
| **Waves** | 2.5 | 0.0 | 0.0 | 0.0 | 2.7 | 18.1 | 41.2 | 0.0 | 0.0 | 0.3 | 6.2 | **28.8** | 0.0 | 0.0 | 0.0 | 6,401 | 28.8 |
| **OilPlat** | 0.2 | 0.0 | 0.0 | 0.0 | 2.4 | 1.8 | 0.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | **94.9** | 0.0 | 0.0 | 4,790 | 94.9 |
| **Jellyfish** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 7.3 | 0.0 | **91.2** | 0.0 | 274 | 91.2 |
| **Sea snot** | 33.2 | 0.0 | 0.0 | 0.0 | 0.0 | 9.6 | 0.0 | 3.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **53.6** | 2,234 | 53.6 |
| **IoU (%)** | 29.6 | 56.7 | 69.5 | 57.6 | 47.9 | 68.7 | 82.7 | 95.6 | 82.9 | 81.6 | 51.8 | 24.3 | 73.8 | 91.2 | 53.6 | | **mIoU: 64.5** |
| **Precision (%)** | 34.6 | 99.6 | 74.2 | 85.2 | 79.1 | 90.3 | 86.2 | 99.9 | 98.5 | 84.4 | 81.6 | 61.0 | 76.9 | 100.0 | 100.0 | | **OA: 89.1** |
| **F1-score (%)** | 45.7 | 72.4 | 82.0 | 73.1 | 64.8 | 81.4 | 90.6 | 97.7 | 90.7 | 89.9 | 68.2 | 39.1 | 84.9 | 95.4 | 69.8 | | **Macro F1: 76.4** |

Abbreviations: MD = Marine Debris; DenS = Dense Sargassum; SpFA = Sparse Floating Algae; NatM = Natural Organic
Material; Oil = Oil Spill; MWater = Marine Water; SLWater = Sediment-Laden Water; TWater = Turbid Water;
SWater = Shallow Water; Waves = Waves & Wakes; OilPlat = Oil Platform.

## Notes

- **Pixels evaluated:** MADOS labels are sparse. The 728 test patches contain 41,932,800 pixels, of which
  **361,147 are annotated**. As in the original `evaluation.py`, only annotated pixels have ground truth, so
  "total test pixels" in OA and every other metric means these 361,147 annotated pixels.
- **Classes:** all 15 classes have ground-truth pixels in the test split, so every class has defined precision,
  recall, F1 and IoU. Macro F1 and mIoU are unweighted means over all 15 classes. Had a class been absent, its
  undefined metrics would have been excluded from the means; the zero-denominator handling is in `code/test_metrics.py`.
- **Formulas:** Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2PR/(P+R), IoU = TP/(TP+FP+FN),
  OA = ΣTP / annotated pixels. All values are computed from one confusion matrix built from the same predictions.
- **Checks:** rows sum to 100% (max deviation < 1e-13); confusion-matrix total = 361,147 annotated pixels;
  TP + FN equals the ground-truth pixel count for every class.
- **Without test-time augmentation** (single forward pass), the same model gives Macro F1 74.6%, mIoU 61.7%
  and OA 86.0% (`table2_single_pass.md`).
- **Implementation:** inference used the NumPy re-implementation of MariNeXt with the original trained weights,
  because PyTorch was not available.
