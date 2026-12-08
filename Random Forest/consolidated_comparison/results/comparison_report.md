# Consolidated-class Random Forest: MARIDA vs MADOS

Both models use the existing 25-feature RF pipeline (11 Sentinel-2 bands, 8 spectral indices, 6 GLCM textures; StandardScaler + RF, 125 trees, depth 20, balanced_subsample, confidence weights). Each dataset keeps its own class mapping, model, splits and evaluation; nothing is merged.

> **The class structures differ**, so class-wise scores must not be compared as if the classes were identical. Only the overall numbers and the feature rankings (identical feature definitions) are compared directly.

## 1. Class structures

### MARIDA (5 classes)

|   consolidated_id | consolidated_name    | original_classes                                                                          |   train |    val |   test |   total |
|------------------:|:---------------------|:------------------------------------------------------------------------------------------|--------:|-------:|-------:|--------:|
|                 0 | Ignored              | Clouds                                                                                    |   65295 |  19262 |  32843 |  117400 |
|                 1 | Marine Debris        | Marine Debris                                                                             |    1943 |   1075 |    381 |    3399 |
|                 2 | Algae                | Dense Sargassum, Sparse Sargassum                                                         |    1961 |   1552 |   1641 |    5154 |
|                 3 | Water                | Marine Water, Foam, Turbid Water, Shallow Water, Waves, Cloud Shadows, Wakes, Mixed Water |  201866 |  64216 |  65738 |  331820 |
|                 4 | Sediment-Laden Water | Sediment-Laden Water                                                                      |  154335 | 125565 |  93037 |  372937 |
|                 5 | Non-Pollutants       | Natural Organic Material, Ship                                                            |    4012 |   1432 |   1223 |    6667 |

### MADOS (6 classes)

|   consolidated_id | consolidated_name    | original_classes                                                  |   train |    val |   test |   total |
|------------------:|:---------------------|:------------------------------------------------------------------|--------:|-------:|-------:|--------:|
|                 0 | Ignored              | nan                                                               |       0 |      0 |      0 |       0 |
|                 1 | Marine Debris        | Marine Debris                                                     |    2561 |   1162 |    973 |    4696 |
|                 2 | Oil Spill            | Oil Spill                                                         |  140584 |  42456 |  51528 |  234568 |
|                 3 | Algae                | Dense Sargassum, Sparse Floating Algae                            |    4397 |   1794 |   3089 |    9280 |
|                 4 | Water                | Marine Water, Foam, Turbid Water, Shallow Water, Waves & Wakes    |  434281 | 175756 | 201153 |  811190 |
|                 5 | Sediment-Laden Water | Sediment-Laden Water                                              |  157242 | 125565 |  93254 |  376061 |
|                 6 | Non-Pollutants       | Natural Organic Material, Ship, Oil Platform, Jellyfish, Sea snot |   22652 |  11388 |  11150 |   45190 |

## 2. Overall metrics (25-feature models)

| dataset   | split   |   n_pixels |   overall_accuracy |   macro_precision |   macro_recall |   macro_f1 |   weighted_precision |   weighted_recall |   weighted_f1 |   mean_iou |   cohen_kappa |
|:----------|:--------|-----------:|-------------------:|------------------:|---------------:|-----------:|---------------------:|------------------:|--------------:|-----------:|--------------:|
| MARIDA    | val     |     193840 |             0.9906 |            0.8652 |         0.9143 |     0.8815 |               0.9922 |            0.9906 |        0.9912 |     0.8137 |        0.9801 |
| MARIDA    | test    |     162020 |             0.9915 |            0.8920 |         0.9350 |     0.9099 |               0.9917 |            0.9915 |        0.9915 |     0.8491 |        0.9831 |
| MADOS     | val     |     358121 |             0.8483 |            0.8256 |         0.8287 |     0.8201 |               0.8816 |            0.8483 |        0.8594 |     0.7188 |        0.7649 |
| MADOS     | test    |     361147 |             0.8341 |            0.7846 |         0.8150 |     0.7834 |               0.8677 |            0.8341 |        0.8445 |     0.6721 |        0.7376 |

## 3. Class-wise performance (test), per dataset

### MARIDA

|   class_id | class_name           |   precision |   recall |     f1 |    iou |   support_true |   predicted |
|-----------:|:---------------------|------------:|---------:|-------:|-------:|---------------:|------------:|
|          1 | Marine Debris        |      0.6686 |   0.9055 | 0.7692 | 0.6250 |            381 |         516 |
|          2 | Algae                |      0.9901 |   0.9720 | 0.9809 | 0.9626 |           1641 |        1611 |
|          3 | Water                |      0.9962 |   0.9847 | 0.9904 | 0.9810 |          65738 |       64973 |
|          4 | Sediment-Laden Water |      0.9923 |   0.9993 | 0.9958 | 0.9916 |          93037 |       93696 |
|          5 | Non-Pollutants       |      0.8129 |   0.8136 | 0.8132 | 0.6853 |           1223 |        1224 |

### MADOS

|   class_id | class_name           |   precision |   recall |     f1 |    iou |   support_true |   predicted |
|-----------:|:---------------------|------------:|---------:|-------:|-------:|---------------:|------------:|
|          1 | Marine Debris        |      0.4411 |   0.7934 | 0.5670 | 0.3957 |            973 |        1750 |
|          2 | Oil Spill            |      0.4707 |   0.7155 | 0.5679 | 0.3965 |          51528 |       78323 |
|          3 | Algae                |      0.9720 |   0.7303 | 0.8340 | 0.7153 |           3089 |        2321 |
|          4 | Water                |      0.9118 |   0.7882 | 0.8455 | 0.7323 |         201153 |      173885 |
|          5 | Sediment-Laden Water |      0.9862 |   0.9990 | 0.9926 | 0.9853 |          93254 |       94466 |
|          6 | Non-Pollutants       |      0.9255 |   0.8634 | 0.8934 | 0.8073 |          11150 |       10402 |

Classes that share a NAME in both datasets (their source classes differ, see section 1; e.g. MARIDA Water also contains Mixed Water / Cloud Shadows, MADOS Non-Pollutants also contains Oil Platform / Jellyfish / Sea snot):

| class_name           |   MARIDA_f1 |   MARIDA_iou |   MADOS_f1 |   MADOS_iou |
|:---------------------|------------:|-------------:|-----------:|------------:|
| Marine Debris        |      0.7692 |       0.6250 |     0.5670 |      0.3957 |
| Algae                |      0.9809 |       0.9626 |     0.8340 |      0.7153 |
| Water                |      0.9904 |       0.9810 |     0.8455 |      0.7323 |
| Sediment-Laden Water |      0.9958 |       0.9916 |     0.9926 |      0.9853 |
| Non-Pollutants       |      0.8132 |       0.6853 |     0.8934 |      0.8073 |

## 4. Most influential features

MDI = impurity importance of the 25-feature model (train split; used for Top-K). Permutation = drop in validation macro F1 when the feature is shuffled.

| dataset   | group          | top3_by_MDI                                  | top3_by_permutation   |   group_total_MDI |
|:----------|:---------------|:---------------------------------------------|:----------------------|------------------:|
| MARIDA    | Spectral band  | nm665 (0.049), nm1600 (0.039), nm842 (0.037) | nm1600, nm865, nm665  |            0.2887 |
| MARIDA    | Spectral index | NRD (0.113), NDVI (0.096), FDI (0.087)       | BSI, NDVI, NDWI       |            0.5651 |
| MARIDA    | GLCM texture   | CON (0.066), DIS (0.039), HOMO (0.018)       | CON, COR, DIS         |            0.1462 |
| MADOS     | Spectral band  | nm665 (0.054), nm440 (0.053), nm490 (0.039)  | nm1600, nm2200, nm560 |            0.3581 |
| MADOS     | Spectral index | NRD (0.093), NDVI (0.092), FAI (0.082)       | NDVI, BSI, FDI        |            0.4977 |
| MADOS     | GLCM texture   | CON (0.049), COR (0.026), DIS (0.022)        | CON, COR, DIS         |            0.1442 |

### Full ranking (both datasets)

| feature   | group          |   mdi_MARIDA |   mdi_rank_MARIDA |   perm_importance_mean_MARIDA |   perm_rank_MARIDA |   mdi_MADOS |   mdi_rank_MADOS |   perm_importance_mean_MADOS |   perm_rank_MADOS |
|:----------|:---------------|-------------:|------------------:|------------------------------:|-------------------:|------------:|-----------------:|-----------------------------:|------------------:|
| NRD       | Spectral index |       0.1128 |                 1 |                        0.0113 |                 10 |      0.0930 |                1 |                       0.0112 |                15 |
| NDVI      | Spectral index |       0.0959 |                 2 |                        0.1105 |                  2 |      0.0923 |                2 |                       0.1508 |                 1 |
| FDI       | Spectral index |       0.0868 |                 3 |                        0.0427 |                  5 |      0.0689 |                4 |                       0.0446 |                 5 |
| BSI       | Spectral index |       0.0810 |                 4 |                        0.1440 |                  1 |      0.0429 |                9 |                       0.1141 |                 2 |
| CON       | GLCM texture   |       0.0659 |                 5 |                        0.0551 |                  3 |      0.0490 |                8 |                       0.0554 |                 3 |
| NDWI      | Spectral index |       0.0620 |                 6 |                        0.0549 |                  4 |      0.0510 |                7 |                       0.0371 |                 8 |
| NDMI      | Spectral index |       0.0531 |                 7 |                        0.0225 |                  7 |      0.0361 |               13 |                       0.0316 |                 9 |
| nm665     | Spectral band  |       0.0485 |                 8 |                        0.0101 |                 11 |      0.0535 |                5 |                       0.0208 |                12 |
| FAI       | Spectral index |       0.0467 |                 9 |                        0.0050 |                 18 |      0.0819 |                3 |                       0.0068 |                17 |
| nm1600    | Spectral band  |       0.0390 |                10 |                        0.0297 |                  6 |      0.0389 |               11 |                       0.0489 |                 4 |
| DIS       | GLCM texture   |       0.0387 |                11 |                        0.0092 |                 13 |      0.0222 |               18 |                       0.0063 |                19 |
| nm842     | Spectral band  |       0.0366 |                12 |                        0.0081 |                 16 |      0.0210 |               20 |                       0.0063 |                18 |
| nm2200    | Spectral band  |       0.0355 |                13 |                        0.0094 |                 12 |      0.0381 |               12 |                       0.0398 |                 7 |
| SI        | Spectral index |       0.0266 |                14 |                        0.0087 |                 14 |      0.0317 |               14 |                       0.0126 |                14 |
| nm865     | Spectral band  |       0.0239 |                15 |                        0.0184 |                  9 |      0.0196 |               21 |                       0.0053 |                21 |
| nm783     | Spectral band  |       0.0225 |                16 |                        0.0044 |                 20 |      0.0167 |               22 |                       0.0031 |                23 |
| nm490     | Spectral band  |       0.0189 |                17 |                        0.0079 |                 17 |      0.0395 |               10 |                       0.0187 |                13 |
| nm705     | Spectral band  |       0.0188 |                18 |                        0.0046 |                 19 |      0.0280 |               16 |                       0.0238 |                11 |
| nm560     | Spectral band  |       0.0186 |                19 |                        0.0082 |                 15 |      0.0284 |               15 |                       0.0279 |                10 |
| HOMO      | GLCM texture   |       0.0184 |                20 |                        0.0026 |                 23 |      0.0156 |               23 |                       0.0012 |                24 |
| nm740     | Spectral band  |       0.0149 |                21 |                        0.0027 |                 21 |      0.0210 |               19 |                       0.0012 |                25 |
| nm440     | Spectral band  |       0.0114 |                22 |                        0.0006 |                 25 |      0.0535 |                6 |                       0.0081 |                16 |
| COR       | GLCM texture   |       0.0095 |                23 |                        0.0206 |                  8 |      0.0264 |               17 |                       0.0408 |                 6 |
| ENER      | GLCM texture   |       0.0072 |                24 |                        0.0026 |                 22 |      0.0155 |               24 |                       0.0041 |                22 |
| ASM       | GLCM texture   |       0.0064 |                25 |                        0.0023 |                 24 |      0.0154 |               25 |                       0.0059 |                20 |

Spearman correlation of the MDI rankings MARIDA vs MADOS: **0.739**.

- MARIDA: MDI vs permutation Spearman 0.790; top-5 overlap 4/5, top-10 overlap 8/10.
- MADOS: MDI vs permutation Spearman 0.631; top-5 overlap 2/5, top-10 overlap 5/10.

## 5. Top-K feature configurations

Features selected by the MDI ranking of each dataset's own full model (train split only); K = 25 is the full baseline.

| dataset   | split   | config   |   k |   overall_accuracy |   macro_f1 |   weighted_f1 |   mean_iou |   cohen_kappa |   delta_macro_f1_vs_all25 |
|:----------|:--------|:---------|----:|-------------------:|-----------:|--------------:|-----------:|--------------:|--------------------------:|
| MARIDA    | test    | top_5    |   5 |             0.9911 |     0.8556 |        0.9912 |     0.7808 |        0.9823 |                   -0.0543 |
| MARIDA    | test    | top_10   |  10 |             0.9911 |     0.8892 |        0.9912 |     0.8212 |        0.9825 |                   -0.0207 |
| MARIDA    | test    | top_15   |  15 |             0.9900 |     0.8940 |        0.9901 |     0.8272 |        0.9801 |                   -0.0159 |
| MARIDA    | test    | top_20   |  20 |             0.9919 |     0.9060 |        0.9920 |     0.8439 |        0.9839 |                   -0.0039 |
| MARIDA    | test    | all_25   |  25 |             0.9915 |     0.9099 |        0.9915 |     0.8491 |        0.9831 |                    0.0000 |
| MARIDA    | val     | top_5    |   5 |             0.9885 |     0.8602 |        0.9888 |     0.7821 |        0.9755 |                   -0.0212 |
| MARIDA    | val     | top_10   |  10 |             0.9920 |     0.8970 |        0.9920 |     0.8306 |        0.9830 |                    0.0155 |
| MARIDA    | val     | top_15   |  15 |             0.9901 |     0.8782 |        0.9905 |     0.8066 |        0.9790 |                   -0.0032 |
| MARIDA    | val     | top_20   |  20 |             0.9919 |     0.8868 |        0.9923 |     0.8191 |        0.9828 |                    0.0053 |
| MARIDA    | val     | all_25   |  25 |             0.9906 |     0.8815 |        0.9912 |     0.8137 |        0.9801 |                    0.0000 |
| MADOS     | test    | top_5    |   5 |             0.6641 |     0.6072 |        0.6980 |     0.4681 |        0.5189 |                   -0.1762 |
| MADOS     | test    | top_10   |  10 |             0.7577 |     0.7275 |        0.7801 |     0.6078 |        0.6337 |                   -0.0559 |
| MADOS     | test    | top_15   |  15 |             0.7508 |     0.7302 |        0.7742 |     0.6093 |        0.6258 |                   -0.0532 |
| MADOS     | test    | top_20   |  20 |             0.8273 |     0.7826 |        0.8393 |     0.6706 |        0.7282 |                   -0.0008 |
| MADOS     | test    | all_25   |  25 |             0.8341 |     0.7834 |        0.8445 |     0.6721 |        0.7376 |                    0.0000 |
| MADOS     | val     | top_5    |   5 |             0.7573 |     0.6640 |        0.7870 |     0.5308 |        0.6483 |                   -0.1561 |
| MADOS     | val     | top_10   |  10 |             0.8697 |     0.8124 |        0.8769 |     0.7072 |        0.7949 |                   -0.0077 |
| MADOS     | val     | top_15   |  15 |             0.8765 |     0.8240 |        0.8827 |     0.7212 |        0.8053 |                    0.0039 |
| MADOS     | val     | top_20   |  20 |             0.8480 |     0.8214 |        0.8594 |     0.7206 |        0.7647 |                    0.0013 |
| MADOS     | val     | all_25   |  25 |             0.8483 |     0.8201 |        0.8594 |     0.7188 |        0.7649 |                    0.0000 |

- MARIDA Top-5: NRD, NDVI, FDI, BSI, CON; Top-10: NRD, NDVI, FDI, BSI, CON, NDWI, NDMI, nm665, FAI, nm1600
- MADOS Top-5: NRD, NDVI, FAI, FDI, nm665; Top-10: NRD, NDVI, FAI, FDI, nm665, nm440, NDWI, CON, BSI, nm490

## 6. Run time

| dataset   | stage   |   minutes | done   | where                                                                                               |
|:----------|:--------|----------:|:-------|:----------------------------------------------------------------------------------------------------|
| MARIDA    | extract |      2.69 | True   | user computer (4-CPU VM)                                                                            |
| MARIDA    | mapping |      0.11 | True   | user computer (4-CPU VM)                                                                            |
| MARIDA    | train   |      1.62 | True   | user computer (4-CPU VM)                                                                            |
| MARIDA    | topk    |      3.79 | True   | user computer (4-CPU VM)                                                                            |
| MARIDA    | maps    |     14.24 | True   | user computer (4-CPU VM)                                                                            |
| MADOS     | extract |     25.45 | True   | user computer (4-CPU VM)                                                                            |
| MADOS     | mapping |      0.11 | True   | user computer (4-CPU VM)                                                                            |
| MADOS     | train   |      9.65 | True   | user computer (4-CPU VM)                                                                            |
| MADOS     | topk    |     16.02 | True   | Top-5 fit on user computer (4-CPU VM); Top-5 eval + Top-10/15/20 in Claude cloud workspace (2 CPUs) |
| MADOS     | maps    |     29.24 | True   | user computer (4-CPU VM)                                                                            |
