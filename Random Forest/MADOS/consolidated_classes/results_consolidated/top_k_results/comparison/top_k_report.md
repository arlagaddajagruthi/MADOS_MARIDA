# MADOS: Top-K feature analysis (consolidated classes)

Features ranked by MDI of the full 25-feature model (train split). Val is used for comparison/selection; test only reported.

- **top_5**: NRD (Spectral index), NDVI (Spectral index), FAI (Spectral index), FDI (Spectral index), nm665 (Spectral band)
- **top_10**: NRD (Spectral index), NDVI (Spectral index), FAI (Spectral index), FDI (Spectral index), nm665 (Spectral band), nm440 (Spectral band), NDWI (Spectral index), CON (GLCM texture), BSI (Spectral index), nm490 (Spectral band)
- **top_15**: NRD (Spectral index), NDVI (Spectral index), FAI (Spectral index), FDI (Spectral index), nm665 (Spectral band), nm440 (Spectral band), NDWI (Spectral index), CON (GLCM texture), BSI (Spectral index), nm490 (Spectral band), nm1600 (Spectral band), nm2200 (Spectral band), NDMI (Spectral index), SI (Spectral index), nm560 (Spectral band)
- **top_20**: NRD (Spectral index), NDVI (Spectral index), FAI (Spectral index), FDI (Spectral index), nm665 (Spectral band), nm440 (Spectral band), NDWI (Spectral index), CON (GLCM texture), BSI (Spectral index), nm490 (Spectral band), nm1600 (Spectral band), nm2200 (Spectral band), NDMI (Spectral index), SI (Spectral index), nm560 (Spectral band), nm705 (Spectral band), COR (GLCM texture), DIS (GLCM texture), nm740 (Spectral band), nm842 (Spectral band)

## Overall metrics

| config   | split   |   k |   train_seconds |   overall_accuracy |   macro_precision |   macro_recall |   macro_f1 |   weighted_precision |   weighted_recall |   weighted_f1 |   mean_iou |   cohen_kappa |   delta_macro_f1_vs_all25 |
|:---------|:--------|----:|----------------:|-------------------:|------------------:|---------------:|-----------:|---------------------:|------------------:|--------------:|-----------:|--------------:|--------------------------:|
| top_5    | test    |   5 |        184.6000 |             0.6641 |            0.6108 |         0.6883 |     0.6072 |               0.8128 |            0.6641 |        0.6980 |     0.4681 |        0.5189 |                   -0.1762 |
| top_10   | test    |  10 |        224.8000 |             0.7577 |            0.7387 |         0.7730 |     0.7275 |               0.8401 |            0.7577 |        0.7801 |     0.6078 |        0.6337 |                   -0.0559 |
| top_15   | test    |  15 |        216.8000 |             0.7508 |            0.7435 |         0.7752 |     0.7302 |               0.8407 |            0.7508 |        0.7742 |     0.6093 |        0.6258 |                   -0.0532 |
| top_20   | test    |  20 |        254.6000 |             0.8273 |            0.7845 |         0.8140 |     0.7826 |               0.8661 |            0.8273 |        0.8393 |     0.6706 |        0.7282 |                   -0.0008 |
| all_25   | test    |  25 |        440.0000 |             0.8341 |            0.7846 |         0.8150 |     0.7834 |               0.8677 |            0.8341 |        0.8445 |     0.6721 |        0.7376 |                    0.0000 |
| top_5    | val     |   5 |        184.6000 |             0.7573 |            0.6478 |         0.7468 |     0.6640 |               0.8725 |            0.7573 |        0.7870 |     0.5308 |        0.6483 |                   -0.1561 |
| top_10   | val     |  10 |        224.8000 |             0.8697 |            0.8183 |         0.8178 |     0.8124 |               0.8892 |            0.8697 |        0.8769 |     0.7072 |        0.7949 |                   -0.0077 |
| top_15   | val     |  15 |        216.8000 |             0.8765 |            0.8331 |         0.8246 |     0.8240 |               0.8937 |            0.8765 |        0.8827 |     0.7212 |        0.8053 |                    0.0039 |
| top_20   | val     |  20 |        254.6000 |             0.8480 |            0.8297 |         0.8274 |     0.8214 |               0.8823 |            0.8480 |        0.8594 |     0.7206 |        0.7647 |                    0.0013 |
| all_25   | val     |  25 |        440.0000 |             0.8483 |            0.8256 |         0.8287 |     0.8201 |               0.8816 |            0.8483 |        0.8594 |     0.7188 |        0.7649 |                    0.0000 |

## Per-class F1 (val)

| class_name           |   top_5 |   top_10 |   top_15 |   top_20 |   all_25 |
|:---------------------|--------:|---------:|---------:|---------:|---------:|
| Marine Debris        |  0.5250 |   0.7243 |   0.7566 |   0.8057 |   0.7911 |
| Oil Spill            |  0.5170 |   0.5535 |   0.5771 |   0.5277 |   0.5283 |
| Algae                |  0.8453 |   0.9040 |   0.9030 |   0.9191 |   0.9177 |
| Water                |  0.7747 |   0.8729 |   0.8779 |   0.8424 |   0.8424 |
| Sediment-Laden Water |  0.9331 |   0.9977 |   0.9984 |   0.9971 |   0.9964 |
| Non-Pollutants       |  0.3888 |   0.8221 |   0.8308 |   0.8362 |   0.8447 |

## Per-class F1 (test)

| class_name           |   top_5 |   top_10 |   top_15 |   top_20 |   all_25 |
|:---------------------|--------:|---------:|---------:|---------:|---------:|
| Marine Debris        |  0.3923 |   0.4897 |   0.5222 |   0.5838 |   0.5670 |
| Oil Spill            |  0.4294 |   0.4605 |   0.4589 |   0.5537 |   0.5679 |
| Algae                |  0.7767 |   0.8144 |   0.8085 |   0.8459 |   0.8340 |
| Water                |  0.6759 |   0.7587 |   0.7482 |   0.8389 |   0.8455 |
| Sediment-Laden Water |  0.9250 |   0.9970 |   0.9974 |   0.9958 |   0.9926 |
| Non-Pollutants       |  0.4441 |   0.8447 |   0.8462 |   0.8773 |   0.8934 |

Best val macro F1: top_15 (0.8240). Smallest K within 0.01 val macro F1 of the full model: top_10 (0.8124).
