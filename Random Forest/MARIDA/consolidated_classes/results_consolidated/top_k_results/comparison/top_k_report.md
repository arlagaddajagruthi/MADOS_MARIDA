# MARIDA: Top-K feature analysis (consolidated classes)

Features ranked by MDI of the full 25-feature model (train split). Val is used for comparison/selection; test only reported.

- **top_5**: NRD (Spectral index), NDVI (Spectral index), FDI (Spectral index), BSI (Spectral index), CON (GLCM texture)
- **top_10**: NRD (Spectral index), NDVI (Spectral index), FDI (Spectral index), BSI (Spectral index), CON (GLCM texture), NDWI (Spectral index), NDMI (Spectral index), nm665 (Spectral band), FAI (Spectral index), nm1600 (Spectral band)
- **top_15**: NRD (Spectral index), NDVI (Spectral index), FDI (Spectral index), BSI (Spectral index), CON (GLCM texture), NDWI (Spectral index), NDMI (Spectral index), nm665 (Spectral band), FAI (Spectral index), nm1600 (Spectral band), DIS (GLCM texture), nm842 (Spectral band), nm2200 (Spectral band), SI (Spectral index), nm865 (Spectral band)
- **top_20**: NRD (Spectral index), NDVI (Spectral index), FDI (Spectral index), BSI (Spectral index), CON (GLCM texture), NDWI (Spectral index), NDMI (Spectral index), nm665 (Spectral band), FAI (Spectral index), nm1600 (Spectral band), DIS (GLCM texture), nm842 (Spectral band), nm2200 (Spectral band), SI (Spectral index), nm865 (Spectral band), nm783 (Spectral band), nm490 (Spectral band), nm705 (Spectral band), nm560 (Spectral band), HOMO (GLCM texture)

## Overall metrics

| config   | split   |   k |   train_seconds |   overall_accuracy |   macro_precision |   macro_recall |   macro_f1 |   weighted_precision |   weighted_recall |   weighted_f1 |   mean_iou |   cohen_kappa |   delta_macro_f1_vs_all25 |
|:---------|:--------|----:|----------------:|-------------------:|------------------:|---------------:|-----------:|---------------------:|------------------:|--------------:|-----------:|--------------:|--------------------------:|
| top_5    | test    |   5 |         37.7000 |             0.9911 |            0.8404 |         0.8821 |     0.8556 |               0.9916 |            0.9911 |        0.9912 |     0.7808 |        0.9823 |                   -0.0543 |
| top_10   | test    |  10 |         53.0000 |             0.9911 |            0.8717 |         0.9137 |     0.8892 |               0.9914 |            0.9911 |        0.9912 |     0.8212 |        0.9825 |                   -0.0207 |
| top_15   | test    |  15 |         46.1000 |             0.9900 |            0.8762 |         0.9182 |     0.8940 |               0.9903 |            0.9900 |        0.9901 |     0.8272 |        0.9801 |                   -0.0159 |
| top_20   | test    |  20 |         54.8000 |             0.9919 |            0.8897 |         0.9281 |     0.9060 |               0.9921 |            0.9919 |        0.9920 |     0.8439 |        0.9839 |                   -0.0039 |
| all_25   | test    |  25 |         62.7000 |             0.9915 |            0.8920 |         0.9350 |     0.9099 |               0.9917 |            0.9915 |        0.9915 |     0.8491 |        0.9831 |                    0.0000 |
| top_5    | val     |   5 |         37.7000 |             0.9885 |            0.8473 |         0.8761 |     0.8602 |               0.9892 |            0.9885 |        0.9888 |     0.7821 |        0.9755 |                   -0.0212 |
| top_10   | val     |  10 |         53.0000 |             0.9920 |            0.8947 |         0.9004 |     0.8970 |               0.9921 |            0.9920 |        0.9920 |     0.8306 |        0.9830 |                    0.0155 |
| top_15   | val     |  15 |         46.1000 |             0.9901 |            0.8627 |         0.9040 |     0.8782 |               0.9911 |            0.9901 |        0.9905 |     0.8066 |        0.9790 |                   -0.0032 |
| top_20   | val     |  20 |         54.8000 |             0.9919 |            0.8727 |         0.9119 |     0.8868 |               0.9929 |            0.9919 |        0.9923 |     0.8191 |        0.9828 |                    0.0053 |
| all_25   | val     |  25 |         62.7000 |             0.9906 |            0.8652 |         0.9143 |     0.8815 |               0.9922 |            0.9906 |        0.9912 |     0.8137 |        0.9801 |                    0.0000 |

## Per-class F1 (val)

| class_name           |   top_5 |   top_10 |   top_15 |   top_20 |   all_25 |
|:---------------------|--------:|---------:|---------:|---------:|---------:|
| Marine Debris        |  0.7172 |   0.8076 |   0.6934 |   0.6899 |   0.6511 |
| Algae                |  0.9450 |   0.9634 |   0.9672 |   0.9743 |   0.9767 |
| Water                |  0.9893 |   0.9914 |   0.9914 |   0.9939 |   0.9932 |
| Sediment-Laden Water |  0.9952 |   0.9973 |   0.9957 |   0.9967 |   0.9955 |
| Non-Pollutants       |  0.6545 |   0.7254 |   0.7435 |   0.7790 |   0.7908 |

## Per-class F1 (test)

| class_name           |   top_5 |   top_10 |   top_15 |   top_20 |   all_25 |
|:---------------------|--------:|---------:|---------:|---------:|---------:|
| Marine Debris        |  0.6106 |   0.7522 |   0.7621 |   0.7710 |   0.7692 |
| Algae                |  0.9657 |   0.9763 |   0.9778 |   0.9825 |   0.9809 |
| Water                |  0.9907 |   0.9902 |   0.9887 |   0.9909 |   0.9904 |
| Sediment-Laden Water |  0.9973 |   0.9966 |   0.9954 |   0.9964 |   0.9958 |
| Non-Pollutants       |  0.7137 |   0.7307 |   0.7462 |   0.7890 |   0.8132 |

Best val macro F1: top_10 (0.8970). Smallest K within 0.01 val macro F1 of the full model: top_10 (0.8970).
