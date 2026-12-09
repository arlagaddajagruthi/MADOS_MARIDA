# MARIDA: Random Forest vs LightGBM (consolidated classes)

Same 25 features, splits, preprocessing and weights. "val-tuned" multiplies the class probabilities by per-class weights chosen on the validation split only.

## Overall

| model                              | split   |   overall_accuracy |   macro_precision |   macro_recall |   macro_f1 |   weighted_f1 |   mean_iou |   cohen_kappa |
|:-----------------------------------|:--------|-------------------:|------------------:|---------------:|-----------:|--------------:|-----------:|--------------:|
| Random Forest                      | val     |             0.9906 |            0.8652 |         0.9143 |     0.8815 |        0.9912 |     0.8137 |        0.9801 |
| LightGBM                           | val     |             0.9907 |            0.9165 |         0.9127 |     0.9145 |        0.9908 |     0.8551 |        0.9804 |
| LightGBM (val-tuned class weights) | val     |             0.9947 |            0.9233 |         0.9130 |     0.9181 |        0.9947 |     0.8611 |        0.9887 |
| Random Forest                      | test    |             0.9915 |            0.8920 |         0.9350 |     0.9099 |        0.9915 |     0.8491 |        0.9831 |
| LightGBM                           | test    |             0.9948 |            0.8874 |         0.9197 |     0.9028 |        0.9949 |     0.8395 |        0.9898 |
| LightGBM (val-tuned class weights) | test    |             0.9944 |            0.8886 |         0.9191 |     0.9032 |        0.9945 |     0.8400 |        0.9889 |

## Per-class F1 / IoU (val)

| class_name           |   Random Forest_F1 |   LightGBM_F1 |   LightGBM (val-tuned)_F1 |   Random Forest_IoU |   LightGBM_IoU |   LightGBM (val-tuned)_IoU |
|:---------------------|-------------------:|--------------:|--------------------------:|--------------------:|---------------:|---------------------------:|
| Marine Debris        |             0.6511 |        0.8186 |                    0.8245 |              0.4827 |         0.6930 |                     0.7014 |
| Algae                |             0.9767 |        0.9800 |                    0.9800 |              0.9544 |         0.9609 |                     0.9609 |
| Water                |             0.9932 |        0.9885 |                    0.9946 |              0.9865 |         0.9773 |                     0.9893 |
| Sediment-Laden Water |             0.9955 |        0.9958 |                    0.9986 |              0.9911 |         0.9917 |                     0.9973 |
| Non-Pollutants       |             0.7908 |        0.7897 |                    0.7926 |              0.6540 |         0.6525 |                     0.6564 |

## Per-class F1 / IoU (test)

| class_name           |   Random Forest_F1 |   LightGBM_F1 |   LightGBM (val-tuned)_F1 |   Random Forest_IoU |   LightGBM_IoU |   LightGBM (val-tuned)_IoU |
|:---------------------|-------------------:|--------------:|--------------------------:|--------------------:|---------------:|---------------------------:|
| Marine Debris        |             0.7692 |        0.7562 |                    0.7580 |              0.6250 |         0.6079 |                     0.6103 |
| Algae                |             0.9809 |        0.9740 |                    0.9743 |              0.9626 |         0.9493 |                     0.9499 |
| Water                |             0.9904 |        0.9944 |                    0.9941 |              0.9810 |         0.9889 |                     0.9883 |
| Sediment-Laden Water |             0.9958 |        0.9993 |                    0.9987 |              0.9916 |         0.9986 |                     0.9974 |
| Non-Pollutants       |             0.8132 |        0.7901 |                    0.7907 |              0.6853 |         0.6530 |                     0.6538 |

## Top-K (macro F1, mIoU)

| config   | split   |   macro_f1_lgbm |   mean_iou_lgbm |   macro_f1_rf |   mean_iou_rf |
|:---------|:--------|----------------:|----------------:|--------------:|--------------:|
| top_5    | test    |          0.8514 |          0.7768 |        0.8556 |        0.7808 |
| top_10   | test    |          0.8731 |          0.8024 |        0.8892 |        0.8212 |
| top_15   | test    |          0.8875 |          0.8199 |        0.8940 |        0.8272 |
| top_20   | test    |          0.8888 |          0.8225 |        0.9060 |        0.8439 |
| all_25   | test    |          0.9028 |          0.8395 |        0.9099 |        0.8491 |
| top_5    | val     |          0.8663 |          0.7894 |        0.8602 |        0.7821 |
| top_10   | val     |          0.8663 |          0.7950 |        0.8970 |        0.8306 |
| top_15   | val     |          0.9002 |          0.8343 |        0.8782 |        0.8066 |
| top_20   | val     |          0.9093 |          0.8490 |        0.8868 |        0.8191 |
| all_25   | val     |          0.9145 |          0.8551 |        0.8815 |        0.8137 |

Map variant (chosen on validation macro F1): lgbm_tuned. Tuned class weights: {'Marine Debris': np.float64(0.867), 'Algae': np.float64(0.867), 'Water': np.float64(0.867), 'Sediment-Laden Water': np.float64(1.055), 'Non-Pollutants': np.float64(0.867)}
