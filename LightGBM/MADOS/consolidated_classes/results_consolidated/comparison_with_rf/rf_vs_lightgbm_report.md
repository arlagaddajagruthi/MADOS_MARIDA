# MADOS: Random Forest vs LightGBM (consolidated classes)

Same 25 features, splits, preprocessing and weights. "val-tuned" multiplies the class probabilities by per-class weights chosen on the validation split only.

## Overall

| model                              | split   |   overall_accuracy |   macro_precision |   macro_recall |   macro_f1 |   weighted_f1 |   mean_iou |   cohen_kappa |
|:-----------------------------------|:--------|-------------------:|------------------:|---------------:|-----------:|--------------:|-----------:|--------------:|
| Random Forest                      | val     |             0.8483 |            0.8256 |         0.8287 |     0.8201 |        0.8594 |     0.7188 |        0.7649 |
| LightGBM                           | val     |             0.8845 |            0.8280 |         0.8699 |     0.8457 |        0.8896 |     0.7505 |        0.8179 |
| LightGBM (val-tuned class weights) | val     |             0.8957 |            0.8611 |         0.8598 |     0.8602 |        0.8969 |     0.7738 |        0.8326 |
| Random Forest                      | test    |             0.8341 |            0.7846 |         0.8150 |     0.7834 |        0.8445 |     0.6721 |        0.7376 |
| LightGBM                           | test    |             0.8347 |            0.7690 |         0.8393 |     0.7821 |        0.8458 |     0.6724 |        0.7403 |
| LightGBM (val-tuned class weights) | test    |             0.8437 |            0.7856 |         0.8319 |     0.7953 |        0.8518 |     0.6885 |        0.7504 |

## Per-class F1 / IoU (val)

| class_name           |   Random Forest_F1 |   LightGBM_F1 |   LightGBM (val-tuned)_F1 |   Random Forest_IoU |   LightGBM_IoU |   LightGBM (val-tuned)_IoU |
|:---------------------|-------------------:|--------------:|--------------------------:|--------------------:|---------------:|---------------------------:|
| Marine Debris        |             0.7911 |        0.8215 |                    0.8602 |              0.6544 |         0.6970 |                     0.7546 |
| Oil Spill            |             0.5283 |        0.6039 |                    0.6023 |              0.3589 |         0.4326 |                     0.4309 |
| Algae                |             0.9177 |        0.9243 |                    0.9451 |              0.8479 |         0.8592 |                     0.8959 |
| Water                |             0.8424 |        0.8868 |                    0.8996 |              0.7277 |         0.7966 |                     0.8175 |
| Sediment-Laden Water |             0.9964 |        0.9944 |                    0.9958 |              0.9928 |         0.9889 |                     0.9917 |
| Non-Pollutants       |             0.8447 |        0.8431 |                    0.8584 |              0.7312 |         0.7288 |                     0.7519 |

## Per-class F1 / IoU (test)

| class_name           |   Random Forest_F1 |   LightGBM_F1 |   LightGBM (val-tuned)_F1 |   Random Forest_IoU |   LightGBM_IoU |   LightGBM (val-tuned)_IoU |
|:---------------------|-------------------:|--------------:|--------------------------:|--------------------:|---------------:|---------------------------:|
| Marine Debris        |             0.5670 |        0.5321 |                    0.5778 |              0.3957 |         0.3624 |                     0.4063 |
| Oil Spill            |             0.5679 |        0.5777 |                    0.5763 |              0.3965 |         0.4062 |                     0.4048 |
| Algae                |             0.8340 |        0.8709 |                    0.8834 |              0.7153 |         0.7713 |                     0.7912 |
| Water                |             0.8455 |        0.8451 |                    0.8563 |              0.7323 |         0.7318 |                     0.7487 |
| Sediment-Laden Water |             0.9926 |        0.9946 |                    0.9920 |              0.9853 |         0.9892 |                     0.9842 |
| Non-Pollutants       |             0.8934 |        0.8723 |                    0.8862 |              0.8073 |         0.7735 |                     0.7957 |

## Top-K (macro F1, mIoU)

| config   | split   |   macro_f1_lgbm |   mean_iou_lgbm |   macro_f1_rf |   mean_iou_rf |
|:---------|:--------|----------------:|----------------:|--------------:|--------------:|
| top_5    | test    |          0.6152 |          0.4928 |        0.6072 |        0.4681 |
| top_10   | test    |          0.6895 |          0.5571 |        0.7275 |        0.6078 |
| top_15   | test    |          0.7686 |          0.6567 |        0.7302 |        0.6093 |
| top_20   | test    |          0.7754 |          0.6633 |        0.7826 |        0.6706 |
| all_25   | test    |          0.7821 |          0.6724 |        0.7834 |        0.6721 |
| top_5    | val     |          0.6106 |          0.4828 |        0.6640 |        0.5308 |
| top_10   | val     |          0.7280 |          0.5991 |        0.8124 |        0.7072 |
| top_15   | val     |          0.8172 |          0.7134 |        0.8240 |        0.7212 |
| top_20   | val     |          0.8364 |          0.7378 |        0.8214 |        0.7206 |
| all_25   | val     |          0.8457 |          0.7505 |        0.8201 |        0.7188 |

Map variant (chosen on validation macro F1): lgbm_tuned. Tuned class weights: {'Marine Debris': np.float64(0.2), 'Oil Spill': np.float64(0.647), 'Algae': np.float64(0.867), 'Water': np.float64(1.56), 'Sediment-Laden Water': np.float64(10.0), 'Non-Pollutants': np.float64(0.532)}
