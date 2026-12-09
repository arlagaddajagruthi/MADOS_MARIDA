# LightGBM on the consolidated MARIDA and MADOS classes

Gradient-boosted trees (LightGBM) trained on exactly the same 25 features, splits, preprocessing,
ignored-pixel exclusion and confidence weights as the consolidated-class Random Forest in
`Random Forest/<DATASET>/consolidated_classes/`, so the two models can be compared class by class.

```
LightGBM/
├── README.md                      # this file
├── LightGBM_consolidated_report.md   # results of both datasets vs Random Forest
├── MARIDA/consolidated_classes/   # 5 classes (Clouds ignored)
└── MADOS/consolidated_classes/    # 6 classes
    ├── README.md
    ├── configuration/config_lightgbm.py   # paths + LightGBM parameters
    ├── train_eval_lightgbm.py             # train, evaluate, tune, feature importance, Top-K, RF comparison
    ├── predict_maps_lightgbm.py           # maps of every test patch
    ├── sample_maps_by_class.py            # RF vs LightGBM example maps, 3 patches per class
    └── results_consolidated/
        ├── models/                # lgbm_all25.txt, lgbm_top<k>.txt, class weights, selection files
        ├── metrics/               # {val,test} metrics for lgbm and lgbm_tuned (JSON/CSV/TXT + plots)
        ├── confusion_matrices/    # counts, row- and column-normalised (CSV + 300 dpi PNG)
        ├── feature_importance/    # gain + permutation ranking, Top-5/10, categories, class-wise
        ├── top_k_results/         # Top-5/10/15/20 vs all 25
        ├── comparison_with_rf/    # Random Forest vs LightGBM, overall and per class (+ report .md)
        ├── predictions/           # maps/*.tif, sample_maps_by_class/<class>/*.png, test pixel predictions
        └── logs/                  # logs, timing_train_eval.json, timing_maps.json
```

The code reads, and never writes, `Random Forest/<DATASET>/consolidated_classes/`: the feature table
(`results_consolidated/features/features_original_labels.h5`), the class mapping and shared helpers, and
the RF results used in `comparison_with_rf/`. Run the RF pipeline's feature extraction first.
