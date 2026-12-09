# SVM on the consolidated MARIDA and MADOS classes

RBF-kernel Support Vector Machine trained on exactly the same 25 features, splits, preprocessing,
ignored-pixel exclusion and confidence weights as the consolidated-class Random Forest
(`Random Forest/`) and LightGBM (`LightGBM/`), so the three models can be compared class by class.

```
SVM/
├── README.md                      # this file
├── MARIDA/consolidated_classes/   # 5 classes (Clouds ignored)
└── MADOS/consolidated_classes/    # 6 classes
    ├── README.md
    ├── configuration/config_svm.py    # paths + SVM settings (sample size, C / gamma grid)
    ├── train_eval_svm.py              # grid search, train, evaluate, tune, permutation importance, Top-K, comparison
    ├── sample_maps_by_class.py        # RF vs LightGBM vs SVM example maps, 3 test patches per class
    └── results_consolidated/
        ├── models/                # svm_all25.joblib, svm_top<k>.joblib, grid search, offsets, metadata
        ├── metrics/               # {val,test} metrics for svm and svm_tuned (JSON/CSV/TXT + plots)
        ├── confusion_matrices/    # counts, row- and column-normalised (CSV + 300 dpi PNG)
        ├── feature_importance/    # permutation ranking, Top-5/10, categories, class-wise
        ├── top_k_results/         # Top-5/10/15/20 vs all 25
        ├── comparison/            # SVM vs Random Forest vs LightGBM (tables, plot, report .md)
        ├── predictions/           # test pixel predictions, maps of the example patches, sample_maps_by_class/
        └── logs/                  # log + timing_train_eval.json
```

The code reads, and never writes, `Random Forest/<DATASET>/consolidated_classes/` (feature table, class
mapping, helpers, RF results and maps) and `LightGBM/<DATASET>/consolidated_classes/` (results and maps
for the comparison).
