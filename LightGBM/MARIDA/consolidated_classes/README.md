# LightGBM, consolidated classes (MARIDA)

## Run

From this folder, in the `marida` conda environment plus `pip install lightgbm`:

```
python train_eval_lightgbm.py            # train + evaluate + feature importance + Top-K + RF comparison
python predict_maps_lightgbm.py          # prediction maps of every test patch
python predict_maps_lightgbm.py --budget 150   # optional: stop after ~150 s, run again to continue
python sample_maps_by_class.py           # RF vs LightGBM example maps, 3 test patches per class
```

## Method

- **Inputs**: the 25 features of the RF experiment (11 bands, 8 indices, 6 GLCM textures) from
  `Random Forest/MARIDA/consolidated_classes/results_consolidated/features/`, with the same consolidated
  labels, ignored-pixel exclusion, NaN handling and confidence weights (1 / confidence level).
- **Model**: LightGBM multiclass (learning rate 0.05, 63 leaves, min 40 samples per leaf, 80% feature and
  row subsampling, L2 1.0, seed 0, deterministic); see `configuration/config_lightgbm.py`.
- **Early stopping** on validation macro F1 (patience 100 rounds, at most 1,500).
- **Class weighting**: two rules are fitted, `balanced` (n / (K n_c), the RF's rule) and `sqrt` (its square
  root); the one with the higher validation macro F1 is kept (`models/class_weighting_selection.json`).
- **Two reported variants**: `lgbm` (argmax) and `lgbm_tuned` (class probabilities multiplied by per-class
  weights chosen on validation to maximise macro F1; `models/class_weights_tuned.json`). The test split is
  never used for any choice. The maps use the variant with the higher validation macro F1 (`models/map_variant.json`).
- **Feature importance**: LightGBM gain (primary, used for Top-K) and permutation importance on a
  class-stratified validation sample (overall and per class), compared with the RF's MDI ranking.
- **Top-K**: K = 5, 10, 15, 20 features by gain, same training recipe.
