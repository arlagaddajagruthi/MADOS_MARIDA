# SVM, consolidated classes (MARIDA)

## Run

From this folder, in the `marida` conda environment:

```
python train_eval_svm.py          # grid search + train + evaluate + importance + Top-K + comparison
python sample_maps_by_class.py    # SVM maps of 3 test patches per class, next to RF and LightGBM
```

## Method

- **Inputs**: the 25 features of the RF experiment, read from
  `Random Forest/MARIDA/consolidated_classes/results_consolidated/features/`, with the same consolidated labels,
  ignored-pixel exclusion, NaN handling and confidence weights (1 / confidence level).
- **Model**: `StandardScaler` (fitted on the full training split) + `SVC(kernel='rbf', class_weight='balanced')`.
- **Training sample**: kernel SVMs scale roughly quadratically with the number of samples, so the SVM is
  trained on a class-stratified sample of the training split: at most 3,000 pixels per class, all pixels of
  smaller classes (seed 0). Evaluation always uses every validation and test pixel.
- **C and gamma**: grid C in {1, 10, 100} x gamma in {0.01, 0.04, 0.16} (0.04 = sklearn's 'scale' here), chosen by
  macro F1 on a class-stratified validation sample (`models/grid_search_val.csv`).
- **Two reported variants**: `svm` (argmax of the one-vs-rest scores, identical to `SVC.predict`) and `svm_tuned`
  (per-class score offsets chosen on validation to maximise macro F1, `models/score_offsets_tuned.json`).
  The test split is never used for any choice; maps use the variant with the higher validation macro F1.
- **Feature importance**: permutation importance on a class-stratified validation sample (3 repeats), overall
  and per class; this ranking also defines the Top-K feature sets (K = 5, 10, 15, 20), refitted with the same C and gamma.
