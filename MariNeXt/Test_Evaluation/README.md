# MariNeXt test-set evaluation (MADOS test split)

Model: run 1 (`model_code/marinext/trained_models/1/marinext_1.pth`). Data: the untouched MADOS test split
(`MADOS/splits/test_X.txt`, 728 patches); no training or validation data used.
Protocol: identical to `model_code/marinext/evaluation.py` defaults (8x test-time augmentation with pixel-wise majority
vote, NMF generator seeded with 0 before every patch, only annotated pixels scored).
Inference used the validated NumPy port of MariNeXt (`SHAP_Analysis/SHAP_Analysis_Code/marinext_numpy.py`),
because PyTorch was not available.

| File | Contents |
|---|---|
| `test_evaluation_results.md` | Table 1 and Table 2 with notes (main result) |
| `classwise_metrics_tta.csv` | TP, FP, FN, precision, recall, F1, IoU per class |
| `confusion_matrix_counts_tta.csv` / `confusion_matrix_row_percent_tta.csv` | Confusion matrix (rows = ground truth) |
| `*_single.csv`, `table2_single_pass.md` | Same without test-time augmentation (one forward pass) |
| `per_patch_confusion_matrices.npz` | 728 per-patch confusion matrices (audit trail) |
| `test_evaluation_summary.json` | Headline numbers and verification checks |
| `code/` | Scripts used (`test_eval_worker.py`, `test_eval_driver.py`, `test_metrics.py`) |
