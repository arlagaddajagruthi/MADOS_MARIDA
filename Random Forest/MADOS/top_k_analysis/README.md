# Top-k feature analysis (Random Forest, MADOS)

Does the RF need all 25 features? This retrains the RF on only the **top 5, 10 and 15 features
ranked by mean |SHAP|** (from `shap_analysis/Results_and_Reports/top_<k>_features.csv`) and compares
the metrics with the full 25-feature model.

Every model uses the same set-up as `random_forest/train_eval.py`: the same RF hyper-parameters
(125 trees, depth 20, balanced class weights), confidence-based sample weights and all 15 MADOS
classes. Each is trained on train and evaluated on val + test.

## Run

From the `Random Forest/MADOS` folder, with the `marida` env active, after `shap_analysis/shap_analysis.py`:

```
python top_k_analysis/top_k_analysis.py                     # k = 5, 10, 15 + all 25
python top_k_analysis/top_k_analysis.py --k 5 10            # only some k
python top_k_analysis/top_k_analysis.py --no_full           # skip the all-25 reference model
python top_k_analysis/top_k_analysis.py --perm_per_class 0  # skip permutation importance (faster)
```

## Output

| Folder | Contents |
|---|---|
| `models/` | `rf_top_5.joblib`, `rf_top_10.joblib`, `rf_top_15.joblib`, `rf_all_25.joblib` (git-ignored, regenerate by running) |
| `results/top_<k>/`, `results/all_25/` | Full `rf_metrics.py` output for that model (same files as `metrics/`), plus `features.txt` |
| `results/comparison/` | `overall_metrics_by_k.csv`, `overall_metrics_vs_k.png`, per-class F1 / IoU / precision / recall tables per split, F1 and IoU heatmaps, heatmaps of the change vs all 25 features, `top_k_report.txt`, `feature_sets.json` |

## Which split to trust

The MADOS SHAP analysis explains the **val** split by default (`SHAP_SPLIT` in
`shap_analysis/shap_analysis.py`), so the features are chosen without looking at the test set and
the **test** scores are the unbiased comparison. `top_k_report.txt` states which split the
ranking came from (read from `shap_values.npz`), so the note stays correct if `SHAP_SPLIT` is changed.
