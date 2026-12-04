# SHAP_Analysis_Code

Scripts that produced every result in `SHAP_Analysis/`. They need only NumPy, SciPy (optional), pandas,
matplotlib and tifffile **or** Pillow; PyTorch and the `shap` package are **not** required.

| File | Purpose |
|---|---|
| `pth_loader.py` | Reads a PyTorch `.pth` state dict into NumPy arrays without torch (restricted unpickler). |
| `marinext_numpy.py` | Layer-by-layer NumPy re-implementation of the MariNeXt forward pass (MSCAN encoder + LightHamHead/NMF decoder) using the trained weights. |
| `mados_io.py` | MADOS patch loader identical in effect to `MariNeXt/utils/dataset.py` (band order, nearest upsampling, NaN imputation, standardisation). |
| `validate_model.py` | Checks the NumPy port against MADOS ground truth (confusion matrix, optional NMF-seed agreement). |
| `select_patches.py` | Deterministic, coverage-driven selection of representative validation patches. |
| `shap_exact_worker.py` | Exact Shapley values and SHAP interaction values over the 11 bands (all 2^11 = 2048 coalitions per patch). |
| `analyze_and_plot.py` | Aggregation, tables and all figures. |
| `build_report_pdf.py` | Renders `SHAP_Analysis_Report.md` to PDF. |

## Reproduce (run from the `MARIDA_MADOS` folder)

```bash
C=SHAP_Analysis/SHAP_Analysis_Code
W=MariNeXt/marinext/trained_models/1/marinext_1.pth

# 1. validate the NumPy port (120 random test patches; list in Results_and_Reports)
python $C/validate_model.py MADOS $W SHAP_Analysis/Results_and_Reports/model_port_validation_test_subset120_patches.txt val_out 0 120

# 2. select patches (needs the per-patch class counts csv)
python $C/select_patches.py SHAP_Analysis/Results_and_Reports/validation_split_class_pixel_counts.csv selected.csv 26

# 3. exact SHAP for each selected patch (~11 min per patch per CPU core)
python $C/shap_exact_worker.py MADOS $W shap_results Scene_99_50 Scene_96_1 ...

# 4. figures and tables
python $C/analyze_and_plot.py shap_results SHAP_Analysis selected.csv \
       SHAP_Analysis/Results_and_Reports/model_port_validation_confusion_matrix_test_subset120.npy
python $C/build_report_pdf.py SHAP_Analysis/SHAP_Analysis_Report.md SHAP_Analysis/SHAP_Analysis_Report.pdf
```

To explain another trained run, change `W` (e.g. `trained_models/3/marinext_3.pth`).
Nothing in `MariNeXt/` or `MADOS/` is modified by these scripts.
