# SHAP_Analysis: MariNeXt (run 1) on the MADOS validation split

Start with **`Results_and_Reports/SHAP_Analysis_Report.pdf`** (or `.md`). It answers the six research
questions with figures and explains the method, validation and limitations.

| Folder | What is inside |
|---|---|
| `Global_Feature_Importance/` | Overall ranking of the 11 Sentinel-2 bands (with 95% CIs), spectral importance profile, rank stability |
| `Class_Wise_Analysis/` | Which bands drive each of the 15 classes; contrastive SHAP for confused class pairs; region-level SHAP |
| `Summary_Plots/` | SHAP beeswarm plots: all classes, and one per class |
| `Dependence_Plots/` | SHAP value vs band reflectance, coloured by the strongest interacting band |
| `Individual_Predictions/` | Waterfall, force and decision plots, plus spatial SHAP maps for selected pixels and patches |
| `Feature_Interactions/` | SHAP interaction values: global and per class, synergy vs redundancy |
| `Results_and_Reports/` | Report, numerical SHAP values (CSV/NPZ), validation checks, selected patches |
| `SHAP_Analysis_Code/` | All scripts used (with a README describing how to reproduce the analysis) |

Method in one line: **exact** Shapley values and SHAP interaction values over the 11 input bands, computed
by evaluating the trained MariNeXt on all 2,048 band coalitions for each of 26 representative validation
patches (6,048 annotated pixels, all 15 classes). Every figure is saved as a 300-dpi PNG.
The original model, dataset and scripts were not modified.
