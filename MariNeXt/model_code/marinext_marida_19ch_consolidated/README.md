# 19-channel MariNeXt on MARIDA, 5 consolidated classes

This is the MADOS 19-channel model (`../marinext_indices`) applied to MARIDA: 11 Sentinel-2 bands plus 8 spectral indices. It uses the same 5 consolidated classes as the Random Forest experiment in `Random Forest/MARIDA/consolidated_classes`, with Clouds ignored. All outputs go to `MariNeXt/results_marida_19ch_consolidated_5class/`.

It has the same code as `../marinext_marida_19ch` (11 classes); only `config.py` differs. See `../marinext_marida_19ch/README.md` for the features, normalisation, recipe and file origins.

## Class mapping (identical to the Random Forest experiment)

| Index | Class | Original MARIDA classes |
|---|---|---|
| 0 | Marine Debris | Marine Debris |
| 1 | Algae | Dense Sargassum, Sparse Sargassum |
| 2 | Water | Marine Water, Turbid Water, Shallow Water, Mixed Water, Foam, Waves, Wakes, Cloud Shadows |
| 3 | Sediment-Laden Water | Sediment-Laden Water |
| 4 | Non-Pollutants | Natural Organic Material, Ship |
| – | ignored (not trained or scored) | Clouds |

## Run

```bash
cd MariNeXt/model_code/marinext_marida_19ch_consolidated
python run_pipeline.py                      # run 1 (seed 0), all stages
python run_pipeline.py --runs 1 2 3 4 5     # five runs
```

## Comparison (`99_comparison/comparison_report.md`)

Every model is scored on the same test pixels. The comparison reads the following result files and never changes them:

1. This model.
2. The 11-band MariNeXt on the same 5 classes (`results_marida_consolidated_5class`), if it has been run.
3. The consolidated Random Forest (25 features).
