# MariNeXt on MARIDA, 5 consolidated classes

This folder trains MariNeXt on the 11 Sentinel-2 bands of MARIDA, using the same 5 consolidated classes as the Random Forest experiment in `Random Forest/MARIDA/consolidated_classes`. Clouds are ignored. All outputs go to `MariNeXt/results_marida_consolidated_5class/`.

The 11-class variant is the folder `../marinext_marida`. It has the same code and only its `config.py` differs. See `../marinext_marida/README.md` for the data processing, the recipe and the file origins.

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
cd MariNeXt/model_code/marinext_marida_consolidated
python run_pipeline.py                      # run 1 (seed 0), all stages
python run_pipeline.py --runs 1 2 3 4 5     # five runs
```

The comparison is in `99_comparison/comparison_report.md`. It compares MariNeXt with the consolidated Random Forest, reading `results_consolidated/confusion_matrices/test_confusion_matrix_counts.csv`, on the same test pixels.
