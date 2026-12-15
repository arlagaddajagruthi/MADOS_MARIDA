# MariNeXt on the consolidated MADOS classes (6 classes)

The 19-channel MariNeXt (11 Sentinel-2 bands + 8 spectral indices, `../marinext_indices`) trained and evaluated on
the same 6 consolidated classes as the Random Forest experiment in
`Random Forest/MADOS/consolidated_classes`. All outputs go to `MariNeXt/results_consolidated_19ch/`.

## Class mapping (identical to the Random Forest experiment)

| Index | Consolidated class | Original MADOS classes |
|---|---|---|
| 0 | Marine Debris | Marine Debris |
| 1 | Oil Spill | Oil Spill |
| 2 | Algae | Dense Sargassum, Sparse Floating Algae |
| 3 | Water | Marine Water, Turbid Water, Shallow Water, Foam, Waves & Wakes |
| 4 | Sediment-Laden Water | Sediment-Laden Water |
| 5 | Non-Pollutants | Natural Organic Material, Ship, Oil Platform, Jellyfish, Sea snot |

(The Random Forest numbers the classes 1–6; MariNeXt uses the output index 0–5, and −1 marks unannotated pixels.)

## What changes compared with the 19-channel pipeline

Only the classes change:

- the classifier has 6 outputs instead of 15;
- the labels are mapped 15 → 6;
- the loss weights use the same rule, 1 / ln(1.03 + p). Here p is the original MariNeXt pixel distribution summed over the merged classes (`class_distribution/loss_class_weights.csv`).

Everything else is imported unchanged from `../marinext_indices`:

- the features and normalisation;
- the augmentation, VSCP, EMA and optimiser schedule;
- checkpoint selection (best validation macro F1 of the EMA model);
- the 8× TTA test;
- the metric definitions.

Nothing in `../marinext_indices` is modified.

## Files

| File | Purpose / origin |
|---|---|
| `config.py` | Re-exports `../marinext_indices/config.py` and replaces the classes. `ORIGINAL_CLASSES`, `CONSOLIDATED_CLASSES` and `MAPPING` are copied from the RF `configuration/config.py`. |
| `class_mapping.py` | Adapted from the RF `class_mapping.py`. It runs the same validation checks and writes the same report files, and it also writes the 6-class label cubes. |
| `eval_utils.py` | Copied unchanged from the RF `evaluation/eval_utils.py`. The `rf_format/` folders are written in exactly the RF file format. |
| `visualize.py` | The 19-channel figures with 6 class colours. |
| `run_pipeline.py` | Stages `labels model_summary train test compare`. |

## Run

This needs the cache of the 19-channel pipeline, from its `prepare features` stages. The 19 GB feature cubes are read
in place. Only the label cubes (~160 MB) are written, to `<cache>/consolidated_6class/`.

```bash
cd MariNeXt/model_code/marinext_consolidated
python run_pipeline.py --cache C:/PROJECT/cache_19ch --out ../../results_consolidated_19ch --runs 1
```

- `--runs 1 2 3 4 5` adds more runs: run k uses seed k − 1, as in the 19-channel pipeline.
- Training resumes from `run_k/checkpoints/resume_checkpoint.pth` if it is interrupted.
- One run takes about 7.5 h on an RTX 2050.

## Output (`results_consolidated_19ch/`)

```
00_config/              pipeline config + code snapshot
class_distribution/     class_mapping.csv, original/consolidated_class_counts.csv, mapping_validation.json,
                        loss_class_weights.csv, class_distribution_report.md, consolidated_class_distribution.png
03_model_architecture/  model_summary.json, parameter_counts.csv, architecture.txt
run_k/                  same layout as results_19ch_indices/run_k/, plus
                        test_evaluation/best_val_ema/rf_format/ and validation/final_val_evaluation/rf_format/
                        ({confusion_matrices,metrics}/ exactly as Random Forest results_consolidated/)
99_comparison/          comparison_report.md, model_comparison_{overall,classwise}_test.csv, class-wise F1/IoU figures,
                        confusion_matrices/ + metrics/ (RF format, runs pooled), reference confusion matrices
MODEL_FOR_SHAP.json     checkpoint + feature / normalisation info of the best run (num_classes = 6)
```

## Comparison (`99_comparison/comparison_report.md`)

Every model is scored on the same 361,147 annotated MADOS test pixels and the same 6 classes:

1. MariNeXt 19ch trained on the 6 classes (this experiment).
2. MariNeXt 19ch trained on 15 classes (`results_19ch_indices`), with its predictions and labels merged to the 6 classes by summing the confusion-matrix blocks. This is reported both as the mean of 5 runs and for run_1, which has the same seed.
3. The published 11-band MariNeXt (`Test_Evaluation/five_runs`), merged the same way.
4. The consolidated Random Forest, with 25 features, trained on 6 classes.
