# U-Net on MARIDA: experiments on Marine Debris precision

The baseline in `../MARIDA` is read only: its code, checkpoints and results are never written to.
Same splits, preprocessing and consolidated classes in every experiment. Thresholds and models are chosen on the
validation split. The test split is not loaded during tuning.

| Order | Folder | Change against the baseline | Status |
|---|---|---|---|
| 1 | `A_threshold_tuning` | Marine Debris label only if p >= T, otherwise the second most probable class | done, seed 0 |
| 2 | `D_hard_negative_mining` | training pixels of Waves, Foam, Ship, Natural Organic Material predicted as Marine Debris count 3x in the loss | done, seed 0 |
| 3 | `C_ce_dice` | cross-entropy + Dice (1:1) | done, seed 0 |
| 4 | `B_focal` | focal loss, gamma 2, same class weights | done, seed 0 |

`comparison/` holds the consolidated validation tables and figures, `common/` the evaluation scripts.
All results are VALIDATION results of one seed. The test split has not been used in these experiments.

## Validation, seed 0
| Configuration | MD precision | MD recall | MD F1 | Macro F1 |
|---|---|---|---|---|
| Baseline | 0.689 | 0.822 | 0.750 | 0.910 |
| A, T 0.60 | 0.773 | 0.772 | 0.773 | 0.916 |
| D | 0.797 | 0.848 | 0.822 | 0.924 |
| D, T 0.50 (threshold re-tuned for D) | 0.841 | 0.829 | 0.835 | 0.925 |
| C | 0.743 | 0.768 | 0.755 | 0.907 |
| B | 0.746 | 0.775 | 0.760 | 0.896 |

D moves many Foam pixels from Marine Debris to Non-Pollutants instead of to Water, see
`val_original_class_vs_prediction.csv` in each result folder.

## Run
```
python A_threshold_tuning/code/threshold_tuning.py
python <experiment>/code/train.py            # --resume 1 continues, --seed N, EXP_OUT=<folder> for another output folder
python common/evaluate_val.py <experiment>
python common/compare_val.py
```
Needs `../MARIDA` (baseline, read only) and `MARIDA_5Class`, or the environment variable `MARIDA_PATH`. With `--factor 1`
the D script reproduced the baseline weights bit for bit after 2 epochs.
