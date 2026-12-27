# Baseline vs Experiment D, seeds 0, 1, 2 (VALIDATION ONLY)

Seed 0 is the existing pair (`../../MARIDA`, `../D_hard_negative_mining`). `run_seeds.sh` trained seeds 1 and 2 of both with
`../D_hard_negative_mining/code/train.py`: `--factor 1` = baseline (bit-identical to the baseline script at seed 0 after 2 epochs), `--factor 3` = D.
The same seed gives both configurations the same initial weights and patch order. All other settings are the baseline ones.
Thresholds are fixed at the values chosen on the seed 0 validation result: 0.50 for D, 0.60 for the baseline (Experiment A).

| Validation, mean +- SD of 3 seeds | Baseline | Baseline + T 0.60 | D | D + T 0.50 |
|---|---|---|---|---|
| Marine Debris precision | 0.710 +- 0.027 | 0.808 +- 0.030 | 0.772 +- 0.024 | 0.839 +- 0.004 |
| Marine Debris recall | 0.813 +- 0.040 | 0.700 +- 0.112 | 0.832 +- 0.014 | 0.793 +- 0.031 |
| Marine Debris F1 | 0.758 +- 0.029 | 0.746 +- 0.063 | 0.801 +- 0.019 | 0.815 +- 0.017 |
| Non-Pollutants F1 | 0.810 +- 0.034 | 0.803 +- 0.041 | 0.837 +- 0.017 | 0.826 +- 0.020 |
| Macro F1 | 0.904 +- 0.008 | 0.901 +- 0.018 | 0.915 +- 0.008 | 0.917 +- 0.008 |

`summary/`: all runs, mean and SD, paired differences, confusion matrices, per-seed reports. `<config>_seed<N>/`: checkpoints, logs, probabilities.
Run: `bash run_seeds.sh`, then `python code/summarise_seeds.py`.
