# One-time test evaluation, seeds 0, 1, 2

Configurations were frozen on validation before the test split was loaded (`protocol.json`): baseline, D, and D with threshold 0.50.
`code/test_once.py` refuses to run again while `results/` exists. Nothing was tuned on these results.

| Test, mean +- SD | Baseline | D | D + T 0.50 |
|---|---|---|---|
| Marine Debris precision | 0.379 +- 0.063 | 0.396 +- 0.039 | 0.504 +- 0.009 |
| Marine Debris recall | 0.856 +- 0.013 | 0.863 +- 0.065 | 0.818 +- 0.081 |
| Marine Debris F1 | 0.524 +- 0.062 | 0.541 +- 0.030 | 0.623 +- 0.026 |
| Algae F1 | 0.977 +- 0.006 | 0.968 +- 0.016 | 0.967 +- 0.016 |
| Non-Pollutants F1 | 0.790 +- 0.044 | 0.794 +- 0.039 | 0.779 +- 0.047 |
| Macro F1 | 0.855 +- 0.014 | 0.858 +- 0.013 | 0.872 +- 0.007 |

`results/`: all runs, mean and SD, paired differences, confusion matrices, confusions by scene, per-seed reports, probabilities.
