# MariNeXt – all 5 trained runs on the MADOS test split

Same protocol as the run-1 evaluation in the parent folder (`evaluation.py` defaults: 8× TTA, majority vote,
annotated pixels only; 728 test patches, 361,147 annotated pixels, all 15 classes present).

- `table1_5runs.md` – macro F1 / mIoU / OA per run, mean ± std (sample std, n = 5) and the paper's values.
- `table2_5run_mean.md` – confusion matrix averaged over the 5 runs (row %), with class-wise recall, IoU,
  precision and F1 averaged over runs. It reproduces the published MariNeXt table: the cells differ from the paper by
  0.09 percentage points on average, and no diagonal value differs by more than 0.5. The paper's numbers therefore
  correspond to the average over the 5 runs.
- `confusion_matrix_counts_run_k.csv` – pixel-count confusion matrix of each run (rows = ground truth).
- `confusion_matrix_counts_5runs_pooled.csv` – the 5 count matrices summed.
- `confusion_matrix_counts_ensemble.csv` – 5-run majority-vote ensemble (extra; not what the paper reports).
- `classwise_metrics_5runs.csv`, `all_runs_metrics.csv`, `multirun_summary.json` – numbers behind the tables.
