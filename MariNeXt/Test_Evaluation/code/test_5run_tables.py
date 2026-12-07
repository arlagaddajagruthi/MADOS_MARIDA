"""5-run aggregate tables for the MADOS test split.
Usage: python test_5run_tables.py MULTIRUN_OUT_DIR OUT_DIR"""
import sys, os, json
import numpy as np, pandas as pd
sys.argv_backup = list(sys.argv)
IN, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
from importlib import util
spec = util.spec_from_file_location('c', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_multirun_compare.py'))
src = open(spec.origin).read()
PAPER_ROWS = eval(src[src.index('PAPER_ROWS = np.array(') + len('PAPER_ROWS = np.array('):src.index('])\nPAPER =') + 1])
PAPER_ROWS = np.array(PAPER_ROWS)
K = 15
ABBR = ['MD', 'DenS', 'SpFA', 'NatM', 'Ship', 'Oil', 'MWater', 'SLWater', 'Foam', 'TWater', 'SWater', 'Waves', 'OilPlat', 'Jellyfish', 'Sea snot']
runs = [f'run_{k}' for k in range(1, 6)]
cms = {r: pd.read_csv(os.path.join(IN, f'confusion_matrix_counts_{r}.csv'), index_col=0).values for r in runs}


def met(cm):
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    p = tp / np.maximum(tp + fp, 1); r = tp / np.maximum(tp + fn, 1)
    f = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0); i = tp / np.maximum(tp + fp + fn, 1)
    return p, r, f, i, tp.sum() / cm.sum()


per = {r: met(cms[r]) for r in runs}
rowp = {r: 100 * cms[r] / cms[r].sum(1, keepdims=True) for r in runs}
mean_rowp = np.mean([rowp[r] for r in runs], 0)
pooled = sum(cms[r] for r in runs)
pooled_rowp = 100 * pooled / pooled.sum(1, keepdims=True)
print('mean |diff| vs paper  mean-of-runs matrix: %.3f   pooled matrix: %.3f' %
      (np.abs(mean_rowp - PAPER_ROWS).mean(), np.abs(pooled_rowp - PAPER_ROWS).mean()))
P = np.mean([per[r][0] for r in runs], 0) * 100
R = np.mean([per[r][1] for r in runs], 0) * 100
F = np.mean([per[r][2] for r in runs], 0) * 100
I = np.mean([per[r][3] for r in runs], 0) * 100
mf1 = np.array([per[r][2].mean() for r in runs]) * 100
miou = np.array([per[r][3].mean() for r in runs]) * 100
oa = np.array([per[r][4] for r in runs]) * 100
gt = cms['run_1'].sum(1)
lines = ['| GT \\ Pred | ' + ' | '.join(ABBR) + ' | # of pixels (test set) | Recall (%) |', '|' + '---|' * 18]
for i in range(K):
    cells = [f'{mean_rowp[i, j]:.1f}' for j in range(K)]
    cells[i] = f'**{cells[i]}**'
    lines.append(f'| **{ABBR[i]}** | ' + ' | '.join(cells) + f' | {gt[i]:,} | {R[i]:.1f} |')
lines.append('| **IoU (%)** | ' + ' | '.join(f'{v:.1f}' for v in I) + f' | | **mIoU: {miou.mean():.1f}** |')
lines.append('| **Precision (%)** | ' + ' | '.join(f'{v:.1f}' for v in P) + f' | | **OA: {oa.mean():.1f}** |')
lines.append('| **F1-score (%)** | ' + ' | '.join(f'{v:.1f}' for v in F) + f' | | **Macro F1: {mf1.mean():.1f}** |')
t2 = '\n'.join(lines)
t1 = ('| Model | F1-score (Macro, %) | mIoU (%) | OA (%) |\n|---|---|---|---|\n' +
      ''.join(f'| Run {k} | {mf1[k-1]:.1f} | {miou[k-1]:.1f} | {oa[k-1]:.1f} |\n' for k in range(1, 6)) +
      f'| **Mean ± std (5 runs)** | **{mf1.mean():.1f} ± {mf1.std(ddof=1):.1f}** | **{miou.mean():.1f} ± {miou.std(ddof=1):.1f}** | **{oa.mean():.1f} ± {oa.std(ddof=1):.1f}** |\n'
      '| Paper (MariNeXt) | 76.0 | 64.3 | 89.1 |\n')
open(os.path.join(OUT, 'table1_5runs.md'), 'w').write(t1)
open(os.path.join(OUT, 'table2_5run_mean.md'), 'w').write(t2)
pd.DataFrame(mean_rowp, index=ABBR, columns=ABBR).round(2).to_csv(os.path.join(OUT, 'confusion_matrix_row_percent_5run_mean.csv'))
pd.DataFrame(pooled, index=ABBR, columns=ABBR).to_csv(os.path.join(OUT, 'confusion_matrix_counts_5runs_pooled.csv'))
pd.DataFrame({'class': ABBR, 'gt_pixels': gt, 'recall_mean': R, 'precision_mean': P, 'f1_mean': F, 'iou_mean': I,
              **{f'recall_{r}': per[r][1] * 100 for r in runs}, **{f'iou_{r}': per[r][3] * 100 for r in runs},
              **{f'f1_{r}': per[r][2] * 100 for r in runs}}).round(2).to_csv(os.path.join(OUT, 'classwise_metrics_5runs.csv'), index=False)
diff = mean_rowp - PAPER_ROWS
print('max |diff| diagonal vs paper: %.2f (class %s)' % (np.abs(np.diag(diff)).max(), ABBR[np.abs(np.diag(diff)).argmax()]))
print('diag diffs', np.round(np.diag(diff), 1))
print(t1); print(t2)
