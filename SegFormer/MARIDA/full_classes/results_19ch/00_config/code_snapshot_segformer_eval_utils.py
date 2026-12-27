# -*- coding: utf-8 -*-
'''
eval_utils.py - metrics, confusion matrices (counts, row- and column-normalised) and heatmaps
for the consolidated-class experiments. The confusion matrix is always built with the full list of
consolidated class ids, so it is K x K even if a class is missing from a split.
Copied unchanged from Random Forest/MADOS/consolidated_classes/evaluation/eval_utils.py (via MariNeXt), so the SegFormer
results are written in exactly the same files and formats as the Random Forest ones.
'''
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,  # noqa: E402
                             cohen_kappa_score, accuracy_score, classification_report)


def compute_metrics(y_true, y_pred, ids, names):
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=ids, zero_division=0)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    iou = np.divide(tp, tp + fp + fn, out=np.zeros_like(tp), where=(tp + fp + fn) > 0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=ids, average='macro', zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(y_true, y_pred, labels=ids, average='weighted', zero_division=0)
    overall = {'n_pixels': int(len(y_true)),
               'overall_accuracy': float(accuracy_score(y_true, y_pred)),
               'macro_precision': float(mp), 'macro_recall': float(mr), 'macro_f1': float(mf),
               'weighted_precision': float(wp), 'weighted_recall': float(wr), 'weighted_f1': float(wf),
               'mean_iou': float(iou.mean()), 'weighted_iou': float((iou * s).sum() / s.sum()),
               'cohen_kappa': float(cohen_kappa_score(y_true, y_pred, labels=ids)),
               'classes_without_support': [n for n, k in zip(names, s) if k == 0]}
    per_class = pd.DataFrame({'class_id': ids, 'class_name': names, 'precision': p, 'recall': r,
                              'f1': f, 'iou': iou, 'support_true': s, 'predicted': cm.sum(0)})
    return overall, per_class, cm


def normalise(cm):
    cm = cm.astype(float)
    row = np.divide(cm, cm.sum(1, keepdims=True), out=np.zeros_like(cm), where=cm.sum(1, keepdims=True) > 0) * 100
    col = np.divide(cm, cm.sum(0, keepdims=True), out=np.zeros_like(cm), where=cm.sum(0, keepdims=True) > 0) * 100
    return row, col


def plot_cm(mat, names, title, path, kind):
    n = len(names)
    fig, ax = plt.subplots(figsize=(1.45 * n + 3, 1.25 * n + 2.2))
    if kind == 'counts':
        im = ax.imshow(np.maximum(mat, 1), cmap='Blues', norm=LogNorm(vmin=1, vmax=max(mat.max(), 10)))
        cbar_label = 'Pixels (log scale)'
        txt = [[f'{int(v):,}' for v in r] for r in mat]
        hi = lambda v: v > np.sqrt(max(mat.max(), 10))  # noqa: E731
    else:
        im = ax.imshow(mat, cmap='Blues', vmin=0, vmax=100)
        cbar_label = '% of true class (row)' if kind == 'row' else '% of predicted class (column)'
        txt = [[f'{v:.1f}' for v in r] for r in mat]
        hi = lambda v: v > 55  # noqa: E731
    for i in range(n):
        for j in range(n):
            ax.text(j, i, txt[i][j], ha='center', va='center', fontsize=9,
                    color='white' if hi(mat[i, j]) else 'black')
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=35, ha='right'); ax.set_yticklabels(names)
    ax.set_xlabel('Predicted class'); ax.set_ylabel('True class'); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def save_evaluation(y_true, y_pred, ids, names, split, cm_dir, metrics_dir, title, prefix='', plots=True):
    '''Writes CSV/JSON/TXT metrics and confusion matrices (+ 300 dpi heatmaps). Returns (overall, per_class, cm).'''
    os.makedirs(cm_dir, exist_ok=True); os.makedirs(metrics_dir, exist_ok=True)
    overall, per_class, cm = compute_metrics(y_true, y_pred, ids, names)
    row, col = normalise(cm)
    tag = f'{prefix}{split}'
    idx = [f'{i} {n}' for i, n in zip(ids, names)]
    pd.DataFrame(cm, index=idx, columns=idx).to_csv(os.path.join(cm_dir, f'{tag}_confusion_matrix_counts.csv'))
    pd.DataFrame(row, index=idx, columns=idx).round(4).to_csv(os.path.join(cm_dir, f'{tag}_confusion_matrix_row_normalized_pct.csv'))
    pd.DataFrame(col, index=idx, columns=idx).round(4).to_csv(os.path.join(cm_dir, f'{tag}_confusion_matrix_col_normalized_pct.csv'))
    if plots:
        plot_cm(cm, names, f'{title} - counts', os.path.join(cm_dir, f'{tag}_confusion_matrix_counts.png'), 'counts')
        plot_cm(row, names, f'{title} - row-normalised (recall)', os.path.join(cm_dir, f'{tag}_confusion_matrix_row_normalized.png'), 'row')
        plot_cm(col, names, f'{title} - column-normalised (precision)', os.path.join(cm_dir, f'{tag}_confusion_matrix_col_normalized.png'), 'col')
    per_class.to_csv(os.path.join(metrics_dir, f'{tag}_per_class_metrics.csv'), index=False)
    import json
    with open(os.path.join(metrics_dir, f'{tag}_overall_metrics.json'), 'w') as f:
        json.dump(overall, f, indent=2)
    with open(os.path.join(metrics_dir, f'{tag}_classification_report.txt'), 'w') as f:
        f.write(f'{title}\n\n')
        f.write(classification_report(y_true, y_pred, labels=ids, target_names=names, digits=4, zero_division=0))
        f.write('\nPer-class metrics incl. IoU:\n' + per_class.to_string(index=False, float_format='%.4f') + '\n\n')
        for k, v in overall.items():
            f.write(f'{k:22s}: {v}\n')
        f.write('\nConfusion matrix (rows = true, columns = predicted):\n')
        f.write(pd.DataFrame(cm, index=idx, columns=idx).to_string() + '\n')
    return overall, per_class, cm


def plot_per_class(per_class, title, path):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(per_class)); w = 0.2
    for i, m in enumerate(['precision', 'recall', 'f1', 'iou']):
        ax.bar(x + (i - 1.5) * w, per_class[m], w, label=m.upper() if m == 'iou' else m.capitalize())
    ax.set_xticks(x); ax.set_xticklabels(per_class['class_name'], rotation=20, ha='right')
    ax.set_ylim(0, 1.05); ax.set_ylabel('Score'); ax.set_title(title); ax.legend(ncol=4, loc='lower right')
    ax.grid(axis='y', alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)
