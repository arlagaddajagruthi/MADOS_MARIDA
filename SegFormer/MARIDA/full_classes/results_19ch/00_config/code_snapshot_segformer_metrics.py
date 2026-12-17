"""
Copied unchanged from MariNeXt/model_code/marinext_marida_19ch/metrics.py.

Metrics computed from a K x K confusion matrix (rows = ground truth, columns = prediction),
annotated pixels only. Conventions are the same as Test_Evaluation (and sklearn, used by the
original ../utils/metrics.py):
  * a class with no ground-truth pixels and no predictions is left out of the macro averages;
  * a class with no ground-truth pixels but some predictions gets precision 0, F1 0, IoU 0 and counts
    as recall 0 in the macro recall (its per-class recall is reported as undefined);
  * a class with ground-truth pixels that is never predicted gets precision 0 and F1 0;
  * all divisions are guarded (0/0 -> NaN, excluded from means).
"""
import numpy as np
import pandas as pd
from config import CLASSES, CLASS_ABBR, NUM_CLASSES


def confusion(y_true, y_pred, k=NUM_CLASSES):
    return np.bincount(y_true.astype(np.int64) * k + y_pred.astype(np.int64), minlength=k * k).reshape(k, k)


def _safe(a, b):
    return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def metrics_from_cm(cm):
    cm = np.asarray(cm, np.float64)
    tp = np.diag(cm); gt = cm.sum(1); pr = cm.sum(0); fp = pr - tp; fn = gt - tp; n = cm.sum()
    prec = _safe(tp, pr); rec = _safe(tp, gt)
    f1 = np.where(np.isnan(prec) | np.isnan(rec), np.nan, _safe(2 * prec * rec, prec + rec))
    f1 = np.where(~np.isnan(prec) & ~np.isnan(rec) & (prec + rec == 0), 0.0, f1)
    iou = _safe(tp, tp + fp + fn)
    nogt_pred = (gt == 0) & (pr > 0)                       # sklearn behaviour: label is in y_pred only
    prec = np.where(nogt_pred, 0.0, prec); f1 = np.where(nogt_pred, 0.0, f1)
    gt_nopred = (gt > 0) & (pr == 0)                       # never predicted: precision 0 (sklearn zero_division=0), F1 0
    prec = np.where(gt_nopred, 0.0, prec); f1 = np.where(gt_nopred, 0.0, f1)
    used = (gt > 0) | (pr > 0)
    w = gt / max(n, 1)
    oa = tp.sum() / max(n, 1)
    pe = (gt * pr).sum() / max(n, 1) ** 2
    return dict(
        oa=oa, kappa=(oa - pe) / (1 - pe) if pe < 1 else np.nan,
        macro_precision=np.nanmean(np.where(used, np.nan_to_num(prec), np.nan)),
        macro_recall=np.nanmean(np.where(used, np.nan_to_num(rec), np.nan)),
        macro_f1=np.nanmean(np.where(used, f1, np.nan)),
        miou=np.nanmean(np.where(used, iou, np.nan)),
        micro_precision=oa, micro_recall=oa, micro_f1=oa,
        weighted_precision=np.nansum(w * np.nan_to_num(prec)), weighted_recall=np.nansum(w * np.nan_to_num(rec)),
        weighted_f1=np.nansum(w * np.nan_to_num(f1)),
        n_pixels=int(n), n_classes_present=int((gt > 0).sum()),
        per_class=dict(gt_pixels=gt.astype(int), predicted_pixels=pr.astype(int), tp=tp.astype(int),
                       fp=fp.astype(int), fn=fn.astype(int), precision=prec, recall=rec, f1=f1, iou=iou,
                       support_fraction=w))


def overall_row(m):
    return {k: m[k] for k in ['oa', 'macro_precision', 'macro_recall', 'macro_f1', 'miou', 'kappa',
                              'weighted_precision', 'weighted_recall', 'weighted_f1', 'micro_f1',
                              'n_pixels', 'n_classes_present']}


def per_class_df(m):
    pc = m['per_class']
    df = pd.DataFrame({'class': CLASSES, 'abbr': CLASS_ABBR, **{k: pc[k] for k in
                       ['gt_pixels', 'predicted_pixels', 'tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'iou',
                        'support_fraction']}})
    tn = m['n_pixels'] - df.tp - df.fp - df.fn
    df.insert(7, 'tn', tn.astype(int))
    df['accuracy_one_vs_rest'] = (df.tp + tn) / max(m['n_pixels'], 1)
    return df


def _p(v):
    return '–' if v is None or np.isnan(v) else f'{100 * v:.1f}'


def table1_md(rows):
    """rows: list of (label, metrics dict)."""
    out = ['| Model | Macro F1 (%) | mIoU (%) | OA (%) | Macro precision (%) | Macro recall (%) | Kappa |',
           '|---|---|---|---|---|---|---|']
    for lab, m in rows:
        out.append(f'| {lab} | {_p(m["macro_f1"])} | {_p(m["miou"])} | {_p(m["oa"])} | {_p(m["macro_precision"])} | '
                   f'{_p(m["macro_recall"])} | {m["kappa"]:.3f} |')
    return '\n'.join(out)


def table2_md(cm, m):
    cm = np.asarray(cm); pc = m['per_class']
    rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    lines = ['| GT \\ Pred | ' + ' | '.join(CLASS_ABBR) + ' | Total pixels | Recall (%) |', '|' + '---|' * (NUM_CLASSES + 3)]
    for i in range(NUM_CLASSES):
        cells = [f'{100 * rown[i, j]:.1f}' if cm[i].sum() else '–' for j in range(NUM_CLASSES)]
        if cm[i].sum():
            cells[i] = f'**{cells[i]}**'
        lines.append(f'| **{CLASS_ABBR[i]}** | ' + ' | '.join(cells) + f' | {int(pc["gt_pixels"][i]):,} | {_p(pc["recall"][i])} |')
    lines.append('| **IoU (%)** | ' + ' | '.join(_p(v) for v in pc['iou']) + f' | | **mIoU: {_p(m["miou"])}** |')
    lines.append('| **Precision (%)** | ' + ' | '.join(_p(v) for v in pc['precision']) + f' | | **OA: {_p(m["oa"])}** |')
    lines.append('| **F1-score (%)** | ' + ' | '.join(_p(v) for v in pc['f1']) + f' | | **Macro F1: {_p(m["macro_f1"])}** |')
    return '\n'.join(lines)


def cm_frames(cm):
    cm = np.asarray(cm)
    counts = pd.DataFrame(cm, index=CLASSES, columns=CLASSES)
    counts.index.name = 'ground_truth \\ predicted'
    rowp = pd.DataFrame(100 * cm / np.maximum(cm.sum(1, keepdims=True), 1), index=CLASSES, columns=CLASSES).round(3)
    colp = pd.DataFrame(100 * cm / np.maximum(cm.sum(0, keepdims=True), 1), index=CLASSES, columns=CLASSES).round(3)
    return counts, rowp, colp
