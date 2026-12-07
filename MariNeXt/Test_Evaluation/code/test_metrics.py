"""
Aggregate per-patch confusion matrices from test_eval_worker.py and produce Table 1 / Table 2.
Usage: python test_metrics.py RESULTS_DIR TEST_LIST OUT_DIR
"""
import sys, os, glob, json
import numpy as np
import pandas as pd

RES, LIST, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
K = 15
ABBR = ['MD', 'DenS', 'SpFA', 'NatM', 'Ship', 'Oil', 'MWater', 'SLWater', 'Foam', 'TWater',
        'SWater', 'Waves', 'OilPlat', 'Jellyfish', 'Sea snot']
NAMES = ['Marine Debris', 'Dense Sargassum', 'Sparse Floating Algae', 'Natural Organic Material',
         'Ship', 'Oil Spill', 'Marine Water', 'Sediment-Laden Water', 'Foam', 'Turbid Water',
         'Shallow Water', 'Waves & Wakes', 'Oil Platform', 'Jellyfish', 'Sea snot']

names = [l.strip() for l in open(LIST) if l.strip()]
files = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(RES, '*.npz'))}
missing = [n for n in names if n not in files]
assert not missing, f'missing predictions for {len(missing)} patches: {missing[:5]}'
assert len(names) == len(set(names))


def load(key):
    cm = np.zeros((K, K), np.int64); ann = 0; tot = 0
    for n in names:
        d = np.load(files[n])
        cm += d[key]; ann += int(d['n_annotated']); tot += int(d['n_pixels'])
    assert cm.sum() == ann
    return cm, ann, tot


def metrics(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    gt = cm.sum(1)
    safe = lambda a, b: np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)
    prec = safe(tp, tp + fp)
    rec = safe(tp, tp + fn)
    f1 = np.where(np.isnan(prec) | np.isnan(rec), np.nan,
                  np.where((prec + rec) > 0, 2 * prec * rec / np.where(prec + rec > 0, prec + rec, 1), 0.0))
    iou = safe(tp, tp + fp + fn)
    # classes with no GT pixels but some predictions: recall undefined, precision = 0 -> F1 = 0, IoU = 0
    nogt_pred = (gt == 0) & (fp > 0)
    f1 = np.where(nogt_pred, 0.0, f1)
    oa = tp.sum() / cm.sum()
    return dict(tp=tp, fp=fp, fn=fn, gt=gt, prec=prec, rec=rec, f1=f1, iou=iou, oa=oa,
                miou=np.nanmean(iou), mf1=np.nanmean(f1), n_present=int((gt > 0).sum()),
                miou_zero=np.nan_to_num(iou).mean(), mf1_zero=np.nan_to_num(f1).mean())


def p1(v):
    return '–' if np.isnan(v) else f'{100 * v:.1f}'


def table2(cm, m):
    rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    hdr = '| GT \\ Pred | ' + ' | '.join(ABBR) + ' | Total pixels | Recall (%) |'
    sep = '|' + '---|' * (K + 3)
    lines = [hdr, sep]
    for i in range(K):
        cells = [f'{100 * rown[i, j]:.1f}' if cm[i].sum() else '–' for j in range(K)]
        if cm[i].sum():
            cells[i] = f'**{cells[i]}**'
        lines.append(f'| **{ABBR[i]}** | ' + ' | '.join(cells) + f' | {int(m["gt"][i]):,} | {p1(m["rec"][i])} |')
    lines.append('| **IoU (%)** | ' + ' | '.join(p1(v) for v in m['iou']) + f' | | **mIoU: {100 * m["miou"]:.1f}** |')
    lines.append('| **Precision (%)** | ' + ' | '.join(p1(v) for v in m['prec']) + f' | | **OA: {100 * m["oa"]:.1f}** |')
    lines.append('| **F1-score (%)** | ' + ' | '.join(p1(v) for v in m['f1']) + f' | | **Macro F1: {100 * m["mf1"]:.1f}** |')
    return '\n'.join(lines), rown


out = {}
for key, label in [('cm_tta', 'tta'), ('cm_single', 'single')]:
    cm, ann, tot = load(key)
    m = metrics(cm)
    t2, rown = table2(cm, m)
    out[label] = (cm, m, t2, rown, ann, tot)
    pd.DataFrame(cm, index=NAMES, columns=NAMES).to_csv(os.path.join(OUT, f'confusion_matrix_counts_{label}.csv'))
    pd.DataFrame(100 * rown, index=NAMES, columns=NAMES).round(2).to_csv(os.path.join(OUT, f'confusion_matrix_row_percent_{label}.csv'))
    pd.DataFrame({'class': NAMES, 'abbr': ABBR, 'gt_pixels': m['gt'].astype(int), 'TP': m['tp'].astype(int),
                  'FP': m['fp'].astype(int), 'FN': m['fn'].astype(int), 'precision_pct': 100 * m['prec'],
                  'recall_pct': 100 * m['rec'], 'f1_pct': 100 * m['f1'], 'iou_pct': 100 * m['iou']}).round(2).to_csv(
        os.path.join(OUT, f'classwise_metrics_{label}.csv'), index=False)

cm, m, t2, rown, ann, tot = out['tta']
checks = dict(
    test_patches=len(names), total_pixels_in_patches=tot, annotated_test_pixels=ann,
    classes_with_gt_pixels=m['n_present'], classes_absent=[NAMES[i] for i in range(K) if m['gt'][i] == 0],
    max_row_sum_deviation_pct=float(np.max(np.abs(100 * rown[m['gt'] > 0].sum(1) - 100))),
    oa_check=float(np.trace(cm) / cm.sum()), cm_total_equals_annotated=bool(cm.sum() == ann),
    tp_plus_fn_equals_gt=bool(np.all(m['tp'] + m['fn'] == m['gt'])),
    macro_f1_all15_absent_as_zero=float(100 * m['mf1_zero']), miou_all15_absent_as_zero=float(100 * m['miou_zero']))
sm = out['single'][1]
summary = dict(tta=dict(macro_f1=100 * m['mf1'], miou=100 * m['miou'], oa=100 * m['oa']),
               single_pass=dict(macro_f1=100 * sm['mf1'], miou=100 * sm['miou'], oa=100 * sm['oa']), checks=checks)
json.dump(summary, open(os.path.join(OUT, 'test_evaluation_summary.json'), 'w'), indent=2, default=float)
open(os.path.join(OUT, 'table2_tta.md'), 'w').write(t2)
open(os.path.join(OUT, 'table2_single_pass.md'), 'w').write(out['single'][2])
print(json.dumps(summary, indent=2, default=float))
print(t2)
