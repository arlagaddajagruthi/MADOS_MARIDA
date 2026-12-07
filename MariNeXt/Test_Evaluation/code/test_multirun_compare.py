"""
Compare the 5 MariNeXt runs (and their majority-vote ensemble) on the MADOS test split, and measure
how closely each reproduces the confusion matrix published in the MADOS paper (values supplied by the user).
Usage: python test_multirun_compare.py MULTIRUN_DIR TEST_LIST OUT_DIR
"""
import os, sys, json, glob
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MR, LIST, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
K = 15
ABBR = ['MD', 'DenS', 'SpFA', 'NatM', 'Ship', 'Oil', 'MWater', 'SLWater', 'Foam', 'TWater',
        'SWater', 'Waves', 'OilPlat', 'Jellyfish', 'Sea snot']
names = [l.strip() for l in open(LIST) if l.strip()]

# Paper values (MADOS paper, MariNeXt), as provided by the user: row-% matrix, IoU, precision, F1
PAPER_ROWS = np.array([
    [70.4, 0.0, 2.1, 0.0, 11.1, 0.1, 12.7, 0.0, 0.0, 0.0, 0.0, 3.1, 0.4, 0.0, 0.0],
    [0.5, 70.0, 28.2, 1.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [1.2, 1.3, 90.4, 0.2, 0.0, 0.0, 6.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [22.7, 0.0, 5.3, 46.1, 17.6, 0.1, 5.7, 0.0, 0.0, 0.2, 0.0, 2.3, 0.0, 0.0, 0.0],
    [3.1, 0.0, 0.0, 0.0, 52.7, 2.1, 0.3, 0.2, 0.0, 0.4, 0.0, 1.6, 39.3, 0.3, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 70.6, 28.3, 0.0, 0.0, 0.1, 0.2, 0.7, 0.0, 0.0, 0.0],
    [0.1, 0.0, 0.0, 0.0, 0.0, 2.6, 95.7, 0.0, 0.0, 1.1, 0.2, 0.4, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 99.3, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.5, 0.0, 0.0, 0.0, 4.9, 0.1, 0.3, 0.0, 80.6, 1.1, 0.0, 7.4, 0.0, 0.0, 5.2],
    [0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 1.5, 0.1, 0.0, 89.8, 7.6, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 26.1, 0.0, 0.0, 12.4, 61.2, 0.3, 0.0, 0.0, 0.0],
    [2.9, 0.0, 0.0, 0.0, 2.2, 17.3, 41.7, 0.0, 0.1, 1.2, 6.1, 28.4, 0.1, 0.0, 0.0],
    [0.1, 0.0, 0.0, 0.0, 3.5, 1.1, 0.3, 0.0, 0.0, 0.0, 0.0, 0.5, 94.6, 0.0, 0.0],
    [1.1, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 13.1, 0.0, 84.4, 0.0],
    [22.4, 0.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 69.6]])
PAPER = dict(macro_f1=76.0, miou=64.3, oa=89.1)


def metrics(cm):
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    prec = tp / np.maximum(tp + fp, 1); rec = tp / np.maximum(tp + fn, 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    iou = tp / np.maximum(tp + fp + fn, 1)
    return dict(prec=prec, rec=rec, f1=f1, iou=iou, oa=tp.sum() / cm.sum(), mf1=f1.mean(), miou=iou.mean())


runs = sorted(d for d in os.listdir(MR) if d.startswith('run_'))
cms, preds, labels = {}, {}, None
for r in runs:
    cm = np.zeros((K, K), np.int64); P = []; L = []
    for n in names:
        d = np.load(os.path.join(MR, r, f'{n}.npz'))
        cm += d['cm_tta']; P.append(d['pred_tta_annotated']); L.append(d['label_annotated'])
    cms[r] = cm; preds[r] = np.concatenate(P)
    lab = np.concatenate(L)
    assert labels is None or np.array_equal(labels, lab)
    labels = lab

# ensemble: pixel-wise majority vote over the runs' TTA predictions (ties -> smallest class index)
allp = np.stack([preds[r] for r in runs])
votes = np.stack([(allp == c).sum(0) for c in range(K)])
ens = votes.argmax(0)
cms['ensemble'] = np.bincount(labels.astype(np.int64) * K + ens, minlength=K * K).reshape(K, K)

rows = []
for key, cm in cms.items():
    m = metrics(cm)
    rowp = 100 * cm / cm.sum(1, keepdims=True)
    rows.append(dict(model=key, macro_f1=100 * m['mf1'], miou=100 * m['miou'], oa=100 * m['oa'],
                     mean_abs_diff_vs_paper_matrix_pct=float(np.abs(rowp - PAPER_ROWS).mean()),
                     mean_abs_diff_vs_paper_recall_pct=float(np.abs(np.diag(rowp) - np.diag(PAPER_ROWS)).mean()),
                     **{f'recall_{a}': 100 * m['rec'][i] for i, a in enumerate(ABBR)},
                     **{f'iou_{a}': 100 * m['iou'][i] for i, a in enumerate(ABBR)},
                     **{f'f1_{a}': 100 * m['f1'][i] for i, a in enumerate(ABBR)}))
    pd.DataFrame(cm, index=ABBR, columns=ABBR).to_csv(os.path.join(OUT, f'confusion_matrix_counts_{key}.csv'))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, 'all_runs_metrics.csv'), index=False)
single = df[df.model.str.startswith('run_')]
summary = dict(per_model=df[['model', 'macro_f1', 'miou', 'oa', 'mean_abs_diff_vs_paper_matrix_pct',
                             'mean_abs_diff_vs_paper_recall_pct']].round(2).to_dict('records'),
               mean_std_5_runs={k: (float(single[k].mean()), float(single[k].std(ddof=1)))
                                for k in ['macro_f1', 'miou', 'oa']},
               paper=PAPER, n_pixels=int(labels.size), n_patches=len(names))
json.dump(summary, open(os.path.join(OUT, 'multirun_summary.json'), 'w'), indent=2)
print(json.dumps(summary, indent=2))
print(df[['model'] + [f'recall_{a}' for a in ABBR]].round(1).to_string(index=False))
