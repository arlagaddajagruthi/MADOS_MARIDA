# -*- coding: utf-8 -*-
'''
Author: Sumithra S
Description: rf_metrics.py computes, stores and plots the evaluation metrics of the
             MADOS Random Forest (random_forest/rf_classifier.joblib).

Runs automatically at the end of random_forest/train_eval.py. It can also be run on
its own on the saved model (no retraining), from the "Random Forest/MADOS" folder:
    python random_forest/rf_metrics.py                        # val + test splits
    python random_forest/rf_metrics.py --splits train val test
    python random_forest/rf_metrics.py --perm_per_class 0     # skip permutation importance

Reads : random_forest/rf_classifier.joblib
        outputs/dataset.h5, dataset_si.h5, dataset_glcm.h5
Writes: metrics/
          summary_overall.csv, metrics_summary.json, metrics_report.txt
          per_class_f1_by_split.csv, overall_metrics_by_split.png, per_class_f1_by_split.png
          feature_importance_mdi.csv/.png, permutation_importance.csv/.png
          <split>/  per_class_metrics.csv, confusion_matrix*.csv, classification_report.txt,
                    confusion_matrix_*.png, per_class_*.png, roc_curves.png, pr_curves.png,
                    class_support.png, prediction_confidence.png
'''
import os
import sys
import ast
import json
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                      # save figures to file, no windows
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.patches import Patch
import sklearn.metrics as M
from sklearn.preprocessing import label_binarize
from sklearn.inspection import permutation_importance
from joblib import load
from os.path import dirname as up

# ---------------------------------------------------------------- paths
root_path = up(up(os.path.abspath(__file__)))           # "Random Forest/MADOS" folder
out_path = os.path.join(root_path, 'outputs')            # .h5 feature tables
metrics_root = os.path.join(root_path, 'metrics')        # everything this script writes
model_path = os.path.join(up(os.path.abspath(__file__)), 'rf_classifier.joblib')

AGG_TO_WATER = []                                        # MADOS: all 15 classes kept (as in MariNeXt)
KEYS = ['Scene', 'Crop', 'XCoords', 'YCoords']
SEED = 0

sys.path.append(os.path.join(root_path, 'utils'))
from assets import rf_features
from metrics import confusion_matrix as marida_cm_table   # original MADOS-code confusion table (values in %)

# ---------------------------------------------------------------- plot style
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
SERIES = ['#257de0', '#f47230', '#00b894']                # categorical slots 1-3 (blue, orange, aqua)
SEQ = LinearSegmentedColormap.from_list(
    'blue_seq', ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
SEQ.set_bad('#ffffff')                                     # empty confusion-matrix cells stay blank

GROUPS = {'Sentinel-2 band': rf_features[:11],
          'Spectral index': rf_features[11:19],
          'GLCM texture': rf_features[19:]}
GROUP_COLOR = dict(zip(GROUPS, SERIES))
FEATURE_GROUP = {f: g for g, fs in GROUPS.items() for f in fs}

plt.rcParams.update({
    'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK2, 'axes.edgecolor': AXIS,
    'axes.titlecolor': INK, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
    'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.color': INK2, 'ytick.color': INK2, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'legend.frameon': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
})


def savefig(path):
    plt.savefig(path)
    plt.close('all')


def compact(n):
    return f'{n / 1000:.1f}k' if n >= 1000 else str(int(n))


# ---------------------------------------------------------------- data
def load_split(split, agg_to_water=AGG_TO_WATER):
    '''Same merge as train_eval.py: spectral bands + indices + GLCM texture for one split.'''
    df = pd.read_hdf(os.path.join(out_path, 'dataset.h5'), split)
    df = df.merge(pd.read_hdf(os.path.join(out_path, 'dataset_si.h5'), split), on=KEYS, suffixes=('', '_si'))
    df = df.merge(pd.read_hdf(os.path.join(out_path, 'dataset_glcm.h5'), split), on=KEYS, suffixes=('', '_glcm'))
    for c in agg_to_water:
        df.loc[df['Class'] == c, 'Class'] = 'Marine Water'
    return df[rf_features].values, df['Class'].values


# ---------------------------------------------------------------- metrics
def compute_metrics(y_true, y_pred, proba, classes):
    cm = M.confusion_matrix(y_true, y_pred, labels=classes)
    p, r, f1, support = M.precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    iou = M.jaccard_score(y_true, y_pred, labels=classes, average=None, zero_division=0)

    Y = label_binarize(y_true, classes=classes)
    auc, ap = [], []
    for k in range(len(classes)):
        if 0 < Y[:, k].sum() < len(Y):
            auc.append(M.roc_auc_score(Y[:, k], proba[:, k]))
            ap.append(M.average_precision_score(Y[:, k], proba[:, k]))
        else:                                              # class absent from this split
            auc.append(np.nan)
            ap.append(np.nan)

    per_class = pd.DataFrame({
        'precision': p, 'recall': r, 'f1': f1, 'iou': iou,
        'roc_auc': auc, 'average_precision': ap,
        'support': support, 'predicted': cm.sum(axis=0),
    }, index=pd.Index(classes, name='class'))

    w = support / support.sum()
    overall = {
        'n_pixels': int(len(y_true)),
        'overall_accuracy': M.accuracy_score(y_true, y_pred),
        'balanced_accuracy_mPA': M.balanced_accuracy_score(y_true, y_pred),
        'cohen_kappa': M.cohen_kappa_score(y_true, y_pred),
        'mcc': M.matthews_corrcoef(y_true, y_pred),
        'precision_macro': p.mean(),
        'recall_macro': r.mean(),
        'f1_macro': f1.mean(),
        'precision_weighted': (p * w).sum(),
        'recall_weighted': (r * w).sum(),
        'f1_weighted': (f1 * w).sum(),
        'miou': iou.mean(),
        'iou_weighted': (iou * w).sum(),
        'roc_auc_macro_ovr': np.nanmean(auc),
        'average_precision_macro': np.nanmean(ap),
        'log_loss': M.log_loss(y_true, proba, labels=classes),
    }
    overall = {k: (v if isinstance(v, int) else float(v)) for k, v in overall.items()}
    return per_class, overall, cm


# ---------------------------------------------------------------- per-split plots
def plot_confusion(cm, classes, path, title, normalize):
    n = len(classes)
    if normalize:
        rows = cm.sum(axis=1, keepdims=True)
        data = np.divide(cm, rows, out=np.zeros(cm.shape, float), where=rows > 0)
        norm, cbar_label = Normalize(0, 1), 'Share of true class'
    else:
        data = cm.astype(float)
        norm, cbar_label = LogNorm(vmin=1, vmax=max(cm.max(), 1)), 'Pixels (log scale)'

    fig, ax = plt.subplots(figsize=(0.6 * n + 3, 0.6 * n + 2))
    im = ax.imshow(np.ma.masked_where(cm == 0, data), cmap=SEQ, norm=norm)
    for i in range(n):
        for j in range(n):
            if cm[i, j] == 0:
                continue
            v = data[i, j]
            txt = (f'{v * 100:.1f}' if v < 0.1 else f'{v * 100:.0f}') if normalize else compact(cm[i, j])
            ax.text(j, i, txt, ha='center', va='center', fontsize=7,
                    color='white' if float(norm(v)) > 0.55 else INK)
    ax.set_xticks(range(n), classes, rotation=45, ha='right')
    ax.set_yticks(range(n), classes)
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='both', length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel('Predicted class')
    ax.set_ylabel('True class')
    ax.set_title(title + (' (% of each true class; diagonal = recall)' if normalize else ' (pixel counts)'), loc='left')
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.set_label(cbar_label)
    savefig(path)


def plot_prf(per_class, path, title):
    df = per_class.sort_values('f1')
    y, h = np.arange(len(df)), 0.26
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(df) + 1.5))
    for k, (col, lab) in enumerate([('precision', 'Precision'), ('recall', 'Recall'), ('f1', 'F1-score')]):
        ax.barh(y + (1 - k) * h, df[col], height=h * 0.85, color=SERIES[k], label=lab)
    for yi, v in zip(y, df['f1']):                       # label the F1 bars only
        ax.text(v + 0.01, yi - h, f'{v:.2f}', va='center', fontsize=7, color=INK)
    ax.set_yticks(y, df.index)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel('Score')
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_title(title, loc='left', pad=24)
    ax.legend(ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    savefig(path)


def plot_iou(per_class, path, title):
    df = per_class.sort_values('iou')
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(df) + 1.2))
    ax.barh(y, df['iou'], height=0.6, color=SERIES[0])
    for yi, v in zip(y, df['iou']):
        ax.text(v + 0.01, yi, f'{v:.2f}', va='center', fontsize=7, color=INK)
    miou = df['iou'].mean()
    ax.axvline(miou, color=INK2, ls='--', lw=1)
    ax.text(miou, len(df) - 0.4, f' mIoU {miou:.2f}', fontsize=8, color=INK2, va='bottom')
    ax.set_yticks(y, df.index)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel('IoU (Jaccard)')
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_title(title, loc='left', pad=14)
    savefig(path)


def plot_curves(y_true, proba, classes, kind, path, title):
    '''One small panel per class (11 classes are too many colours for one chart).'''
    Y = label_binarize(y_true, classes=classes)
    n, ncols = len(classes), 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.6 * nrows), sharex=True, sharey=True)
    for k, ax in enumerate(axes.flat):
        if k >= n:
            ax.axis('off')
            continue
        pos = Y[:, k]
        ax.set_title(classes[k], loc='left', fontsize=9)
        ax.grid(True)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        if pos.sum() == 0:
            ax.text(0.5, 0.5, 'no pixels', ha='center', transform=ax.transAxes, color=INK2)
            continue
        if kind == 'roc':
            fpr, tpr, _ = M.roc_curve(pos, proba[:, k])
            ax.plot([0, 1], [0, 1], ls='--', color=AXIS, lw=1)
            ax.plot(fpr, tpr, color=SERIES[0], lw=2)
            ax.text(0.97, 0.06, f'AUC {M.auc(fpr, tpr):.3f}', transform=ax.transAxes, ha='right', fontsize=8)
        else:
            prec, rec, _ = M.precision_recall_curve(pos, proba[:, k])
            ax.axhline(pos.mean(), ls='--', color=AXIS, lw=1)          # no-skill baseline = prevalence
            ax.plot(rec, prec, color=SERIES[0], lw=2)
            ax.text(0.03, 0.06, f'AP {M.average_precision_score(pos, proba[:, k]):.3f}',
                    transform=ax.transAxes, ha='left', fontsize=8)
    fig.supxlabel('False positive rate' if kind == 'roc' else 'Recall', color=INK2)
    fig.supylabel('True positive rate' if kind == 'roc' else 'Precision', color=INK2)
    fig.suptitle(title, x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    savefig(path)


def plot_support(per_class, path, title):
    df = per_class.sort_values('support')
    y, h = np.arange(len(df)), 0.38
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(df) + 1.5))
    ax.barh(y + h / 2, df['support'], height=h * 0.85, color=SERIES[0], label='True pixels')
    ax.barh(y - h / 2, df['predicted'].clip(lower=0.8), height=h * 0.85, color=SERIES[1], label='Predicted pixels')
    ax.set_xscale('log')
    ax.set_yticks(y, df.index)
    ax.set_xlabel('Pixels (log scale)')
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_title(title, loc='left', pad=24)
    ax.legend(ncol=2, loc='lower left', bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    savefig(path)


def plot_confidence(proba, y_true, y_pred, path, title):
    conf = proba.max(axis=1)
    correct = y_true == y_pred
    bins = np.linspace(0, 1, 26)
    fig, ax = plt.subplots(figsize=(7, 4))
    for mask, lab, c in [(correct, f'Correct ({correct.mean() * 100:.1f}%)', SERIES[0]),
                         (~correct, f'Misclassified ({(~correct).mean() * 100:.1f}%)', SERIES[1])]:
        if mask.any():
            ax.hist(conf[mask], bins=bins, density=True, histtype='step', lw=2, color=c, label=lab)
    ax.set_xlabel('Highest class probability (vote share of the trees)')
    ax.set_ylabel('Density')
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_title(title, loc='left', pad=24)
    ax.legend(ncol=2, loc='lower left', bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    savefig(path)


def evaluate_split(name, y_true, proba, classes, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    y_pred = np.asarray(classes)[proba.argmax(axis=1)]     # identical to pipeline.predict for a RF
    per_class, overall, cm = compute_metrics(y_true, y_pred, proba, classes)

    per_class.round(4).to_csv(os.path.join(out_dir, 'per_class_metrics.csv'))
    pd.DataFrame(cm, index=classes, columns=classes).rename_axis('true \\ predicted') \
        .to_csv(os.path.join(out_dir, 'confusion_matrix.csv'))
    rows = cm.sum(axis=1, keepdims=True)
    pd.DataFrame(np.divide(cm, rows, out=np.zeros(cm.shape, float), where=rows > 0).round(4),
                 index=classes, columns=classes).rename_axis('true \\ predicted') \
        .to_csv(os.path.join(out_dir, 'confusion_matrix_normalized.csv'))
    with open(os.path.join(out_dir, 'classification_report.txt'), 'w') as f:
        f.write(f'Random Forest (MADOS) - {name} split\n\n')
        f.write(M.classification_report(y_true, y_pred, labels=classes, digits=4, zero_division=0))
        f.write('\n\nMADOS-code confusion matrix (rows = true, columns = predicted; IoU / Precision / F1 / Recall in %):\n')
        f.write(marida_cm_table(y_true, y_pred, classes).to_string())

    t = f'Random Forest (MADOS), {name} split'
    plot_confusion(cm, classes, os.path.join(out_dir, 'confusion_matrix_counts.png'), t, normalize=False)
    plot_confusion(cm, classes, os.path.join(out_dir, 'confusion_matrix_normalized.png'), t, normalize=True)
    plot_prf(per_class, os.path.join(out_dir, 'per_class_precision_recall_f1.png'),
             f'{t}: precision, recall and F1 per class')
    plot_iou(per_class, os.path.join(out_dir, 'per_class_iou.png'), f'{t}: IoU per class')
    plot_curves(y_true, proba, classes, 'roc', os.path.join(out_dir, 'roc_curves.png'),
                f'{t}: ROC curves (one-vs-rest)')
    plot_curves(y_true, proba, classes, 'pr', os.path.join(out_dir, 'pr_curves.png'),
                f'{t}: precision-recall curves (one-vs-rest)')
    plot_support(per_class, os.path.join(out_dir, 'class_support.png'),
                 f'{t}: true vs predicted pixels per class')
    plot_confidence(proba, y_true, y_pred, os.path.join(out_dir, 'prediction_confidence.png'),
                    f'{t}: confidence of correct vs wrong predictions')
    return per_class, overall


# ---------------------------------------------------------------- cross-split + model plots
def plot_split_comparison(overall_df, per_class_f1, out_dir):
    keys = ['overall_accuracy', 'balanced_accuracy_mPA', 'f1_macro', 'miou', 'cohen_kappa', 'mcc']
    names = ['OA', 'mPA', 'F1 macro', 'mIoU', 'Kappa', 'MCC']
    splits = list(overall_df.index)
    x, w = np.arange(len(keys)), 0.8 / len(splits)

    fig, ax = plt.subplots(figsize=(8, 4))
    for k, s in enumerate(splits):
        vals = overall_df.loc[s, keys].astype(float).values
        bars = ax.bar(x + (k - (len(splits) - 1) / 2) * w, vals, width=w * 0.88,
                      color=SERIES[k % len(SERIES)], label=s)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f'{v:.2f}', ha='center', fontsize=7, color=INK)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel('Score')
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_title('Random Forest (MADOS): overall metrics by split', loc='left', pad=24)
    if len(splits) > 1:
        ax.legend(ncol=len(splits), loc='lower left', bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    savefig(os.path.join(out_dir, 'overall_metrics_by_split.png'))

    df = per_class_f1.sort_values(per_class_f1.columns[-1])
    y, h = np.arange(len(df)), 0.8 / len(splits)
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(df) + 1.5))
    for k, s in enumerate(splits):
        ax.barh(y + ((len(splits) - 1) / 2 - k) * h, df[s], height=h * 0.88,
                color=SERIES[k % len(SERIES)], label=s)
    ax.set_yticks(y, df.index)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel('F1-score')
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_title('Random Forest (MADOS): F1 per class by split', loc='left', pad=24)
    if len(splits) > 1:
        ax.legend(ncol=len(splits), loc='lower left', bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    savefig(os.path.join(out_dir, 'per_class_f1_by_split.png'))


def plot_feature_importance(values, path, title, xlabel, err=None, features=None):
    features = features or rf_features
    s = pd.Series(values, index=features)
    order = s.sort_values().index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(order) + 1.5))
    ax.barh(y, s[order], height=0.65, color=[GROUP_COLOR[FEATURE_GROUP[f]] for f in order],
            xerr=None if err is None else pd.Series(err, index=features)[order],
            error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    ax.set_yticks(y, order)
    ax.set_xlabel(xlabel)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_title(title, loc='left', pad=24)
    present = {FEATURE_GROUP[f] for f in features}
    ax.legend(handles=[Patch(color=c, label=g) for g, c in GROUP_COLOR.items() if g in present],
              ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    savefig(path)


def stratified_sample(X, y, per_class, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:per_class] for c in np.unique(y)])
    return X[idx], y[idx]


def write_report(path, overall_df, per_class_all, model_info):
    with open(path, 'w') as f:
        f.write('Random Forest (MADOS) - evaluation metrics\n')
        f.write('=' * 60 + '\n\n')
        f.write('Model\n')
        for k, v in model_info.items():
            f.write(f'  {k}: {v}\n')
        f.write('\nOverall metrics (rows = split)\n')
        f.write(overall_df.round(4).to_string() + '\n')
        for s, pc in per_class_all.items():
            f.write(f'\nPer-class metrics - {s} split\n')
            f.write(pc.round(4).to_string() + '\n')


# ---------------------------------------------------------------- main entry
def run_evaluation(pipe, split_data, out_dir=metrics_root, perm_per_class=2000, perm_split=None, features=None):
    '''
    pipe       : fitted sklearn Pipeline (scaler + rf)
    split_data : {split_name: (X, y)} e.g. {'val': (X_val, y_val), 'test': (X_test, y_test)}
    features   : names of the columns of X, in order (default: all 25 rf_features)
    '''
    features = list(features or rf_features)
    os.makedirs(out_dir, exist_ok=True)
    rf = pipe.named_steps['rf']
    classes = list(pipe.classes_)

    overall_all, per_class_all = {}, {}
    for name, (X, y) in split_data.items():
        t0 = time.time()
        proba = pipe.predict_proba(X)
        split_classes = classes
        unseen = sorted(set(np.unique(y)) - set(classes))
        if unseen:                       # classes in this split that the model never saw in training:
            print(f'[metrics] {name}: classes not in the training data: {unseen} (scored as never predicted)')
            split_classes = classes + unseen
            proba = np.hstack([proba, np.zeros((len(proba), len(unseen)))])
        per_class_all[name], overall_all[name] = evaluate_split(
            name, y, proba, split_classes, os.path.join(out_dir, name))
        o = overall_all[name]
        print(f'[metrics] {name}: OA {o["overall_accuracy"]:.4f} | F1-macro {o["f1_macro"]:.4f} | '
              f'mIoU {o["miou"]:.4f} | kappa {o["cohen_kappa"]:.4f}  ({time.time() - t0:.0f}s)')

    overall_df = pd.DataFrame(overall_all).T.rename_axis('split')
    overall_df.round(4).to_csv(os.path.join(out_dir, 'summary_overall.csv'))
    per_class_f1 = pd.concat({s: pc['f1'] for s, pc in per_class_all.items()}, axis=1)
    per_class_f1.round(4).to_csv(os.path.join(out_dir, 'per_class_f1_by_split.csv'))
    plot_split_comparison(overall_df, per_class_f1, out_dir)

    # impurity-based (MDI) importance, built into the trained forest
    mdi = pd.DataFrame({'feature': features, 'group': [FEATURE_GROUP[f] for f in features],
                        'mdi_importance': rf.feature_importances_}).sort_values('mdi_importance', ascending=False)
    mdi.round(5).to_csv(os.path.join(out_dir, 'feature_importance_mdi.csv'), index=False)
    plot_feature_importance(rf.feature_importances_, os.path.join(out_dir, 'feature_importance_mdi.png'),
                            'Random Forest (MADOS): impurity-based feature importance (MDI)', 'Mean decrease in impurity',
                            features=features)

    # permutation importance: drop in macro F1 when one feature is shuffled
    if perm_per_class > 0:
        perm_split = perm_split or list(split_data)[-1]
        Xp, yp = stratified_sample(*split_data[perm_split], per_class=perm_per_class)
        print(f'[metrics] permutation importance on {len(yp)} {perm_split} pixels '
              f'(up to {perm_per_class}/class, 5 repeats)...')
        t0 = time.time()
        f1_macro = M.make_scorer(M.f1_score, average='macro', zero_division=0)
        pi = permutation_importance(pipe, Xp, yp, scoring=f1_macro, n_repeats=5,
                                    random_state=SEED, n_jobs=1)
        print(f'[metrics] permutation importance done ({time.time() - t0:.0f}s)')
        pd.DataFrame({'feature': features, 'group': [FEATURE_GROUP[f] for f in features],
                      'f1_macro_drop_mean': pi.importances_mean, 'f1_macro_drop_std': pi.importances_std}) \
            .sort_values('f1_macro_drop_mean', ascending=False).round(5) \
            .to_csv(os.path.join(out_dir, 'permutation_importance.csv'), index=False)
        plot_feature_importance(pi.importances_mean, os.path.join(out_dir, 'permutation_importance.png'),
                                f'Random Forest (MADOS): permutation importance ({perm_split} split)',
                                'Drop in macro F1 when the feature is shuffled', err=pi.importances_std,
                                features=features)

    model_info = {
        'n_estimators': rf.n_estimators, 'max_depth': rf.max_depth,
        'class_weight': rf.class_weight, 'n_features': len(features), 'features': features, 'classes': classes,
        'oob_score': float(rf.oob_score_) if getattr(rf, 'oob_score', False) and hasattr(rf, 'oob_score_') else None,
    }
    with open(os.path.join(out_dir, 'metrics_summary.json'), 'w') as f:
        json.dump({'model': model_info, 'overall': overall_all,
                   'per_class': {s: pc.round(6).to_dict(orient='index') for s, pc in per_class_all.items()}},
                  f, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    write_report(os.path.join(out_dir, 'metrics_report.txt'), overall_df, per_class_all, model_info)
    print(f'[metrics] saved to {out_dir}')
    return overall_df, per_class_all


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Metrics + plots for the saved MADOS Random Forest')
    parser.add_argument('--splits', nargs='+', default=['val', 'test'], choices=['train', 'val', 'test'],
                        help='Splits to evaluate')
    parser.add_argument('--model', default=model_path, help='Path to rf_classifier.joblib')
    parser.add_argument('--out', default=metrics_root, help='Output folder')
    parser.add_argument('--perm_per_class', default=2000, type=int,
                        help='Pixels per class for permutation importance (0 = skip)')
    parser.add_argument('--agg_to_water', default=json.dumps(AGG_TO_WATER), type=str,
                        help='Classes merged into Marine Water (must match training)')
    args = parser.parse_args()

    agg = ast.literal_eval(args.agg_to_water)
    agg = [agg] if isinstance(agg, str) else list(agg)

    pipe = load(args.model)
    split_data = {s: load_split(s, agg) for s in args.splits}
    run_evaluation(pipe, split_data, out_dir=args.out, perm_per_class=args.perm_per_class,
                   perm_split='test' if 'test' in split_data else None)
