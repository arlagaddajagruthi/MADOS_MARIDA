# -*- coding: utf-8 -*-
'''
feature_importance.py - impurity (MDI) and permutation importance of the trained RF, overall and per class.

* MDI: RandomForestClassifier.feature_importances_, learned from the TRAIN split only (ignored pixels
  were never in the training set). This is the primary ranking used for Top-K selection.
* Permutation importance (validation): on a class-stratified sample of the VALIDATION split, each
  feature is shuffled PERM_REPEATS times; importance = drop in macro F1. The same shuffles give the drop
  in each class's F1 = class-wise importance. The test split is never used.
'''
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402


def stratified_sample(y, per_class, seed):
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        ii = np.flatnonzero(y == c)
        idx.append(rng.choice(ii, size=min(per_class, len(ii)), replace=False))
    return np.sort(np.concatenate(idx))


def permutation_importance(model, X, y, ids, features, n_repeats, seed):
    rng = np.random.default_rng(seed)
    base = model.predict(X)
    base_cls = f1_score(y, base, labels=ids, average=None, zero_division=0)
    base_macro = base_cls.mean()
    drop_macro = np.zeros((len(features), n_repeats))
    drop_cls = np.zeros((len(features), n_repeats, len(ids)))
    for j in range(len(features)):
        for r in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = X[rng.permutation(len(X)), j]
            pred = model.predict(Xp)
            cls = f1_score(y, pred, labels=ids, average=None, zero_division=0)
            drop_cls[j, r] = base_cls - cls
            drop_macro[j, r] = base_macro - cls.mean()
    overall = pd.DataFrame({'feature': features, 'perm_importance_mean': drop_macro.mean(1),
                            'perm_importance_std': drop_macro.std(1)})
    classwise = pd.DataFrame(drop_cls.mean(1), index=features, columns=ids)
    return overall, classwise, float(base_macro)


def bar(df, value, err, groups, colors, title, xlabel, path, top=None):
    d = df.sort_values(value, ascending=False)
    if top:
        d = d.head(top)
    d = d.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(d) + 1.2)))
    ax.barh(d['feature'], d[value], xerr=d[err] if err else None,
            color=[colors[groups[f]] for f in d['feature']], capsize=2)
    for y_, v in enumerate(d[value]):
        ax.text(v, y_, f' {v:.4f}', va='center', fontsize=8)
    ax.set_xlabel(xlabel); ax.set_title(title); ax.grid(axis='x', alpha=.3)
    ax.legend(handles=[Patch(color=c, label=g) for g, c in colors.items()], loc='lower right', fontsize=8)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.15)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def heatmap(mat, row_labels, col_labels, title, path, cbar):
    fig, ax = plt.subplots(figsize=(1.3 * len(col_labels) + 3, 0.33 * len(row_labels) + 2))
    vmax = np.abs(mat).max() or 1
    im = ax.imshow(mat, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f'{mat[i, j]:.3f}', ha='center', va='center', fontsize=7,
                    color='white' if abs(mat[i, j]) > 0.6 * vmax else 'black')
    ax.set_xticks(range(len(col_labels))); ax.set_xticklabels(col_labels, rotation=30, ha='right')
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels)
    ax.set_title(title); fig.colorbar(im, ax=ax, label=cbar)
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def category_plot(rank, groups, colors, title, path):
    rank = rank.copy(); rank['group'] = rank['feature'].map(groups)
    g = rank.groupby('group').agg(mdi_sum=('mdi', 'sum'), mdi_mean=('mdi', 'mean'),
                                  perm_sum=('perm_importance_mean', 'sum'),
                                  perm_mean=('perm_importance_mean', 'mean'), n=('feature', 'count'))
    g = g.reindex(list(colors))
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, lab in zip(axs, ['mdi_sum', 'mdi_mean', 'perm_mean'],
                            ['Total MDI importance of the group', 'Mean MDI per feature',
                             'Mean permutation importance per feature\n(drop in val macro F1)']):
        ax.bar(g.index, g[col], color=[colors[i] for i in g.index])
        for x_, v in enumerate(g[col]):
            ax.text(x_, v, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
        ax.set_title(lab, fontsize=10); ax.tick_params(axis='x', rotation=15); ax.grid(axis='y', alpha=.3)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)
    return g
