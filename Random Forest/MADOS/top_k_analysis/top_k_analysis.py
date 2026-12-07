# -*- coding: utf-8 -*-
'''
Author: Sumithra S
Description: top_k_analysis.py retrains the MADOS Random Forest on only the top-k
             features ranked by the SHAP analysis (mean |SHAP|) and compares the
             metrics with the full 25-feature model.

Run from the "Random Forest/MADOS" folder, after shap_analysis/shap_analysis.py:
    python top_k_analysis/top_k_analysis.py                       # k = 5, 10, 15 + all 25
    python top_k_analysis/top_k_analysis.py --k 5 10              # only some k
    python top_k_analysis/top_k_analysis.py --no_full             # skip the all-25 reference model
    python top_k_analysis/top_k_analysis.py --perm_per_class 0    # skip permutation importance (faster)

Reads : shap_analysis/Results_and_Reports/top_<k>_features.csv
        outputs/dataset.h5, dataset_si.h5, dataset_glcm.h5
Writes: top_k_analysis/models/rf_top_<k>.joblib, rf_all_25.joblib   (git-ignored)
        top_k_analysis/results/top_<k>/, all_25/   full rf_metrics output per model
        top_k_analysis/results/comparison/         tables + plots comparing all models

Every model uses exactly the same set-up as random_forest/train_eval.py: same RF
hyper-parameters (cloned from random_forest/random_forest.py), same confidence-based
sample weights, same water-class aggregation, trained on train, evaluated on val + test.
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
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from sklearn.base import clone
from joblib import dump
from os.path import dirname as up

# ---------------------------------------------------------------- paths
topk_root = up(os.path.abspath(__file__))                 # top_k_analysis/
root_path = up(topk_root)                                 # "Random Forest/MADOS" folder
out_path = os.path.join(root_path, 'outputs')             # .h5 feature tables
shap_reports = os.path.join(root_path, 'shap_analysis', 'Results_and_Reports')
models_dir = os.path.join(topk_root, 'models')
results_dir = os.path.join(topk_root, 'results')
comparison_dir = os.path.join(results_dir, 'comparison')

sys.path.insert(0, os.path.join(root_path, 'random_forest'))
sys.path.insert(0, os.path.join(root_path, 'utils'))
from random_forest import rf_classifier                  # untrained pipeline: scaler + RF (125 trees, depth 20)
from rf_metrics import run_evaluation, savefig, SEQ, INK, INK2
from assets import rf_features, conf_mapping

AGG_TO_WATER = []                                         # MADOS: all 15 classes kept
KEYS = ['Scene', 'Crop', 'XCoords', 'YCoords']
SERIES4 = ['#257de0', '#f47230', '#00b894', '#f2a600']   # categorical slots 1-4
DIVERGING = LinearSegmentedColormap.from_list('div', ['#f47230', '#efefef', '#257de0'])  # worse / same / better

np.random.seed(0)


# ---------------------------------------------------------------- data
def load_split(split, agg_to_water):
    '''Spectral bands + indices + GLCM texture for one split (same merge as train_eval.py).'''
    df = pd.read_hdf(os.path.join(out_path, 'dataset.h5'), split)
    df = df.merge(pd.read_hdf(os.path.join(out_path, 'dataset_si.h5'), split), on=KEYS, suffixes=('', '_si'))
    df = df.merge(pd.read_hdf(os.path.join(out_path, 'dataset_glcm.h5'), split), on=KEYS, suffixes=('', '_glcm'))
    for c in agg_to_water:
        df.loc[df['Class'] == c, 'Class'] = 'Marine Water'
    return df


def read_top_k(k):
    path = os.path.join(shap_reports, f'top_{k}_features.csv')
    if not os.path.exists(path):
        sys.exit(f'Missing {path}\nRun shap_analysis/shap_analysis.py first (with {k} in TOP_K).')
    feats = pd.read_csv(path).sort_values('rank')['feature'].tolist()
    unknown = [f for f in feats if f not in rf_features]
    if unknown:
        sys.exit(f'{path} lists unknown features: {unknown}')
    return feats


def shap_ranking_split():
    '''Split the SHAP ranking was computed on (stored in shap_values.npz by shap_analysis.py).'''
    try:
        z = np.load(os.path.join(shap_reports, 'shap_values.npz'), allow_pickle=True)
        return str(z['split']) if 'split' in z.files else 'test'
    except OSError:
        return 'val'


# ---------------------------------------------------------------- comparison plots
def plot_overall_vs_k(overall, path):
    metrics = [('overall_accuracy', 'OA'), ('balanced_accuracy_mPA', 'mPA'),
               ('f1_macro', 'F1 macro'), ('miou', 'mIoU')]
    splits = list(dict.fromkeys(overall['split']))
    fig, axes = plt.subplots(1, len(splits), figsize=(5.5 * len(splits), 4.2), sharey=True, squeeze=False)
    for ax, split in zip(axes[0], splits):
        d = overall[overall['split'] == split].sort_values('n_features')
        for i, (col, lab) in enumerate(metrics):
            ax.plot(d['n_features'], d[col], marker='o', ms=7, lw=2, color=SERIES4[i], label=lab)
        ax.set_xticks(d['n_features'])
        ax.set_xlabel('Number of features (top-k by mean |SHAP|)')
        ax.set_title(f'{split} split', loc='left')
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel('Score')
    axes[0][0].legend(ncol=4, loc='lower left', bbox_to_anchor=(0, 1.08), borderaxespad=0.2)
    fig.suptitle('Random Forest (MADOS): overall metrics vs number of SHAP-selected features',
                 x=0.01, ha='left', fontweight='bold', y=1.08)
    savefig(path)


def plot_class_heatmap(df, path, title, cbar_label, diverging=False):
    n_r, n_c = df.shape
    vals = df.values.astype(float)
    if diverging:
        lim = max(np.nanmax(np.abs(vals)), 0.01)
        cmap, norm = DIVERGING, Normalize(-lim, lim)
    else:
        cmap, norm = SEQ, Normalize(0, 1)
    fig, ax = plt.subplots(figsize=(1.1 * n_c + 4, 0.42 * n_r + 1.6))
    im = ax.imshow(vals, cmap=cmap, norm=norm, aspect='auto')
    for i in range(n_r):
        for j in range(n_c):
            v = vals[i, j]
            if np.isnan(v):
                continue
            t = float(norm(v))
            dark = abs(t - 0.5) > 0.35 if diverging else t > 0.55
            ax.text(j, i, f'{v:+.2f}' if diverging else f'{v:.2f}', ha='center', va='center',
                    fontsize=8, color='white' if dark else INK)
    ax.set_xticks(range(n_c), df.columns)
    ax.set_yticks(range(n_r), df.index)
    ax.set_xticks(np.arange(n_c + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_r + 1) - 0.5, minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='both', length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc='left')
    cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cbar.outline.set_visible(False)
    cbar.set_label(cbar_label, color=INK2)
    savefig(path)


# ---------------------------------------------------------------- main
def main(opt):
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(comparison_dir, exist_ok=True)

    configs = [(f'top_{k}', read_top_k(k)) for k in sorted(set(opt['k']))]
    if not opt['no_full']:
        configs.append((f'all_{len(rf_features)}', list(rf_features)))
    for name, feats in configs:
        print(f'{name}: {feats}')

    print('Loading feature tables...')
    df_train = load_split('train', opt['agg_to_water'])
    df_eval = {s: load_split(s, opt['agg_to_water']) for s in opt['splits']}
    weights = 1 / df_train['Confidence'].apply(lambda x: conf_mapping[x]).values   # same as train_eval.py
    y_train = df_train['Class'].values

    overall_rows, per_class = [], {}
    for name, feats in configs:
        print('\n' + '=' * 70 + f'\n{name}: training on {len(feats)} features\n' + '=' * 70)
        pipe = clone(rf_classifier)
        t0 = time.time()
        pipe.fit(df_train[feats].values, y_train, rf__sample_weight=weights)
        train_time = time.time() - t0
        print(f'Training finished after {train_time:.0f} s')
        dump(pipe, os.path.join(models_dir, f'rf_{name}.joblib'))

        out_dir = os.path.join(results_dir, name)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, 'features.txt'), 'w') as f:
            f.write('\n'.join(feats) + '\n')

        split_data = {s: (d[feats].values, d['Class'].values) for s, d in df_eval.items()}
        overall_df, pc_all = run_evaluation(
            pipe, split_data, out_dir=out_dir, perm_per_class=opt['perm_per_class'],
            perm_split='test' if 'test' in split_data else None, features=feats)

        rf = pipe.named_steps['rf']
        for split, row in overall_df.iterrows():
            overall_rows.append({'model': name, 'n_features': len(feats), 'split': split,
                                 'train_time_s': round(train_time, 1),
                                 'oob_score': float(getattr(rf, 'oob_score_', np.nan)), **row.to_dict()})
        per_class[name] = pc_all

    # ------------------------------------------------ comparison tables
    overall = pd.DataFrame(overall_rows)
    overall.round(4).to_csv(os.path.join(comparison_dir, 'overall_metrics_by_k.csv'), index=False)
    labels = {name: name.replace('top_', 'Top ').replace('all_', 'All ') for name, _ in configs}
    full_name = f'all_{len(rf_features)}'

    for split in opt['splits']:
        for metric in ['f1', 'iou', 'recall', 'precision']:
            tab = pd.concat({labels[n]: per_class[n][split][metric] for n, _ in configs}, axis=1)
            tab.round(4).to_csv(os.path.join(comparison_dir, f'per_class_{metric}_by_k_{split}.csv'))
            if metric in ('f1', 'iou'):
                name_m = 'F1' if metric == 'f1' else 'IoU'
                plot_class_heatmap(tab, os.path.join(comparison_dir, f'per_class_{metric}_by_k_{split}.png'),
                                   f'Random Forest (MADOS, {split} split): per-class {name_m} by feature set',
                                   name_m)
                if full_name in per_class and len(configs) > 1:
                    delta = tab.drop(columns=labels[full_name]).sub(tab[labels[full_name]], axis=0)
                    delta.round(4).to_csv(
                        os.path.join(comparison_dir, f'per_class_{metric}_change_vs_all_{split}.csv'))
                    plot_class_heatmap(delta,
                                       os.path.join(comparison_dir, f'per_class_{metric}_change_vs_all_{split}.png'),
                                       f'Random Forest (MADOS, {split} split): change in {name_m} vs all '
                                       f'{len(rf_features)} features', f'{name_m} difference (blue = better)',
                                       diverging=True)

    plot_overall_vs_k(overall, os.path.join(comparison_dir, 'overall_metrics_vs_k.png'))

    # ------------------------------------------------ text report
    show = ['model', 'n_features', 'split', 'overall_accuracy', 'balanced_accuracy_mPA', 'f1_macro',
            'miou', 'cohen_kappa', 'oob_score', 'train_time_s']
    with open(os.path.join(comparison_dir, 'top_k_report.txt'), 'w') as f:
        f.write('Random Forest (MADOS) top-k feature analysis (features ranked by mean |SHAP|)\n')
        f.write('=' * 70 + '\n\n')
        for name, feats in configs:
            f.write(f'{name} ({len(feats)}): {", ".join(feats)}\n')
        f.write('\nOverall metrics\n')
        f.write(overall[show].round(4).to_string(index=False) + '\n')
        for split in opt['splits']:
            f.write(f'\nPer-class F1 ({split} split)\n')
            f.write(pd.concat({labels[n]: per_class[n][split]['f1'] for n, _ in configs}, axis=1)
                    .round(3).to_string() + '\n')
        shap_split = shap_ranking_split()
        other = 'val' if shap_split == 'test' else 'test'
        f.write(f'\nNote: the SHAP ranking was computed on {shap_split}-split pixels, so {shap_split} scores of the\n'
                f'top-k models are slightly optimistic; the {other} split is the unbiased comparison.\n')
    with open(os.path.join(comparison_dir, 'feature_sets.json'), 'w') as f:
        json.dump({name: feats for name, feats in configs}, f, indent=2)

    print('\n' + overall[show].round(4).to_string(index=False))
    print(f'\nResults saved in {results_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Retrain the RF on the top-k SHAP features and compare metrics')
    parser.add_argument('--k', nargs='+', type=int, default=[5, 10, 15],
                        help='Top-k sizes; needs shap_analysis/Results_and_Reports/top_<k>_features.csv')
    parser.add_argument('--no_full', action='store_true', help='Do not train the all-25-feature reference model')
    parser.add_argument('--splits', nargs='+', default=['val', 'test'], choices=['val', 'test'],
                        help='Splits to evaluate on')
    parser.add_argument('--perm_per_class', default=2000, type=int,
                        help='Pixels per class for permutation importance per model (0 = skip)')
    parser.add_argument('--agg_to_water', default=json.dumps(AGG_TO_WATER), type=str,
                        help='Classes merged into Marine Water (must match train_eval.py)')
    args = vars(parser.parse_args())
    agg = ast.literal_eval(args['agg_to_water'])
    args['agg_to_water'] = [agg] if isinstance(agg, str) else list(agg)
    main(args)
