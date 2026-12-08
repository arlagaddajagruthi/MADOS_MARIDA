# -*- coding: utf-8 -*-
'''
top_k_analysis.py - retrains the same RF on the Top-K features (K = config.K_LIST) of the full
25-feature baseline and compares them with it.

Feature selection uses ONLY the MDI ranking of the baseline model (learned on train;
feature_importance/feature_ranking.csv). Validation is the model-selection split; the test scores
are reported for completeness and are not used to pick K or features.

Output: results_consolidated/top_k_results/
  top_<k>/ (metrics JSON/CSV, confusion matrices + heatmaps for val and test, features.txt)
  models in results_consolidated/models/rf_consolidated_top<k>.joblib
  comparison/: topk_overall_metrics.csv, topk_per_class_{f1,iou}_{val,test}.csv, delta tables,
               topk_performance_vs_k.png, topk_per_class_f1_test.png, feature_sets.json, top_k_report.md
'''
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from joblib import dump
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

CC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CC)
sys.path.insert(0, os.path.join(CC, 'evaluation'))
from cc_utils import (C, DIRS, CLASS_IDS, CLASS_NAMES, FEATURE_GROUP, get_logger, save_json,  # noqa: E402
                      load_json, prepare_split, Budget, fit_rf_resumable, predict_resumable)
from eval_utils import save_evaluation  # noqa: E402
from joblib import load  # noqa: E402

np.random.seed(C.SEED)
METRICS = ['overall_accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_precision',
           'weighted_recall', 'weighted_f1', 'mean_iou', 'cohen_kappa']


def main(args, budget=None):
    budget = budget or Budget(0)
    log = get_logger('04_top_k_analysis')
    log.info('=' * 70)
    out = DIRS['top_k_results']
    comp = os.path.join(out, 'comparison'); os.makedirs(comp, exist_ok=True)
    rank = pd.read_csv(os.path.join(DIRS['feature_importance'], 'feature_ranking.csv')).sort_values('mdi_rank')
    order = list(rank['feature'])
    data = {s: prepare_split(s) for s in ['train', 'val', 'test']}

    rows, per_class, sets = [], {}, {}
    # full 25-feature baseline (already trained by train_eval_consolidated.py)
    base_meta = load_json(os.path.join(DIRS['models'], 'rf_consolidated_all25_meta.json'))
    for s in ['val', 'test']:
        ov = load_json(os.path.join(DIRS['metrics'], f'{s}_overall_metrics.json'))
        pc = pd.read_csv(os.path.join(DIRS['metrics'], f'{s}_per_class_metrics.csv'))
        rows.append({'config': 'all_25', 'k': 25, 'split': s, 'train_seconds': base_meta['train_seconds'],
                     **{m: ov[m] for m in METRICS}})
        per_class[('all_25', s)] = pc.set_index('class_name')
    sets['all_25'] = C.FEATURES

    for k in args.k:
        feats = order[:k]
        cols = [C.FEATURES.index(f) for f in feats]
        name = f'top_{k}'
        sets[name] = feats
        d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
        done_p = os.path.join(d, 'done.json')
        if not os.path.exists(done_p):
            with open(os.path.join(d, 'features.txt'), 'w') as f:
                f.write('\n'.join(feats) + '\n')
            mpath = os.path.join(DIRS['models'], f'rf_consolidated_top{k}.joblib')
            if os.path.exists(mpath):
                model, tsec = load(mpath), load_json(mpath + '.json')['train_seconds']
            else:
                model, tsec = fit_rf_resumable(f'top{k}', data['train']['X'][:, cols], data['train']['y'],
                                               data['train']['w'], budget, log)
                dump(model, mpath, compress=1)
                save_json({'features': feats, 'train_seconds': round(tsec, 1)}, mpath + '.json')
            for s in ['val', 'test']:
                pred = predict_resumable(model, data[s]['X'][:, cols], f'top{k}_{s}', budget)
                assert set(np.unique(pred)) <= set(CLASS_IDS)
                ov, pc, cm = save_evaluation(data[s]['y'], pred, CLASS_IDS, CLASS_NAMES, s, d, d,
                                             f'{C.DATASET} RF Top-{k} ({s})', plots=(s == 'test'))
                assert cm.shape == (len(CLASS_IDS), len(CLASS_IDS))
            save_json({'train_seconds': round(tsec, 1)}, done_p)
            del model
        tsec = load_json(done_p)['train_seconds']
        for s in ['val', 'test']:
            ov = load_json(os.path.join(d, f'{s}_overall_metrics.json'))
            pc = pd.read_csv(os.path.join(d, f'{s}_per_class_metrics.csv'))
            rows.append({'config': name, 'k': k, 'split': s, 'train_seconds': tsec, **{m: ov[m] for m in METRICS}})
            per_class[(name, s)] = pc.set_index('class_name')
        log.info(f'Top-{k} {feats}: fit {tsec:.0f} s; val macro F1 {rows[-2]["macro_f1"]:.4f}, '
                 f'test macro F1 {rows[-1]["macro_f1"]:.4f}')

    res = pd.DataFrame(rows).sort_values(['split', 'k'])
    full = res[res.config == 'all_25'].set_index('split')
    for m in METRICS:
        res[f'delta_{m}_vs_all25'] = res.apply(lambda r: r[m] - full.loc[r['split'], m], axis=1)
    res.to_csv(os.path.join(comp, 'topk_overall_metrics.csv'), index=False)
    configs = [f'top_{k}' for k in sorted(args.k)] + ['all_25']
    for s in ['val', 'test']:
        for m in ['f1', 'iou', 'precision', 'recall']:
            t = pd.DataFrame({c: per_class[(c, s)][m] for c in configs}).loc[CLASS_NAMES]
            t.to_csv(os.path.join(comp, f'topk_per_class_{m}_{s}.csv'))
            if m in ('f1', 'iou'):
                (t.sub(t['all_25'], axis=0)).to_csv(os.path.join(comp, f'topk_per_class_{m}_{s}_delta_vs_all25.csv'))
    save_json({'ranking': 'MDI of the 25-feature baseline (train split)', **sets}, os.path.join(comp, 'feature_sets.json'))

    # plots
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, s in zip(axs, ['val', 'test']):
        r = res[res.split == s].sort_values('k')
        for m in ['overall_accuracy', 'macro_f1', 'weighted_f1', 'mean_iou', 'cohen_kappa']:
            ax.plot(r['k'], r[m], marker='o', label=m)
        ax.set_xticks(r['k']); ax.set_xlabel('Number of features (K, MDI order)'); ax.set_title(f'{s} split')
        ax.grid(alpha=.3)
    axs[0].set_ylabel('Score'); axs[1].legend(fontsize=8, loc='lower right')
    fig.suptitle(f'{C.DATASET} RF: Top-K performance (K = 25 is the full baseline)')
    fig.tight_layout(); fig.savefig(os.path.join(comp, 'topk_performance_vs_k.png'), dpi=300); plt.close(fig)

    t = pd.read_csv(os.path.join(comp, 'topk_per_class_f1_test.csv'), index_col=0)
    fig, ax = plt.subplots(figsize=(1.6 * len(configs) + 3, 0.6 * len(t) + 2))
    im = ax.imshow(t.values, cmap='viridis', vmin=0, vmax=1, aspect='auto')
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            ax.text(j, i, f'{t.values[i, j]:.3f}', ha='center', va='center',
                    color='white' if t.values[i, j] < 0.6 else 'black', fontsize=9)
    ax.set_xticks(range(len(configs))); ax.set_xticklabels(configs); ax.set_yticks(range(len(t))); ax.set_yticklabels(t.index)
    ax.set_title(f'{C.DATASET}: per-class F1 (test) by feature set'); fig.colorbar(im, ax=ax, label='F1')
    fig.tight_layout(); fig.savefig(os.path.join(comp, 'topk_per_class_f1_test.png'), dpi=300); plt.close(fig)

    with open(os.path.join(comp, 'top_k_report.md'), 'w', encoding='utf-8') as f:
        f.write(f'# {C.DATASET}: Top-K feature analysis (consolidated classes)\n\n')
        f.write('Features ranked by MDI of the full 25-feature model (train split). '
                'Val is used for comparison/selection; test only reported.\n\n')
        for name, fs in sets.items():
            if name != 'all_25':
                f.write(f'- **{name}**: {", ".join(f"{x} ({FEATURE_GROUP[x]})" for x in fs)}\n')
        f.write('\n## Overall metrics\n\n')
        f.write(res[['config', 'split', 'k', 'train_seconds'] + METRICS + ['delta_macro_f1_vs_all25']]
                .to_markdown(index=False, floatfmt='.4f') + '\n\n')
        for s in ['val', 'test']:
            f.write(f'## Per-class F1 ({s})\n\n')
            f.write(pd.read_csv(os.path.join(comp, f'topk_per_class_f1_{s}.csv'), index_col=0).to_markdown(floatfmt='.4f') + '\n\n')
        vr = res[res.split == 'val']
        best = vr.loc[vr['macro_f1'].idxmax()]
        smallest = vr[vr['macro_f1'] >= full.loc['val', 'macro_f1'] - 0.01].sort_values('k').iloc[0]
        f.write(f'Best val macro F1: {best["config"]} ({best["macro_f1"]:.4f}). Smallest K within 0.01 val macro F1 '
                f'of the full model: {smallest["config"]} ({smallest["macro_f1"]:.4f}).\n')
    log.info('\n' + res[['config', 'split'] + METRICS].to_string(index=False, float_format='%.4f'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--k', type=int, nargs='+', default=C.K_LIST)
    p.add_argument('--budget', type=float, default=0, help='stop cleanly after this many seconds (0 = no limit)')
    a = p.parse_args()
    main(a, Budget(a.budget))
