# -*- coding: utf-8 -*-
'''
compare_consolidated.py - side-by-side report of the consolidated-class Random Forest experiments
on MARIDA (5 classes) and MADOS (6 classes).

The two datasets have DIFFERENT class structures (MADOS has Oil Spill; MARIDA has no Oil Spill and
excludes Clouds; Water / Non-Pollutants contain different source classes). Overall metrics are
reported side by side; class-wise scores are reported per dataset and only classes with the same
name are put next to each other, flagged with their (different) source classes.
Feature rankings are directly comparable (same 25 features, same order and formulas).

Run from anywhere:  python "Random Forest/consolidated_comparison/compare_consolidated.py"
Output: Random Forest/consolidated_comparison/results/
'''
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RF = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'results')
DATASETS = ['MARIDA', 'MADOS']
RES = {d: os.path.join(RF, d, 'consolidated_classes', 'results_consolidated') for d in DATASETS}
METRICS = ['overall_accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_precision',
           'weighted_recall', 'weighted_f1', 'mean_iou', 'cohen_kappa']
GROUPS = ['Spectral band', 'Spectral index', 'GLCM texture']
COL = {'MARIDA': '#4C72B0', 'MADOS': '#DD8452'}


def jload(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def md(df, **kw):
    return df.to_markdown(**kw)


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = ['# Consolidated-class Random Forest: MARIDA vs MADOS\n',
           'Both models use the existing 25-feature RF pipeline (11 Sentinel-2 bands, 8 spectral indices, '
           '6 GLCM textures; StandardScaler + RF, 125 trees, depth 20, balanced_subsample, confidence weights). '
           'Each dataset keeps its own class mapping, model, splits and evaluation; nothing is merged.\n',
           '> **The class structures differ**, so class-wise scores must not be compared as if the classes were identical. '
           'Only the overall numbers and the feature rankings (identical feature definitions) are compared directly.\n']

    # ---- class structures
    rep.append('## 1. Class structures\n')
    for d in DATASETS:
        ct = pd.read_csv(os.path.join(RES[d], 'class_distribution', 'consolidated_class_counts.csv'))
        ct = ct[['consolidated_id', 'consolidated_name', 'original_classes', 'train', 'val', 'test', 'total']]
        rep.append(f'### {d} ({(ct.consolidated_id > 0).sum()} classes)\n\n' + md(ct, index=False) + '\n')
        ct.to_csv(os.path.join(OUT, f'class_structure_{d}.csv'), index=False)

    # ---- overall metrics
    rows = []
    for d in DATASETS:
        for s in ['val', 'test']:
            ov = jload(os.path.join(RES[d], 'metrics', f'{s}_overall_metrics.json'))
            rows.append({'dataset': d, 'split': s, 'n_pixels': ov['n_pixels'], **{m: ov[m] for m in METRICS}})
    ov = pd.DataFrame(rows)
    ov.to_csv(os.path.join(OUT, 'overall_metrics_both.csv'), index=False)
    rep.append('## 2. Overall metrics (25-feature models)\n\n' + md(ov, index=False, floatfmt='.4f') + '\n')
    fig, ax = plt.subplots(figsize=(11, 4.2))
    t = ov[ov.split == 'test']
    x = np.arange(len(METRICS)); w = 0.38
    for i, d in enumerate(DATASETS):
        v = t[t.dataset == d][METRICS].values[0]
        ax.bar(x + (i - .5) * w, v, w, label=f'{d} (test)', color=COL[d])
        for xi, vi in zip(x, v):
            ax.text(xi + (i - .5) * w, vi + .005, f'{vi:.3f}', ha='center', fontsize=7, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(METRICS, rotation=25, ha='right'); ax.set_ylim(0, 1.12)
    ax.set_title('Test-set overall metrics (MARIDA: 5 classes, MADOS: 6 classes)'); ax.legend(); ax.grid(axis='y', alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'overall_metrics_test_both.png'), dpi=300); plt.close(fig)

    # ---- class-wise
    rep.append('## 3. Class-wise performance (test), per dataset\n')
    pcs = {}
    for d in DATASETS:
        pc = pd.read_csv(os.path.join(RES[d], 'metrics', 'test_per_class_metrics.csv'))
        pcs[d] = pc
        rep.append(f'### {d}\n\n' + md(pc, index=False, floatfmt='.4f') + '\n')
    common = [c for c in pcs['MARIDA'].class_name if c in set(pcs['MADOS'].class_name)]
    side = pd.DataFrame({'class_name': common})
    for d in DATASETS:
        side = side.merge(pcs[d][['class_name', 'f1', 'iou']].rename(columns={'f1': f'{d}_f1', 'iou': f'{d}_iou'}), on='class_name')
    side.to_csv(os.path.join(OUT, 'classes_with_same_name_test.csv'), index=False)
    rep.append('Classes that share a NAME in both datasets (their source classes differ, see section 1; '
               'e.g. MARIDA Water also contains Mixed Water / Cloud Shadows, MADOS Non-Pollutants also contains '
               'Oil Platform / Jellyfish / Sea snot):\n\n' + md(side, index=False, floatfmt='.4f') + '\n')
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, d in zip(axs, DATASETS):
        pc = pcs[d]; x = np.arange(len(pc)); w = .2
        for i, m in enumerate(['precision', 'recall', 'f1', 'iou']):
            ax.bar(x + (i - 1.5) * w, pc[m], w, label=m)
        ax.set_xticks(x); ax.set_xticklabels(pc.class_name, rotation=25, ha='right'); ax.set_title(f'{d} (test)')
        ax.grid(axis='y', alpha=.3)
    axs[0].set_ylabel('Score'); axs[1].legend(fontsize=8)
    fig.suptitle('Class-wise scores - separate panels: the class definitions differ between datasets')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'per_class_test_both.png'), dpi=300); plt.close(fig)

    # ---- features
    rk = {d: pd.read_csv(os.path.join(RES[d], 'feature_importance', 'feature_ranking.csv')) for d in DATASETS}
    fr = rk['MARIDA'][['feature', 'group', 'mdi', 'mdi_rank', 'perm_importance_mean', 'perm_rank']].merge(
        rk['MADOS'][['feature', 'mdi', 'mdi_rank', 'perm_importance_mean', 'perm_rank']], on='feature', suffixes=('_MARIDA', '_MADOS'))
    fr = fr.sort_values('mdi_rank_MARIDA')
    fr.to_csv(os.path.join(OUT, 'feature_ranking_both.csv'), index=False)
    rep.append('## 4. Most influential features\n\nMDI = impurity importance of the 25-feature model (train split; '
               'used for Top-K). Permutation = drop in validation macro F1 when the feature is shuffled.\n')
    top_rows = []
    for d in DATASETS:
        r = rk[d]
        for g in GROUPS:
            sub = r[r.group == g].sort_values('mdi', ascending=False)
            sp = r[r.group == g].sort_values('perm_importance_mean', ascending=False)
            top_rows.append({'dataset': d, 'group': g,
                             'top3_by_MDI': ', '.join(f'{a} ({b:.3f})' for a, b in zip(sub.feature[:3], sub.mdi[:3])),
                             'top3_by_permutation': ', '.join(sp.feature[:3]),
                             'group_total_MDI': round(sub.mdi.sum(), 4)})
    tr = pd.DataFrame(top_rows)
    tr.to_csv(os.path.join(OUT, 'most_influential_by_group.csv'), index=False)
    rep.append(md(tr, index=False) + '\n')
    rep.append('### Full ranking (both datasets)\n\n' + md(fr, index=False, floatfmt='.4f') + '\n')
    from scipy.stats import spearmanr
    rho = spearmanr(fr['mdi_MARIDA'], fr['mdi_MADOS'])[0]
    rep.append(f'Spearman correlation of the MDI rankings MARIDA vs MADOS: **{rho:.3f}**.\n')
    for d in DATASETS:
        s = jload(os.path.join(RES[d], 'feature_importance', 'feature_importance_summary.json'))
        rep.append(f'- {d}: MDI vs permutation Spearman {s["spearman_mdi_vs_permutation"]:.3f}; '
                   f'top-5 overlap {s["top5_overlap_mdi_perm"]}/5, top-10 overlap {s["top10_overlap_mdi_perm"]}/10.')
    rep.append('')
    fig, ax = plt.subplots(figsize=(12, 4.5))
    x = np.arange(len(fr)); w = .38
    for i, d in enumerate(DATASETS):
        ax.bar(x + (i - .5) * w, fr[f'mdi_{d}'], w, label=d, color=COL[d])
    ax.set_xticks(x); ax.set_xticklabels(fr.feature, rotation=60, ha='right'); ax.set_ylabel('MDI importance')
    ax.set_title('Feature importance (MDI) of the consolidated-class RFs, ordered by MARIDA rank'); ax.legend(); ax.grid(axis='y', alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'feature_importance_mdi_both.png'), dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    gx = np.arange(len(GROUPS))
    for i, d in enumerate(DATASETS):
        v = [rk[d][rk[d].group == g].mdi.sum() for g in GROUPS]
        ax.bar(gx + (i - .5) * w, v, w, label=d, color=COL[d])
        for xi, vi in zip(gx, v):
            ax.text(xi + (i - .5) * w, vi, f'{vi:.2f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(gx); ax.set_xticklabels(GROUPS); ax.set_ylabel('Total MDI of the group')
    ax.set_title('Feature categories (11 bands / 8 indices / 6 textures)'); ax.legend(); ax.grid(axis='y', alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'feature_category_both.png'), dpi=300); plt.close(fig)

    # ---- top-k
    tk = []
    for d in DATASETS:
        t = pd.read_csv(os.path.join(RES[d], 'top_k_results', 'comparison', 'topk_overall_metrics.csv'))
        t.insert(0, 'dataset', d)
        tk.append(t)
    tk = pd.concat(tk)
    tk.to_csv(os.path.join(OUT, 'topk_both.csv'), index=False)
    rep.append('## 5. Top-K feature configurations\n\nFeatures selected by the MDI ranking of each dataset\'s own '
               'full model (train split only); K = 25 is the full baseline.\n\n' +
               md(tk[['dataset', 'split', 'config', 'k', 'overall_accuracy', 'macro_f1', 'weighted_f1', 'mean_iou',
                      'cohen_kappa', 'delta_macro_f1_vs_all25']], index=False, floatfmt='.4f') + '\n')
    for d in DATASETS:
        fs = jload(os.path.join(RES[d], 'top_k_results', 'comparison', 'feature_sets.json'))
        rep.append(f'- {d} Top-5: {", ".join(fs["top_5"])}; Top-10: {", ".join(fs["top_10"])}')
    rep.append('')
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, s in zip(axs, ['val', 'test']):
        for d in DATASETS:
            t = tk[(tk.dataset == d) & (tk.split == s)].sort_values('k')
            ax.plot(t.k, t.macro_f1, marker='o', color=COL[d], label=f'{d} macro F1')
            ax.plot(t.k, t.mean_iou, marker='s', ls='--', color=COL[d], label=f'{d} mIoU')
        ax.set_xticks([5, 10, 15, 20, 25]); ax.set_xlabel('K (features, MDI order)'); ax.set_title(s); ax.grid(alpha=.3)
    axs[0].set_ylabel('Score'); axs[1].legend(fontsize=8)
    fig.suptitle('Top-K performance (each dataset with its own class set and its own ranking)')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'topk_both.png'), dpi=300); plt.close(fig)

    # ---- timing
    rep.append('## 6. Run time\n')
    trs = []
    for d in DATASETS:
        p = os.path.join(RES[d], 'logs', 'timing.json')
        if os.path.exists(p):
            t = jload(p)
            for st, v in t['stages'].items():
                trs.append({'dataset': d, 'stage': st, 'minutes': round(v['seconds'] / 60, 2), 'done': v['done'],
                            'where': v.get('where', 'user computer (4-CPU VM)')})
    trs = pd.DataFrame(trs)
    trs.to_csv(os.path.join(OUT, 'run_time_both.csv'), index=False)
    rep.append(md(trs, index=False) + '\n')

    with open(os.path.join(OUT, 'comparison_report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(rep))
    print('written', OUT)


if __name__ == '__main__':
    main()
