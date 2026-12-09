# -*- coding: utf-8 -*-
'''
train_eval_lightgbm.py - LightGBM on the consolidated classes, with exactly the same 25 features,
splits, NaN handling, ignored-pixel exclusion and confidence weights as the Random Forest
(cc_utils.prepare_split), so the two models are directly comparable.

Model: multiclass gradient boosting with confidence weights (1 / confidence level) x class weights,
early stopping on validation macro F1 (patience 100 rounds). Two class-weighting rules are fitted and
the one with the higher validation macro F1 is kept: 'balanced' (n / (K * n_class), the RF's rule) and
'sqrt' (its square root, a softer rebalancing). Fixed seeds, deterministic=True.

Variants reported:
  lgbm        argmax of the predicted probabilities
  lgbm_tuned  per-class probability weights chosen on VALIDATION to maximise macro F1
              (coordinate ascent); the test split is never used for tuning

Also: gain importance (primary ranking) + permutation importance on validation (overall and
class-wise), Top-K (K = config.K_LIST, ranked by gain) and a comparison with the RF results.

Output: LightGBM/<DATASET>/consolidated_classes/results_consolidated/
  models/       lgbm_all25.txt (+ _meta.json, class_weights_tuned.json), lgbm_top<k>.txt
  metrics/      {val,test}_{lgbm,lgbm_tuned}_* metrics (JSON/CSV/TXT), dataset summary
  confusion_matrices/  counts, row- and column-normalised CSV + 300 dpi PNG
  feature_importance/  gain + permutation ranking, Top-5/10, category, class-wise
  top_k_results/       per-K metrics + comparison tables and plots
  comparison_with_rf/  RF vs LightGBM vs LightGBM-tuned, overall and per class
  predictions/         test_pixel_predictions.h5 (for the map consistency check)
  logs/                log + timing.json
Inputs (read only): Random Forest/<DATASET>/consolidated_classes/ (feature table, class mapping,
helpers, RF results). Usage, from LightGBM/<DATASET>/consolidated_classes:
  python train_eval_lightgbm.py [--threads N]
'''
import os
import sys
import time
import json
import argparse
import platform
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'configuration'))
import config_lightgbm as L  # noqa: E402
sys.path.insert(0, L.RF_CC)                                 # shared helpers + feature table of the RF experiment
sys.path.insert(0, os.path.join(L.RF_CC, 'evaluation'))
from cc_utils import (C, DIRS, CLASS_IDS, CLASS_NAMES, FEATURE_GROUP, GROUP_COLOR, SPLITS,  # noqa: E402
                      save_json, load_json, prepare_split)
from eval_utils import save_evaluation, plot_per_class  # noqa: E402
import feature_importance as FI  # noqa: E402
assert C.DATASET == L.DATASET, (C.DATASET, L.DATASET)

OUT = L.RESULTS
SUB = {k: os.path.join(OUT, k) for k in L.SUBDIRS}
POLLUTANTS = [n for n in CLASS_NAMES if n in ('Marine Debris', 'Oil Spill')]
METRICS = ['overall_accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_f1', 'mean_iou', 'cohen_kappa']

PARAMS, MAX_ROUNDS, EARLY_STOP, WEIGHTINGS = L.PARAMS, L.MAX_ROUNDS, L.EARLY_STOP, L.WEIGHTINGS


def get_log(name):
    import logging
    lg = logging.getLogger(name)
    if not lg.handlers:
        lg.setLevel(logging.INFO); lg.propagate = False
        fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        for h in (logging.FileHandler(os.path.join(SUB['logs'], name + '.log'), mode='a', encoding='utf-8'),
                  logging.StreamHandler(sys.stdout)):
            h.setFormatter(fmt); lg.addHandler(h)
    return lg


class LGBMModel:
    '''Predicts consolidated class ids from a LightGBM booster, optionally with per-class probability weights.'''

    def __init__(self, booster, weights=None):
        self.booster = booster
        self.ids = np.array(CLASS_IDS)
        self.w = np.ones(len(CLASS_IDS)) if weights is None else np.asarray(weights, dtype=float)

    def predict_proba(self, X):
        return self.booster.predict(X, num_iteration=self.booster.best_iteration or None)

    def predict(self, X):
        return self.ids[np.argmax(self.predict_proba(X) * self.w, axis=1)]


def class_weights(y, rule):
    ids, n = np.unique(y, return_counts=True)
    cw = {i: len(y) / (len(ids) * c) for i, c in zip(ids, n)}
    if rule == 'sqrt':
        cw = {i: v ** 0.5 for i, v in cw.items()}
    return np.array([cw[v] for v in y])


def macro_f1_eval(preds, data):
    y = data.get_label().astype(int)
    p = preds.reshape(len(y), -1) if preds.ndim == 2 else preds.reshape(-1, len(y)).T
    return 'macro_f1', f1_score(y, p.argmax(1), average='macro', zero_division=0), True


def train(d, cols, threads, log, name, rule):
    K = len(CLASS_IDS)
    enc = {c: i for i, c in enumerate(CLASS_IDS)}
    tr, va = d['train'], d['val']
    ytr = np.vectorize(enc.get)(tr['y']); yva = np.vectorize(enc.get)(va['y'])
    dtr = lgb.Dataset(tr['X'][:, cols], ytr, weight=class_weights(tr['y'], rule) * tr['w'], free_raw_data=False)
    dva = lgb.Dataset(va['X'][:, cols], yva, reference=dtr)
    params = dict(PARAMS, num_class=K, num_threads=threads, metric='None')
    t = time.time()
    booster = lgb.train(params, dtr, num_boost_round=MAX_ROUNDS, valid_sets=[dva], valid_names=['val'], feval=macro_f1_eval,
                        callbacks=[lgb.early_stopping(EARLY_STOP, first_metric_only=True, verbose=False), lgb.log_evaluation(0)])
    sec = time.time() - t
    log.info(f'{name} ({rule}): best iteration {booster.best_iteration} of {booster.current_iteration()}, '
             f'val macro F1 {booster.best_score["val"]["macro_f1"]:.4f}, {sec:.0f} s')
    return booster, sec


def tune_weights(proba, y, log):
    '''Per-class probability weights maximising macro F1 on the given (validation) data.'''
    ids = np.array(CLASS_IDS)
    w = np.ones(len(ids))
    grid = np.geomspace(0.2, 10, 41)
    score = lambda ww: f1_score(y, ids[np.argmax(proba * ww, 1)], labels=CLASS_IDS, average='macro', zero_division=0)  # noqa: E731
    best = score(w)
    start = best
    for _ in range(3):
        changed = False
        for c in range(len(ids)):
            for g in grid:
                ww = w.copy(); ww[c] = g
                s = score(ww)
                if s > best + 1e-6:
                    best, w, changed = s, ww, True
        if not changed:
            break
    log.info(f'tuned class weights {dict(zip(CLASS_NAMES, np.round(w, 3)))}: val macro F1 {start:.4f} -> {best:.4f}')
    return w, start, best


def evaluate(model, d, tag, log):
    res = {}
    for s in ['val', 'test']:
        pred = model.predict(d[s]['X'])
        assert set(np.unique(pred)) <= set(CLASS_IDS)
        ov, pc, cm = save_evaluation(d[s]['y'], pred, CLASS_IDS, CLASS_NAMES, s, SUB['confusion_matrices'],
                                     SUB['metrics'], f'{C.DATASET} {tag} (25 features, {s})', prefix=f'{tag}_')
        assert cm.shape == (len(CLASS_IDS), len(CLASS_IDS))
        plot_per_class(pc, f'{C.DATASET} {tag}, {s}: per-class scores', os.path.join(SUB['metrics'], f'{tag}_{s}_per_class_scores.png'))
        res[s] = (ov, pc, pred)
        log.info(f'{tag} {s}: OA {ov["overall_accuracy"]:.4f} macro F1 {ov["macro_f1"]:.4f} mIoU {ov["mean_iou"]:.4f} '
                 f'kappa {ov["cohen_kappa"]:.4f}\n{pc.to_string(index=False, float_format="%.4f")}\n{cm}')
    return res


def category_plot(rank, path, title):
    g = rank.groupby('group').agg(gain_sum=('gain', 'sum'), gain_mean=('gain', 'mean'),
                                  perm_mean=('perm_importance_mean', 'mean')).reindex(list(GROUP_COLOR))
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, lab in zip(axs, ['gain_sum', 'gain_mean', 'perm_mean'],
                            ['Total gain share of the group', 'Mean gain share per feature',
                             'Mean permutation importance per feature\n(drop in val macro F1)']):
        ax.bar(g.index, g[col], color=[GROUP_COLOR[i] for i in g.index])
        for x_, v in enumerate(g[col]):
            ax.text(x_, v, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
        ax.set_title(lab, fontsize=10); ax.tick_params(axis='x', rotation=15); ax.grid(axis='y', alpha=.3)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)
    return g


def main(args):
    for p in SUB.values():
        os.makedirs(p, exist_ok=True)
    log = get_log('train_eval_lightgbm')
    log.info('=' * 70)
    log.info(f'{C.DATASET} LightGBM, lightgbm {lgb.__version__}, params {PARAMS}')
    timing = {'dataset': C.DATASET, 'machine': {'cpus': os.cpu_count(), 'platform': platform.platform()},
              'where': args.where, 'stages': {}}
    t0 = time.time()
    d = {s: prepare_split(s) for s in SPLITS}
    for s in SPLITS:
        assert d[s]['X'].shape[1] == 25 and np.isfinite(d[s]['X']).all()
    save_json({s: {'pixels_used': int(len(d[s]['y'])), 'ignored_pixels_excluded': d[s]['n_ignored']} for s in SPLITS},
              os.path.join(SUB['metrics'], 'dataset_summary.json'))
    timing['stages']['load'] = round(time.time() - t0, 1)

    # ---- full model
    t = time.time()
    fits = {r: train(d, list(range(25)), args.threads, log, 'all25', r) for r in WEIGHTINGS}
    rule = max(fits, key=lambda r: fits[r][0].best_score['val']['macro_f1'])
    booster, fit_s = fits[rule]
    save_json({r: {'best_iteration': b.best_iteration, 'val_macro_f1': b.best_score['val']['macro_f1'], 'fit_seconds': round(sec, 1)}
               for r, (b, sec) in fits.items()} | {'chosen': rule, 'chosen_by': 'validation macro F1'},
              os.path.join(SUB['models'], 'class_weighting_selection.json'))
    log.info(f'class weighting chosen on validation: {rule}')
    booster.save_model(os.path.join(SUB['models'], 'lgbm_all25.txt'), num_iteration=booster.best_iteration)
    save_json({'features': C.FEATURES, 'classes': {int(k): v for k, v in C.CONSOLIDATED_CLASSES.items()},
               'params': PARAMS, 'class_weighting': rule, 'max_rounds': MAX_ROUNDS, 'early_stopping': f'{EARLY_STOP} rounds on val macro F1',
               'best_iteration': booster.best_iteration, 'fit_seconds': round(fit_s, 1),
               'lightgbm_version': lgb.__version__}, os.path.join(SUB['models'], 'lgbm_all25_meta.json'))
    timing['stages']['train_full'] = round(time.time() - t, 1)

    t = time.time()
    plain = LGBMModel(booster)
    res = {'lgbm': evaluate(plain, d, 'lgbm', log)}
    w, v0, v1 = tune_weights(plain.predict_proba(d['val']['X']), d['val']['y'], log)
    save_json({'class_weights': dict(zip(CLASS_NAMES, w.tolist())), 'val_macro_f1_before': v0, 'val_macro_f1_after': v1,
               'tuned_on': 'validation split only'}, os.path.join(SUB['models'], 'class_weights_tuned.json'))
    tuned = LGBMModel(booster, w)
    res['lgbm_tuned'] = evaluate(tuned, d, 'lgbm_tuned', log)
    best_variant = 'lgbm_tuned' if res['lgbm_tuned']['val'][0]['macro_f1'] > res['lgbm']['val'][0]['macro_f1'] else 'lgbm'
    save_json({'map_variant': best_variant, 'chosen_by': 'validation macro F1'}, os.path.join(SUB['models'], 'map_variant.json'))
    out = d['test']['df'][['patch', 'row', 'col', 'label']].copy()
    out['pred'] = res[best_variant]['test'][2].astype(np.int16)
    out.to_hdf(os.path.join(SUB['predictions'], 'test_pixel_predictions.h5'), key='test', mode='w', format='table',
               min_itemsize={'patch': 40}, complib='blosc:zstd', complevel=5)
    timing['stages']['evaluate_and_tune'] = round(time.time() - t, 1)

    # ---- feature importance
    t = time.time()
    gain = booster.feature_importance('gain', iteration=booster.best_iteration)
    rank = pd.DataFrame({'feature': C.FEATURES, 'gain': gain / gain.sum(),
                         'split_count': booster.feature_importance('split', iteration=booster.best_iteration)})
    va = d['val']
    idx = FI.stratified_sample(va['y'], C.PERM_PER_CLASS, C.SEED)
    perm, cls, base = FI.permutation_importance(plain, va['X'][idx], va['y'][idx], CLASS_IDS, C.FEATURES, C.PERM_REPEATS, C.SEED)
    rank = rank.merge(perm, on='feature')
    rank['group'] = rank['feature'].map(FEATURE_GROUP)
    rank['gain_rank'] = rank['gain'].rank(ascending=False, method='first').astype(int)
    rank['perm_rank'] = rank['perm_importance_mean'].rank(ascending=False, method='first').astype(int)
    rank = rank.sort_values('gain_rank')
    rf_rank = pd.read_csv(os.path.join(DIRS['feature_importance'], 'feature_ranking.csv'))[['feature', 'mdi_rank']]
    rank = rank.merge(rf_rank.rename(columns={'mdi_rank': 'rf_mdi_rank'}), on='feature')
    rank.to_csv(os.path.join(SUB['feature_importance'], 'feature_ranking_lightgbm.csv'), index=False)
    cls.columns = CLASS_NAMES; cls.index.name = 'feature'
    cls.to_csv(os.path.join(SUB['feature_importance'], 'classwise_permutation_importance.csv'))
    from scipy.stats import spearmanr
    fd = SUB['feature_importance']; tt = f'{C.DATASET} LightGBM (consolidated)'
    FI.bar(rank, 'gain', None, FEATURE_GROUP, GROUP_COLOR, f'{tt}: gain importance, all 25 features', 'Share of total gain', os.path.join(fd, 'gain_ranking_all25.png'))
    FI.bar(rank, 'gain', None, FEATURE_GROUP, GROUP_COLOR, f'{tt}: Top-5 features (gain)', 'Share of total gain', os.path.join(fd, 'gain_top5.png'), top=5)
    FI.bar(rank, 'gain', None, FEATURE_GROUP, GROUP_COLOR, f'{tt}: Top-10 features (gain)', 'Share of total gain', os.path.join(fd, 'gain_top10.png'), top=10)
    FI.bar(rank, 'perm_importance_mean', 'perm_importance_std', FEATURE_GROUP, GROUP_COLOR, f'{tt}: permutation importance (validation)',
           'Drop in macro F1 when shuffled', os.path.join(fd, 'permutation_ranking_all25.png'))
    category_plot(rank, os.path.join(fd, 'feature_category_comparison.png'), f'{tt}: feature categories').to_csv(
        os.path.join(fd, 'feature_category_comparison.csv'))
    FI.heatmap(cls.loc[rank['feature']].values, list(rank['feature']), CLASS_NAMES,
               f'{tt}: class-wise permutation importance (drop in class F1, val)',
               os.path.join(fd, 'classwise_permutation_importance_heatmap.png'), 'Drop in class F1')
    save_json({'ranking_method': 'LightGBM gain (train) = primary; permutation on val = validation',
               'spearman_gain_vs_permutation': float(spearmanr(rank['gain'], rank['perm_importance_mean'])[0]),
               'spearman_gain_vs_rf_mdi_rank': float(spearmanr(rank['gain_rank'], rank['rf_mdi_rank'])[0]),
               'top5_gain': list(rank.feature[:5]), 'top10_gain': list(rank.feature[:10]),
               'top5_per_class_permutation': {c: cls[c].sort_values(ascending=False).head(5).round(4).to_dict() for c in CLASS_NAMES}},
              os.path.join(fd, 'feature_importance_summary.json'))
    log.info(f'feature ranking:\n{rank.to_string(index=False, float_format="%.4f")}')
    timing['stages']['feature_importance'] = round(time.time() - t, 1)

    # ---- top-k (ranking from gain of the full model; val for comparison, test reported)
    t = time.time()
    order = list(rank['feature'])
    rows = [{'config': 'all_25', 'k': 25, 'split': s, 'best_iteration': booster.best_iteration,
             'fit_seconds': round(fit_s, 1), **{m: res['lgbm'][s][0][m] for m in METRICS},
             **{f'f1_{p}': float(res['lgbm'][s][1].set_index('class_name').loc[p, 'f1']) for p in POLLUTANTS}}
            for s in ['val', 'test']]
    sets = {'all_25': C.FEATURES}
    for k in C.K_LIST:
        feats = order[:k]; cols = [C.FEATURES.index(f) for f in feats]; sets[f'top_{k}'] = feats
        kd = os.path.join(SUB['top_k_results'], f'top_{k}'); os.makedirs(kd, exist_ok=True)
        bk, sec = train(d, cols, args.threads, log, f'top{k}', rule)
        bk.save_model(os.path.join(SUB['models'], f'lgbm_top{k}.txt'), num_iteration=bk.best_iteration)
        mk = LGBMModel(bk)
        for s in ['val', 'test']:
            ov, pc, cm = save_evaluation(d[s]['y'], mk.predict(d[s]['X'][:, cols]), CLASS_IDS, CLASS_NAMES, s, kd, kd,
                                         f'{C.DATASET} LightGBM Top-{k} ({s})', plots=(s == 'test'))
            rows.append({'config': f'top_{k}', 'k': k, 'split': s, 'best_iteration': bk.best_iteration, 'fit_seconds': round(sec, 1),
                         **{m: ov[m] for m in METRICS},
                         **{f'f1_{p}': float(pc.set_index('class_name').loc[p, 'f1']) for p in POLLUTANTS}})
    tk = pd.DataFrame(rows).sort_values(['split', 'k'])
    tk.to_csv(os.path.join(SUB['top_k_results'], 'topk_overall_metrics.csv'), index=False)
    save_json(sets, os.path.join(SUB['top_k_results'], 'feature_sets.json'))
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, s in zip(axs, ['val', 'test']):
        r = tk[tk.split == s]
        for m in ['overall_accuracy', 'macro_f1', 'mean_iou', 'cohen_kappa'] + [f'f1_{p}' for p in POLLUTANTS]:
            ax.plot(r['k'], r[m], marker='o', label=m, ls='--' if m.startswith('f1_') else '-')
        ax.set_xticks(r['k']); ax.set_xlabel('K (features, gain order)'); ax.set_title(s); ax.grid(alpha=.3)
    axs[0].set_ylabel('Score'); axs[1].legend(fontsize=8, loc='lower right')
    fig.suptitle(f'{C.DATASET} LightGBM: Top-K performance (K = 25 is the full model)')
    fig.tight_layout(); fig.savefig(os.path.join(SUB['top_k_results'], 'topk_performance_vs_k.png'), dpi=300); plt.close(fig)
    timing['stages']['top_k'] = round(time.time() - t, 1)

    # ---- comparison with the Random Forest
    cmp_rows, pcs = [], {}
    for s in ['val', 'test']:
        rf_ov = load_json(os.path.join(DIRS['metrics'], f'{s}_overall_metrics.json'))
        cmp_rows.append({'model': 'Random Forest', 'split': s, **{m: rf_ov[m] for m in METRICS}})
        for v in ['lgbm', 'lgbm_tuned']:
            cmp_rows.append({'model': {'lgbm': 'LightGBM', 'lgbm_tuned': 'LightGBM (val-tuned class weights)'}[v], 'split': s,
                             **{m: res[v][s][0][m] for m in METRICS}})
        pcs[s] = pd.concat({'Random Forest': pd.read_csv(os.path.join(DIRS['metrics'], f'{s}_per_class_metrics.csv')).set_index('class_name'),
                            'LightGBM': res['lgbm'][s][1].set_index('class_name'),
                            'LightGBM (val-tuned)': res['lgbm_tuned'][s][1].set_index('class_name')}, axis=1)
    cmp = pd.DataFrame(cmp_rows)
    cd = SUB['comparison_with_rf']
    cmp.to_csv(os.path.join(cd, 'overall_rf_vs_lightgbm.csv'), index=False)
    for s in ['val', 'test']:
        t2 = pcs[s].xs('f1', axis=1, level=1).join(pcs[s].xs('iou', axis=1, level=1), lsuffix='_F1', rsuffix='_IoU')
        t2.to_csv(os.path.join(cd, f'per_class_rf_vs_lightgbm_{s}.csv'))
    f1t = pcs['test'].xs('f1', axis=1, level=1)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(f1t)); wd = 0.27
    for i, col in enumerate(f1t.columns):
        ax.bar(x + (i - 1) * wd, f1t[col], wd, label=col)
        for xi, v in zip(x, f1t[col]):
            ax.text(xi + (i - 1) * wd, v + .01, f'{v:.2f}', ha='center', fontsize=7, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([f'{n} *' if n in POLLUTANTS else n for n in f1t.index], rotation=20, ha='right')
    ax.set_ylim(0, 1.12); ax.set_ylabel('F1 (test)'); ax.grid(axis='y', alpha=.3); ax.legend(fontsize=8)
    ax.set_title(f'{C.DATASET}: per-class test F1, Random Forest vs LightGBM (* pollutant classes)')
    fig.tight_layout(); fig.savefig(os.path.join(cd, 'per_class_f1_test_rf_vs_lightgbm.png'), dpi=300); plt.close(fig)
    rf_tk = pd.read_csv(os.path.join(DIRS['top_k_results'], 'comparison', 'topk_overall_metrics.csv'))
    both = tk[['config', 'split', 'macro_f1', 'mean_iou']].merge(rf_tk[['config', 'split', 'macro_f1', 'mean_iou']],
                                                                on=['config', 'split'], suffixes=('_lgbm', '_rf'))
    both.to_csv(os.path.join(cd, 'topk_rf_vs_lightgbm.csv'), index=False)
    with open(os.path.join(cd, 'rf_vs_lightgbm_report.md'), 'w', encoding='utf-8') as f:
        f.write(f'# {C.DATASET}: Random Forest vs LightGBM (consolidated classes)\n\n'
                'Same 25 features, splits, preprocessing and weights. "val-tuned" multiplies the class probabilities by '
                'per-class weights chosen on the validation split only.\n\n## Overall\n\n')
        f.write(cmp.to_markdown(index=False, floatfmt='.4f') + '\n\n')
        for s in ['val', 'test']:
            f.write(f'## Per-class F1 / IoU ({s})\n\n' + pd.read_csv(os.path.join(cd, f'per_class_rf_vs_lightgbm_{s}.csv'), index_col=0)
                    .to_markdown(floatfmt='.4f') + '\n\n')
        f.write('## Top-K (macro F1, mIoU)\n\n' + both.to_markdown(index=False, floatfmt='.4f') + '\n\n')
        f.write(f'Map variant (chosen on validation macro F1): {best_variant}. Tuned class weights: '
                f'{dict(zip(CLASS_NAMES, np.round(w, 3)))}\n')
    timing['stages']['total_train_eval'] = round(time.time() - t0, 1)
    save_json(timing, os.path.join(SUB['logs'], 'timing_train_eval.json'))
    log.info(f'done in {time.time() - t0:.0f} s\n{cmp.to_string(index=False, float_format="%.4f")}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--threads', type=int, default=os.cpu_count())
    p.add_argument('--where', default='', help='free-text note on the machine, stored in timing')
    main(p.parse_args())
