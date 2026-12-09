# -*- coding: utf-8 -*-
'''
train_eval_svm.py - RBF Support Vector Machine on the consolidated classes, with the same 25 features,
splits, NaN handling, ignored-pixel exclusion and confidence weights as the Random Forest and LightGBM.

Because kernel SVM training scales roughly quadratically with the number of samples, it is trained on a
class-stratified sample of the training split (config.TRAIN_PER_CLASS pixels per class; all pixels of
smaller classes), with class_weight='balanced' and confidence weights (1 / confidence level).
Features are standardised (scaler fitted on the full training split).

C and gamma are chosen on a class-stratified validation sample (macro F1). Evaluation uses ALL
validation and test pixels. Variants:
  svm        argmax of the one-vs-rest decision scores
  svm_tuned  per-class additive score offsets chosen on validation to maximise macro F1
The test split is never used for any choice.

Feature importance: permutation importance on validation (overall + class-wise); it is also the
ranking for Top-K (the RBF SVM has no built-in importance).

Output: SVM/<DATASET>/consolidated_classes/results_consolidated/
  models/ metrics/ confusion_matrices/ feature_importance/ top_k_results/ comparison/ predictions/ logs/
Usage, from SVM/<DATASET>/consolidated_classes:  python train_eval_svm.py
'''
import os
import sys
import time
import argparse
import platform
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'configuration'))
import config_svm as S  # noqa: E402
sys.path.insert(0, S.RF_CC)
sys.path.insert(0, os.path.join(S.RF_CC, 'evaluation'))
from cc_utils import (C, DIRS, CLASS_IDS, CLASS_NAMES, FEATURE_GROUP, GROUP_COLOR, SPLITS,  # noqa: E402
                      save_json, load_json, prepare_split)
from eval_utils import save_evaluation, plot_per_class  # noqa: E402
import feature_importance as FI  # noqa: E402
assert C.DATASET == S.DATASET

SUB = {k: os.path.join(S.RESULTS, k) for k in S.SUBDIRS}
POLLUTANTS = [n for n in CLASS_NAMES if n in ('Marine Debris', 'Oil Spill')]
METRICS = ['overall_accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_f1', 'mean_iou', 'cohen_kappa']
IDS = np.array(CLASS_IDS)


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


class SVMModel:
    '''Consolidated class ids from the one-vs-rest decision scores, with optional per-class offsets.'''

    def __init__(self, pipe, offsets=None):
        self.pipe = pipe
        self.b = np.zeros(len(IDS)) if offsets is None else np.asarray(offsets, dtype=float)

    def decision(self, X):
        return np.vstack([self.pipe.decision_function(X[i:i + S.PREDICT_CHUNK])
                          for i in range(0, len(X), S.PREDICT_CHUNK)])

    def predict(self, X):
        return IDS[np.argmax(self.decision(X) + self.b, axis=1)]


def stratified(y, per_class, seed):
    rng = np.random.default_rng(seed)
    idx = [rng.choice(np.flatnonzero(y == c), size=min(per_class, int((y == c).sum())), replace=False) for c in np.unique(y)]
    return np.sort(np.concatenate(idx))


def fit(X, y, w, Cval, gamma):
    pipe = Pipeline([('scaler', StandardScaler()), ('svc', SVC(kernel=S.KERNEL, C=Cval, gamma=gamma, class_weight='balanced',
                                                               decision_function_shape='ovr', cache_size=1000))])
    return pipe


def tune_offsets(dec, y, log):
    b = np.zeros(len(IDS))
    grid = np.linspace(-2, 2, 41)
    score = lambda bb: f1_score(y, IDS[np.argmax(dec + bb, 1)], labels=CLASS_IDS, average='macro', zero_division=0)  # noqa: E731
    best = start = score(b)
    for _ in range(3):
        changed = False
        for c in range(len(IDS)):
            for g in grid:
                bb = b.copy(); bb[c] = g
                s = score(bb)
                if s > best + 1e-6:
                    best, b, changed = s, bb, True
        if not changed:
            break
    log.info(f'tuned offsets {dict(zip(CLASS_NAMES, np.round(b, 2)))}: val macro F1 {start:.4f} -> {best:.4f}')
    return b, start, best


def evaluate(model, d, tag, log, dec_cache):
    res = {}
    for s in ['val', 'test']:
        pred = IDS[np.argmax(dec_cache[s] + model.b, axis=1)]
        assert set(np.unique(pred)) <= set(CLASS_IDS)
        ov, pc, cm = save_evaluation(d[s]['y'], pred, CLASS_IDS, CLASS_NAMES, s, SUB['confusion_matrices'], SUB['metrics'],
                                     f'{C.DATASET} {tag} (25 features, {s})', prefix=f'{tag}_')
        assert cm.shape == (len(CLASS_IDS), len(CLASS_IDS))
        plot_per_class(pc, f'{C.DATASET} {tag}, {s}: per-class scores', os.path.join(SUB['metrics'], f'{tag}_{s}_per_class_scores.png'))
        res[s] = (ov, pc, pred)
        log.info(f'{tag} {s}: OA {ov["overall_accuracy"]:.4f} macro F1 {ov["macro_f1"]:.4f} mIoU {ov["mean_iou"]:.4f} '
                 f'kappa {ov["cohen_kappa"]:.4f}\n{pc.to_string(index=False, float_format="%.4f")}\n{cm}')
    return res


def main(args):
    for p in SUB.values():
        os.makedirs(p, exist_ok=True)
    log = get_log('train_eval_svm')
    log.info('=' * 70)
    timing = {'dataset': C.DATASET, 'where': args.where, 'machine': {'cpus': os.cpu_count(), 'platform': platform.platform()}, 'stages': {}}
    t0 = time.time()
    d = {s: prepare_split(s) for s in SPLITS}
    tr, va = d['train'], d['val']
    itr = stratified(tr['y'], S.TRAIN_PER_CLASS, S.SEED)
    iva = stratified(va['y'], S.TUNE_VAL_PER_CLASS, S.SEED)
    Xs, ys, ws = tr['X'][itr], tr['y'][itr], tr['w'][itr]
    scaler_full = StandardScaler().fit(tr['X'])           # scaler on the FULL training split
    sample_info = {'train_pixels_total': int(len(tr['y'])), 'train_sample': int(len(itr)),
                   'train_sample_per_class': {CLASS_NAMES[CLASS_IDS.index(int(c))]: int(n) for c, n in zip(*np.unique(ys, return_counts=True))},
                   'val_tuning_sample': int(len(iva))}
    log.info(f'samples: {sample_info}')
    timing['stages']['load'] = round(time.time() - t0, 1)

    # ---- grid search on the validation sample
    t = time.time()
    rows = []
    for Cv in S.GRID_C:
        for g in S.GRID_GAMMA:
            ts = time.time()
            pipe = fit(None, None, None, Cv, g)
            pipe.steps[0] = ('scaler', scaler_full)
            pipe.named_steps['svc'].fit(scaler_full.transform(Xs), ys, sample_weight=ws)
            m = SVMModel(pipe)
            f = f1_score(va['y'][iva], m.predict(va['X'][iva]), labels=CLASS_IDS, average='macro', zero_division=0)
            rows.append({'C': Cv, 'gamma': g, 'val_sample_macro_f1': f, 'n_support_vectors': int(pipe.named_steps['svc'].n_support_.sum()),
                         'seconds': round(time.time() - ts, 1)})
            log.info(f'grid C={Cv} gamma={g}: val-sample macro F1 {f:.4f}, SV {rows[-1]["n_support_vectors"]}, {rows[-1]["seconds"]} s')
    grid = pd.DataFrame(rows)
    grid.to_csv(os.path.join(SUB['models'], 'grid_search_val.csv'), index=False)
    best = grid.sort_values(['val_sample_macro_f1', 'n_support_vectors'], ascending=[False, True]).iloc[0]
    Cb, gb = float(best.C), float(best.gamma)
    timing['stages']['grid_search'] = round(time.time() - t, 1)

    # ---- final model (same sample, chosen C / gamma)
    t = time.time()
    pipe = fit(None, None, None, Cb, gb)
    pipe.steps[0] = ('scaler', scaler_full)
    pipe.named_steps['svc'].fit(scaler_full.transform(Xs), ys, sample_weight=ws)
    fit_s = time.time() - t
    dump(pipe, os.path.join(SUB['models'], 'svm_all25.joblib'), compress=3)
    save_json({'features': C.FEATURES, 'classes': {int(k): v for k, v in C.CONSOLIDATED_CLASSES.items()}, 'kernel': S.KERNEL,
               'C': Cb, 'gamma': gb, 'class_weight': 'balanced', 'sample_weight': '1 / confidence level',
               'n_support_vectors': int(pipe.named_steps['svc'].n_support_.sum()), 'fit_seconds': round(fit_s, 1), **sample_info},
              os.path.join(SUB['models'], 'svm_all25_meta.json'))
    log.info(f'final SVM C={Cb} gamma={gb}, {pipe.named_steps["svc"].n_support_.sum()} support vectors, fit {fit_s:.0f} s')
    plain = SVMModel(pipe)
    dec = {}
    for s in ['val', 'test']:
        ts = time.time(); dec[s] = plain.decision(d[s]['X']); log.info(f'decision scores {s}: {dec[s].shape}, {time.time() - ts:.0f} s')
    agree = float((IDS[np.argmax(dec['test'][:20000], 1)] == pipe.predict(d['test']['X'][:20000])).mean())
    log.info(f'argmax(ovr scores) agrees with SVC.predict on {100 * agree:.2f}% of 20,000 test pixels')
    timing['stages']['final_fit_and_predict'] = round(time.time() - t, 1)

    t = time.time()
    res = {'svm': evaluate(plain, d, 'svm', log, dec)}
    b, v0, v1 = tune_offsets(dec['val'], va['y'], log)
    save_json({'score_offsets': dict(zip(CLASS_NAMES, b.tolist())), 'val_macro_f1_before': v0, 'val_macro_f1_after': v1,
               'tuned_on': 'validation split only'}, os.path.join(SUB['models'], 'score_offsets_tuned.json'))
    tuned = SVMModel(pipe, b)
    res['svm_tuned'] = evaluate(tuned, d, 'svm_tuned', log, dec)
    variant = 'svm_tuned' if res['svm_tuned']['val'][0]['macro_f1'] > res['svm']['val'][0]['macro_f1'] else 'svm'
    save_json({'map_variant': variant, 'chosen_by': 'validation macro F1'}, os.path.join(SUB['models'], 'map_variant.json'))
    out = d['test']['df'][['patch', 'row', 'col', 'label']].copy()
    out['pred'] = res[variant]['test'][2].astype(np.int16)
    out.to_hdf(os.path.join(SUB['predictions'], 'test_pixel_predictions.h5'), key='test', mode='w', format='table',
               min_itemsize={'patch': 40}, complib='blosc:zstd', complevel=5)
    timing['stages']['evaluate_and_tune'] = round(time.time() - t, 1)

    # ---- permutation importance on validation
    t = time.time()
    idx = FI.stratified_sample(va['y'], C.PERM_PER_CLASS, C.SEED)
    perm, cls, base = FI.permutation_importance(plain, va['X'][idx], va['y'][idx], CLASS_IDS, C.FEATURES, S.PERM_REPEATS, C.SEED)
    rank = perm.copy()
    rank['group'] = rank['feature'].map(FEATURE_GROUP)
    rank['perm_rank'] = rank['perm_importance_mean'].rank(ascending=False, method='first').astype(int)
    rank = rank.sort_values('perm_rank')
    rf_rank = pd.read_csv(os.path.join(DIRS['feature_importance'], 'feature_ranking.csv'))[['feature', 'mdi_rank', 'perm_rank']]
    rank = rank.merge(rf_rank.rename(columns={'mdi_rank': 'rf_mdi_rank', 'perm_rank': 'rf_perm_rank'}), on='feature')
    rank.to_csv(os.path.join(SUB['feature_importance'], 'feature_ranking_svm.csv'), index=False)
    cls.columns = CLASS_NAMES; cls.index.name = 'feature'
    cls.to_csv(os.path.join(SUB['feature_importance'], 'classwise_permutation_importance.csv'))
    from scipy.stats import spearmanr
    fd = SUB['feature_importance']; tt = f'{C.DATASET} SVM (consolidated)'
    FI.bar(rank, 'perm_importance_mean', 'perm_importance_std', FEATURE_GROUP, GROUP_COLOR, f'{tt}: permutation importance (validation)',
           'Drop in macro F1 when shuffled', os.path.join(fd, 'permutation_ranking_all25.png'))
    FI.bar(rank, 'perm_importance_mean', 'perm_importance_std', FEATURE_GROUP, GROUP_COLOR, f'{tt}: Top-5 features',
           'Drop in macro F1 when shuffled', os.path.join(fd, 'permutation_top5.png'), top=5)
    FI.bar(rank, 'perm_importance_mean', 'perm_importance_std', FEATURE_GROUP, GROUP_COLOR, f'{tt}: Top-10 features',
           'Drop in macro F1 when shuffled', os.path.join(fd, 'permutation_top10.png'), top=10)
    g = rank.groupby('group').agg(total=('perm_importance_mean', 'sum'), mean=('perm_importance_mean', 'mean')).reindex(list(GROUP_COLOR))
    g.to_csv(os.path.join(fd, 'feature_category_comparison.csv'))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, lab in zip(axs, ['total', 'mean'], ['Total permutation importance of the group', 'Mean per feature']):
        ax.bar(g.index, g[col], color=[GROUP_COLOR[i] for i in g.index])
        for x_, v in enumerate(g[col]):
            ax.text(x_, v, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
        ax.set_title(lab, fontsize=10); ax.tick_params(axis='x', rotation=15); ax.grid(axis='y', alpha=.3)
    fig.suptitle(f'{tt}: feature categories'); fig.tight_layout(); fig.savefig(os.path.join(fd, 'feature_category_comparison.png'), dpi=300); plt.close(fig)
    FI.heatmap(cls.loc[rank['feature']].values, list(rank['feature']), CLASS_NAMES, f'{tt}: class-wise permutation importance (drop in class F1, val)',
               os.path.join(fd, 'classwise_permutation_importance_heatmap.png'), 'Drop in class F1')
    save_json({'ranking_method': 'permutation importance on a class-stratified validation sample (drop in macro F1)',
               'val_sample_pixels': int(len(idx)), 'repeats': S.PERM_REPEATS,
               'spearman_vs_rf_mdi': float(spearmanr(rank['perm_rank'], rank['rf_mdi_rank'])[0]),
               'spearman_vs_rf_permutation': float(spearmanr(rank['perm_rank'], rank['rf_perm_rank'])[0]),
               'top5': list(rank.feature[:5]), 'top10': list(rank.feature[:10]),
               'top5_per_class': {c: cls[c].sort_values(ascending=False).head(5).round(4).to_dict() for c in CLASS_NAMES}},
              os.path.join(fd, 'feature_importance_summary.json'))
    log.info(f'ranking:\n{rank.to_string(index=False, float_format="%.4f")}')
    timing['stages']['feature_importance'] = round(time.time() - t, 1)

    # ---- top-k (permutation ranking on validation; C and gamma of the full model)
    t = time.time()
    order = list(rank['feature'])
    rows = [{'config': 'all_25', 'k': 25, 'split': s, **{m: res['svm'][s][0][m] for m in METRICS},
             **{f'f1_{p}': float(res['svm'][s][1].set_index('class_name').loc[p, 'f1']) for p in POLLUTANTS}} for s in ['val', 'test']]
    sets = {'all_25': C.FEATURES}
    for k in C.K_LIST:
        feats = order[:k]; cols = [C.FEATURES.index(f) for f in feats]; sets[f'top_{k}'] = feats
        kd = os.path.join(SUB['top_k_results'], f'top_{k}'); os.makedirs(kd, exist_ok=True)
        pk = Pipeline([('scaler', StandardScaler().fit(tr['X'][:, cols])),
                       ('svc', SVC(kernel=S.KERNEL, C=Cb, gamma=gb, class_weight='balanced', decision_function_shape='ovr', cache_size=1000))])
        ts = time.time()
        pk.named_steps['svc'].fit(pk.named_steps['scaler'].transform(Xs[:, cols]), ys, sample_weight=ws)
        dump(pk, os.path.join(SUB['models'], f'svm_top{k}.joblib'), compress=3)
        mk = SVMModel(pk)
        for s in ['val', 'test']:
            ov, pc, cm = save_evaluation(d[s]['y'], mk.predict(d[s]['X'][:, cols]), CLASS_IDS, CLASS_NAMES, s, kd, kd,
                                         f'{C.DATASET} SVM Top-{k} ({s})', plots=(s == 'test'))
            rows.append({'config': f'top_{k}', 'k': k, 'split': s, **{m: ov[m] for m in METRICS},
                         **{f'f1_{p}': float(pc.set_index('class_name').loc[p, 'f1']) for p in POLLUTANTS}})
        log.info(f'top{k} {feats}: {time.time() - ts:.0f} s, test macro F1 {rows[-1]["macro_f1"]:.4f}')
    tk = pd.DataFrame(rows).sort_values(['split', 'k'])
    tk.to_csv(os.path.join(SUB['top_k_results'], 'topk_overall_metrics.csv'), index=False)
    save_json(sets, os.path.join(SUB['top_k_results'], 'feature_sets.json'))
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, s in zip(axs, ['val', 'test']):
        r = tk[tk.split == s]
        for m in ['overall_accuracy', 'macro_f1', 'mean_iou', 'cohen_kappa'] + [f'f1_{p}' for p in POLLUTANTS]:
            ax.plot(r['k'], r[m], marker='o', label=m, ls='--' if m.startswith('f1_') else '-')
        ax.set_xticks(r['k']); ax.set_xlabel('K (features, permutation order)'); ax.set_title(s); ax.grid(alpha=.3)
    axs[0].set_ylabel('Score'); axs[1].legend(fontsize=8, loc='lower right')
    fig.suptitle(f'{C.DATASET} SVM: Top-K performance (K = 25 is the full model)')
    fig.tight_layout(); fig.savefig(os.path.join(SUB['top_k_results'], 'topk_performance_vs_k.png'), dpi=300); plt.close(fig)
    timing['stages']['top_k'] = round(time.time() - t, 1)

    # ---- comparison with Random Forest and LightGBM
    lg_m = os.path.join(S.LGBM_CC, 'results_consolidated', 'metrics')
    models = {'Random Forest': (DIRS['metrics'], '')}
    if os.path.exists(os.path.join(lg_m, 'lgbm_tuned_test_overall_metrics.json')):
        models['LightGBM (val-tuned)'] = (lg_m, 'lgbm_tuned_')
    cmp_rows, f1t = [], {}
    for s in ['val', 'test']:
        for name, (dd, pre) in models.items():
            ov = load_json(os.path.join(dd, f'{pre}{s}_overall_metrics.json'))
            cmp_rows.append({'model': name, 'split': s, **{m: ov[m] for m in METRICS}})
            if s == 'test':
                f1t[name] = pd.read_csv(os.path.join(dd, f'{pre}{s}_per_class_metrics.csv')).set_index('class_name')['f1']
        for v, nm in (('svm', 'SVM'), ('svm_tuned', 'SVM (val-tuned)')):
            cmp_rows.append({'model': nm, 'split': s, **{m: res[v][s][0][m] for m in METRICS}})
            if s == 'test':
                f1t[nm] = res[v][s][1].set_index('class_name')['f1']
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(os.path.join(SUB['comparison'], 'overall_comparison.csv'), index=False)
    f1t = pd.DataFrame(f1t).loc[CLASS_NAMES]
    f1t.to_csv(os.path.join(SUB['comparison'], 'per_class_f1_test.csv'))
    fig, ax = plt.subplots(figsize=(12, 4.5))
    x = np.arange(len(f1t)); wd = 0.8 / len(f1t.columns)
    for i, col in enumerate(f1t.columns):
        ax.bar(x + (i - (len(f1t.columns) - 1) / 2) * wd, f1t[col], wd, label=col)
    ax.set_xticks(x); ax.set_xticklabels([f'{n} *' if n in POLLUTANTS else n for n in f1t.index], rotation=20, ha='right')
    ax.set_ylim(0, 1.05); ax.set_ylabel('F1 (test)'); ax.grid(axis='y', alpha=.3); ax.legend(fontsize=8)
    ax.set_title(f'{C.DATASET}: per-class test F1 by model (* pollutant classes)')
    fig.tight_layout(); fig.savefig(os.path.join(SUB['comparison'], 'per_class_f1_test.png'), dpi=300); plt.close(fig)
    with open(os.path.join(SUB['comparison'], 'svm_comparison_report.md'), 'w', encoding='utf-8') as f:
        f.write(f'# {C.DATASET}: SVM vs Random Forest vs LightGBM (consolidated classes)\n\n')
        f.write(f'SVM: RBF kernel, C = {Cb}, gamma = {gb}, trained on {len(itr):,} of {len(tr["y"]):,} training pixels '
                f'(class-stratified, max {S.TRAIN_PER_CLASS} per class). Evaluated on all validation and test pixels.\n\n')
        f.write('## Overall\n\n' + cmp.to_markdown(index=False, floatfmt='.4f') + '\n\n')
        f.write('## Per-class F1 (test)\n\n' + f1t.to_markdown(floatfmt='.4f') + '\n\n')
        f.write('## SVM Top-K\n\n' + tk.to_markdown(index=False, floatfmt='.4f') + '\n')
    timing['stages']['total'] = round(time.time() - t0, 1)
    save_json(timing, os.path.join(SUB['logs'], 'timing_train_eval.json'))
    log.info(f'done in {time.time() - t0:.0f} s\n{cmp.to_string(index=False, float_format="%.4f")}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--where', default='')
    main(p.parse_args())
