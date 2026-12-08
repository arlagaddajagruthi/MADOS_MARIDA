# -*- coding: utf-8 -*-
'''
train_eval_consolidated.py - trains the existing Random Forest pipeline (StandardScaler + RF with the
hyper-parameters, class_weight='balanced_subsample', random_state and confidence-based sample weights of
the existing random_forest/train_eval.py) on the CONSOLIDATED classes, evaluates it on val and test,
and computes feature importance (MDI on train, permutation on val; test is never used for selection).

Resumable: with --budget the script stops cleanly and continues from its checkpoints in the next call.

Outputs (results_consolidated/):
  models/rf_consolidated_all25.joblib (+ _meta.json)
  metrics/dataset_preparation_summary.json, {train,val,test}_overall_metrics.json, *_per_class_metrics.csv,
          *_classification_report.txt, *_per_class_scores.png, summary_overall_by_split.csv
  confusion_matrices/{val,test}_confusion_matrix_{counts,row_normalized_pct,col_normalized_pct}.csv/.png
  feature_importance/feature_ranking.csv, MDI / permutation / class-wise tables and plots
  predictions/test_pixel_predictions.h5
'''
import os
import sys
import time
import random
import argparse
import numpy as np
import pandas as pd
from joblib import dump, load

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'evaluation'))
from cc_utils import (C, DIRS, SPLITS, CLASS_IDS, CLASS_NAMES, FEATURE_GROUP, GROUP_COLOR, WORK,  # noqa: E402
                      Budget, get_logger, save_json, load_json, prepare_split, fit_rf_resumable,
                      predict_resumable)
from eval_utils import save_evaluation, plot_per_class, compute_metrics  # noqa: E402
import feature_importance as FI  # noqa: E402
import dataset_io as D  # noqa: E402

random.seed(C.SEED)
np.random.seed(C.SEED)
MODEL_PATH = os.path.join(DIRS['models'], 'rf_consolidated_all25.joblib')


def leakage_checks(data, log):
    res = {}
    listed = {s: set(D.list_split(s)) for s in SPLITS}
    used = {s: set(data[s]['df']['patch'].unique()) for s in SPLITS}
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        res[f'split_lists_overlap_{a}_{b}'] = len(listed[a] & listed[b])
        res[f'patches_overlap_{a}_{b}'] = len(used[a] & used[b])
        assert not (listed[a] & listed[b]), f'patch in both {a} and {b}'
    for s in SPLITS:
        assert used[s] <= listed[s], f'{s}: pixels from patches outside the {s} list'
        keys = data[s]['df'][['patch', 'row', 'col']]
        res[f'duplicate_pixel_keys_{s}'] = int(keys.duplicated().sum())
        assert res[f'duplicate_pixel_keys_{s}'] == 0
    scenes = {s: {D.scene_of(p) for p in listed[s]} for s in SPLITS}
    res['acquisitions_shared_train_test (official patch-level split, informational)'] = len(scenes['train'] & scenes['test'])
    res['scaler_and_rf_fitted_on'] = 'train only (sklearn Pipeline)'
    res['feature_selection_uses'] = 'train (MDI) and val (permutation); never test'
    log.info(f'Leakage checks passed: {res}')
    return res


def permutation_resumable(model, X, y, budget, log):
    '''Permutation importance on the val sample, one feature at a time with a checkpoint per feature.'''
    rng = np.random.default_rng(C.SEED)
    d = os.path.join(WORK, 'permutation'); os.makedirs(d, exist_ok=True)
    from sklearn.metrics import f1_score
    base_cls = f1_score(y, model.predict(X), labels=CLASS_IDS, average=None, zero_division=0)
    for j, f in enumerate(C.FEATURES):
        p = os.path.join(d, f'{j:02d}.npz')
        perms = [rng.permutation(len(X)) for _ in range(C.PERM_REPEATS)]   # same draws whether resumed or not
        if os.path.exists(p):
            continue
        budget.check(25)
        drops = np.zeros((C.PERM_REPEATS, len(CLASS_IDS)))
        for r in range(C.PERM_REPEATS):
            Xp = X.copy()
            Xp[:, j] = X[perms[r], j]
            drops[r] = base_cls - f1_score(y, model.predict(Xp), labels=CLASS_IDS, average=None, zero_division=0)
        np.savez(p, drops=drops)
    allp = np.stack([np.load(os.path.join(d, f'{j:02d}.npz'))['drops'] for j in range(len(C.FEATURES))])  # (F, R, K)
    macro = allp.mean(2)
    overall = pd.DataFrame({'feature': C.FEATURES, 'perm_importance_mean': macro.mean(1),
                            'perm_importance_std': macro.std(1)})
    classwise = pd.DataFrame(allp.mean(1), index=C.FEATURES, columns=CLASS_NAMES)
    return overall, classwise, float(base_cls.mean())


def main(args, budget=None):
    budget = budget or Budget(0)
    log = get_logger('03_train_eval')
    log.info('=' * 70)
    log.info(f'{C.DATASET}: consolidated classes {C.CONSOLIDATED_CLASSES}')
    data = {s: prepare_split(s) for s in SPLITS}
    prep_path = os.path.join(DIRS['metrics'], 'dataset_preparation_summary.json')
    if not os.path.exists(prep_path):
        prep = {'dataset': C.DATASET, 'features': C.FEATURES, 'n_features': len(C.FEATURES),
                'classes': {int(k): v for k, v in C.CONSOLIDATED_CLASSES.items()}, 'ignore_id': C.IGNORE_ID}
        for s in SPLITS:
            d = data[s]
            assert d['X'].shape[1] == 25 and np.isfinite(d['X']).all()
            assert set(np.unique(d['y'])) <= set(CLASS_IDS)
            prep[s] = {'pixels_used': int(len(d['y'])), 'ignored_pixels_excluded': d['n_ignored'],
                       'nonfinite_values_replaced': d['nan_counts'], 'invalid_confidence_values': d['invalid_conf'],
                       'class_counts': {C.CONSOLIDATED_CLASSES[int(k)]: int(v) for k, v in zip(*np.unique(d['y'], return_counts=True))}}
            log.info(f'{s}: X {d["X"].shape}, ignored excluded {d["n_ignored"]:,}, '
                     f'non-finite replaced {sum(d["nan_counts"].values()):,}')
        prep['leakage_checks'] = leakage_checks(data, log)
        save_json(prep, prep_path)

    # ---------------------------------------------------------------- training
    tr = data['train']
    if os.path.exists(MODEL_PATH):
        model = load(MODEL_PATH)
    else:
        log.info(f'Training on {tr["X"].shape[0]:,} px x 25 features...')
        model, train_s = fit_rf_resumable('all25', tr['X'], tr['y'], tr['w'], budget, log)
        assert list(model.classes_) == CLASS_IDS, model.classes_
        dump(model, MODEL_PATH, compress=1)
        rfp = model.named_steps['rf'].get_params()
        save_json({'features': C.FEATURES, 'classes': {int(k): v for k, v in C.CONSOLIDATED_CLASSES.items()},
                   'mapping_original_to_consolidated': {int(k): int(v) for k, v in C.MAPPING.items()},
                   'train_seconds': round(train_s, 1), 'n_train_pixels': int(len(tr['y'])),
                   'rf_params': {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in rfp.items()}},
                  MODEL_PATH.replace('.joblib', '_meta.json'))
        log.info(f'Training finished: {train_s:.1f} s of fitting; model saved to {MODEL_PATH}')

    # ---------------------------------------------------------------- evaluation
    summary = {}
    for s in ['val', 'test', 'train']:
        pred = predict_resumable(model, data[s]['X'], f'all25_{s}', budget)
        assert set(np.unique(pred)) <= set(CLASS_IDS), 'prediction outside the consolidated ids'
        if s == 'train':                              # overfitting check only
            ov, _, _ = compute_metrics(data[s]['y'], pred, CLASS_IDS, CLASS_NAMES)
            save_json(ov, os.path.join(DIRS['metrics'], 'train_overall_metrics.json'))
            summary[s] = ov
            continue
        ov, pc, cm = save_evaluation(data[s]['y'], pred, CLASS_IDS, CLASS_NAMES, s, DIRS['confusion_matrices'],
                                     DIRS['metrics'], f'{C.DATASET} RF (25 features, {s})')
        assert cm.shape == (len(CLASS_IDS), len(CLASS_IDS))
        plot_per_class(pc, f'{C.DATASET} RF, {s}: per-class scores', os.path.join(DIRS['metrics'], f'{s}_per_class_scores.png'))
        summary[s] = ov
        log.info(f'{s}: OA {ov["overall_accuracy"]:.4f}  macro F1 {ov["macro_f1"]:.4f}  mIoU {ov["mean_iou"]:.4f}  '
                 f'kappa {ov["cohen_kappa"]:.4f}\n{pc.to_string(index=False, float_format="%.4f")}\n'
                 f'confusion matrix {cm.shape}:\n{cm}')
        if s == 'test':
            out = data[s]['df'][['patch', 'row', 'col', 'orig_class', 'label']].copy()
            out['pred'] = pred.astype(np.int16)
            os.makedirs(WORK, exist_ok=True)
            tmp = os.path.join(WORK, 'test_pixel_predictions.h5')      # written locally, then copied
            if os.path.exists(tmp):
                os.remove(tmp)
            out.to_hdf(tmp, key='test', mode='w', format='table', min_itemsize={'patch': 40},
                       complib='blosc:zstd', complevel=5)
            import shutil
            shutil.copyfile(tmp, os.path.join(DIRS['predictions'], 'test_pixel_predictions.h5'))
    pd.DataFrame(summary).T.drop(columns='classes_without_support').to_csv(os.path.join(DIRS['metrics'], 'summary_overall_by_split.csv'))

    # ---------------------------------------------------------------- feature importance
    fi_dir = DIRS['feature_importance']
    mdi = pd.DataFrame({'feature': C.FEATURES, 'mdi': model.named_steps['rf'].feature_importances_})
    va = data['val']
    idx = FI.stratified_sample(va['y'], C.PERM_PER_CLASS, C.SEED)
    perm, cls, base = permutation_resumable(model, va['X'][idx], va['y'][idx], budget, log)
    rank = mdi.merge(perm, on='feature')
    rank['group'] = rank['feature'].map(FEATURE_GROUP)
    rank['mdi_rank'] = rank['mdi'].rank(ascending=False, method='first').astype(int)
    rank['perm_rank'] = rank['perm_importance_mean'].rank(ascending=False, method='first').astype(int)
    rank = rank.sort_values('mdi_rank')
    rank.to_csv(os.path.join(fi_dir, 'feature_ranking.csv'), index=False)
    from scipy.stats import spearmanr
    rho = float(spearmanr(rank['mdi'], rank['perm_importance_mean'])[0])
    cls.index.name = 'feature'
    cls.to_csv(os.path.join(fi_dir, 'classwise_permutation_importance.csv'))
    top_by_class = {c: cls[c].sort_values(ascending=False).head(5).round(4).to_dict() for c in CLASS_NAMES}
    save_json({'ranking_method': 'MDI (impurity, train split) = primary; permutation (val, drop in macro F1) = validation',
               'val_sample_pixels': int(len(idx)), 'perm_repeats': C.PERM_REPEATS, 'val_sample_macro_f1': base,
               'spearman_mdi_vs_permutation': rho,
               'top5_overlap_mdi_perm': len(set(rank.nsmallest(5, 'mdi_rank').feature) & set(rank.nsmallest(5, 'perm_rank').feature)),
               'top10_overlap_mdi_perm': len(set(rank.nsmallest(10, 'mdi_rank').feature) & set(rank.nsmallest(10, 'perm_rank').feature)),
               'top5_features_per_class_permutation': top_by_class},
              os.path.join(fi_dir, 'feature_importance_summary.json'))

    t = f'{C.DATASET} RF (consolidated)'
    FI.bar(rank, 'mdi', None, FEATURE_GROUP, GROUP_COLOR, f'{t}: impurity importance (MDI), all 25 features',
           'Mean decrease in impurity', os.path.join(fi_dir, 'mdi_ranking_all25.png'))
    FI.bar(rank, 'mdi', None, FEATURE_GROUP, GROUP_COLOR, f'{t}: Top-5 features (MDI)', 'Mean decrease in impurity',
           os.path.join(fi_dir, 'mdi_top5.png'), top=5)
    FI.bar(rank, 'mdi', None, FEATURE_GROUP, GROUP_COLOR, f'{t}: Top-10 features (MDI)', 'Mean decrease in impurity',
           os.path.join(fi_dir, 'mdi_top10.png'), top=10)
    FI.bar(rank, 'perm_importance_mean', 'perm_importance_std', FEATURE_GROUP, GROUP_COLOR,
           f'{t}: permutation importance (validation)', 'Drop in macro F1 when shuffled',
           os.path.join(fi_dir, 'permutation_ranking_all25.png'))
    g = FI.category_plot(rank, FEATURE_GROUP, GROUP_COLOR, f'{t}: feature categories',
                         os.path.join(fi_dir, 'feature_category_comparison.png'))
    g.to_csv(os.path.join(fi_dir, 'feature_category_comparison.csv'))
    FI.heatmap(cls.loc[rank['feature']].values, list(rank['feature']), CLASS_NAMES,
               f'{t}: class-wise permutation importance (drop in class F1, val)',
               os.path.join(fi_dir, 'classwise_permutation_importance_heatmap.png'), 'Drop in class F1')
    log.info(f'Feature ranking (MDI vs permutation, Spearman {rho:.3f}):\n{rank.to_string(index=False, float_format="%.4f")}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--budget', type=float, default=0, help='stop cleanly after this many seconds (0 = no limit)')
    a = p.parse_args()
    main(a, Budget(a.budget))
