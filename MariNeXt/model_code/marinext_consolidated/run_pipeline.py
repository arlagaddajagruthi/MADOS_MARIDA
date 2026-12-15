"""
Consolidated-class MariNeXt on MADOS: the 19-channel model (11 bands + 8 spectral indices) trained and evaluated on
the 6 consolidated classes of the Random Forest experiment (Marine Debris, Oil Spill, Algae, Water,
Sediment-Laden Water, Non-Pollutants).

Everything except the classes is the 19-channel pipeline in ../marinext_indices, imported unchanged: features,
normalisation, model (only the classifier has 6 instead of 15 outputs), training recipe, checkpoint selection,
8x TTA test. The 19-channel feature cache is reused read-only; only the label cubes are re-written.

Stages (in order; resumable; finished work is skipped):
  labels         validate the mapping, 15 -> 6 class label cubes, class distribution  -> class_distribution/
  model_summary  parameter counts, architecture                                       -> 03_model_architecture/
  train          run k (seed k - 1), as the 19-channel pipeline                       -> run_k/{logs,training,validation,checkpoints}
  test           best-val EMA (+ last-epoch EMA) on the untouched test split, 8x TTA  -> run_k/{test_evaluation,test_predictions,...}
  compare        consolidated MariNeXt vs 15-class MariNeXt (merged to 6 classes)
                 vs consolidated Random Forest, same test pixels                      -> 99_comparison/

Needs the cache of the 19-channel pipeline (stages "prepare features" already run):
  python run_pipeline.py --cache C:/PROJECT/cache_19ch --out ../../results_consolidated_19ch --runs 1
"""
import os, sys, json, glob, time, argparse, platform, hashlib, shutil
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
INDICES_DIR = os.path.join(os.path.dirname(HERE), 'marinext_indices')
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, INDICES_DIR)
sys.path.insert(0, HERE)                       # this folder's config.py / visualize.py shadow the 19-channel ones

import numpy as np
import pandas as pd
import config as C                             # 6-class config (must be imported before anything of marinext_indices)
import visualize as viz
from metrics import metrics_from_cm, overall_row, per_class_df
from data_prep import impute
import eval_utils as EU
import class_mapping

_spec = importlib.util.spec_from_file_location('marinext_indices_run_pipeline', os.path.join(INDICES_DIR, 'run_pipeline.py'))
P19 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(P19)     # Logger, hp_from_args, intermediate

STAGES = ['labels', 'model_summary', 'train', 'test', 'compare']
CLASS_IDS = sorted(C.CONSOLIDATED_CLASSES)
DEF = dict(
    baseline_19ch=os.path.join(REPO, 'MariNeXt', 'results_19ch_indices'),
    baseline_11band=os.path.join(REPO, 'MariNeXt', 'Test_Evaluation', 'five_runs'),
    rf_results=os.path.join(REPO, 'Random Forest', 'MADOS', 'consolidated_classes', 'results_consolidated'))


def feature_paths(cache, labels_cache, fs):
    p = {s: os.path.join(cache, f'features_{fs}_{s}.npy') for s in ['train', 'val', 'test']}
    p.update({f'labels_{s}': os.path.join(labels_cache, f'labels_{s}.npy') for s in ['train', 'val', 'test']})
    return p


def names(labels_cache, split):
    return [n for n in open(os.path.join(labels_cache, f'names_{split}.txt'), encoding='utf-8').read().split('\n') if n]


def write_config(args, out):
    d = os.path.join(out, '00_config'); os.makedirs(d, exist_ok=True)
    cfg = dict(command=' '.join(sys.argv), arguments=vars(args), feature_set=args.feature_set,
               features=C.FEATURE_SETS[args.feature_set], classes=C.CLASSES, original_classes=C.ORIGINAL_CLASSES,
               mapping_original_to_consolidated=C.MAPPING, class_distribution_for_loss=C.CLASS_DISTR.tolist(),
               training=P19.hp_from_args(args), run_seeds={k: C.RUN_SEEDS[k] for k in args.runs},
               python=platform.python_version(), platform=platform.platform())
    try:
        import torch
        cfg.update(torch=torch.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        pass
    code_hash = {}
    for f in sorted(glob.glob(os.path.join(HERE, '*.py'))) + [os.path.join(INDICES_DIR, n) for n in
                                                               ['engine.py', 'model.py', 'metrics.py', 'data_prep.py', 'spectral_indices.py']]:
        tag = ('' if os.path.dirname(f) == HERE else 'marinext_indices_') + os.path.basename(f)
        code_hash[tag] = hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]
        shutil.copy(f, os.path.join(d, 'code_snapshot_' + tag))
    cfg['code_sha256_16'] = code_hash
    json.dump(cfg, open(os.path.join(d, f'pipeline_config_{time.strftime("%Y%m%d_%H%M%S")}.json'), 'w', encoding='utf-8'),
              indent=2, default=str)


# ============================================================ stage: model summary
def model_summary(out, in_chans, fs, log):
    import torch
    from model import MariNeXt, count_parameters
    d = os.path.join(out, '03_model_architecture'); os.makedirs(d, exist_ok=True)
    m = MariNeXt(in_chans=in_chans, num_classes=C.NUM_CLASSES).eval()
    rows, total = count_parameters(m)
    pd.DataFrame(rows + [('TOTAL', total)], columns=['module', 'parameters']).to_csv(os.path.join(d, 'parameter_counts.csv'), index=False)
    with torch.no_grad():
        o = m(torch.zeros(1, in_chans, C.PATCH, C.PATCH))
    json.dump(dict(input_channels=in_chans, features=C.FEATURE_SETS[fs], num_classes=C.NUM_CLASSES, classes=C.CLASSES,
                   n_parameters=total, n_parameters_15_class_model=count_parameters(MariNeXt(in_chans=in_chans, num_classes=15))[1],
                   classifier='decode_head.cls_seg: Conv2d(256 -> %d, 1x1)' % C.NUM_CLASSES, logits_shape=list(o.shape)),
              open(os.path.join(d, 'model_summary.json'), 'w', encoding='utf-8'), indent=2)
    open(os.path.join(d, 'architecture.txt'), 'w', encoding='utf-8').write(str(m))
    log(f'model summary: {in_chans} input channels, {C.NUM_CLASSES} classes, {total:,} parameters')


# ============================================================ stage: test (one run)
def cm_to_arrays(cm):
    '''K x K confusion matrix -> (y_true, y_pred) with consolidated ids 1..K, for the RF-format evaluation.'''
    cm = np.asarray(cm, np.int64); k = cm.shape[0]
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing='ij')
    return np.repeat(i.ravel() + 1, cm.ravel()), np.repeat(j.ravel() + 1, cm.ravel())


def rf_format(cm, split, base_dir, title):
    y, p = cm_to_arrays(cm)
    ov, pc, cm2 = EU.save_evaluation(y, p, CLASS_IDS, C.CLASSES, split, os.path.join(base_dir, 'confusion_matrices'),
                                     os.path.join(base_dir, 'metrics'), title)
    assert (cm2 == cm).all()
    EU.plot_per_class(pc, f'{title}: per-class scores', os.path.join(base_dir, 'metrics', f'{split}_per_class_scores.png'))
    return ov


def test_run(out, cache, labels_cache, fs, run, seed, device, log, keep_resume=False):
    import torch
    from model import MariNeXt
    from engine import predict_split, write_evaluation
    rd = os.path.join(out, f'run_{run}')
    in_chans = len(C.FEATURE_SETS[fs]); fp = feature_paths(cache, labels_cache, fs)
    done = os.path.join(rd, 'test_evaluation', 'TEST_COMPLETE.json')
    if os.path.exists(done):
        log(f'run_{run}: test already complete'); return
    ck_best = os.path.join(rd, 'checkpoints', 'best_model_ema.pth')
    ck_final = os.path.join(rd, 'checkpoints', 'final_model_ema.pth')
    if not os.path.exists(ck_final):
        raise FileNotFoundError(f'run_{run}: training not finished ({ck_final} missing)')
    best_info = json.load(open(os.path.join(rd, 'training', 'TRAINING_COMPLETE.json')))
    tn = names(labels_cache, 'test'); vn = names(labels_cache, 'val')
    summary = dict(run=run, seed=seed, best_epoch=best_info['best_epoch'], test_patches=len(tn), classes=C.CLASSES)
    for tag, ck in [('best_val_ema', ck_best), ('final_epoch_ema', ck_final)]:
        model = MariNeXt(in_chans=in_chans, num_classes=C.NUM_CLASSES).to(device)
        model.load_state_dict(torch.load(ck, map_location=device)); model.eval()
        log(f'run_{run}: testing {tag} ({os.path.basename(ck)}) on {len(tn)} test patches, 8x TTA')
        r = predict_split(model, fp['test'], fp['labels_test'], tn, device, seed, log)
        title = f'MariNeXt consolidated run_{run}, {tag}, test'
        ev = os.path.join(rd, 'test_evaluation', tag)
        m_tta = write_evaluation(ev, r['cm_tta'], 'tta', title + ' (8x TTA)')
        m_sp = write_evaluation(ev, r['cm_single'], 'single_pass', title + ' (single pass)')
        summary[tag] = dict(tta={k: float(v) for k, v in overall_row(m_tta).items()},
                            single_pass={k: float(v) for k, v in overall_row(m_sp).items()},
                            annotated_pixels=int(r['cm_tta'].sum()))
        pdir = os.path.join(rd, 'test_predictions', tag); os.makedirs(pdir, exist_ok=True)
        np.savez_compressed(os.path.join(pdir, f'test_predictions_{tag}.npz'), patch_names=np.array(tn),
                            prediction_tta=r['P_tta'], prediction_single_pass=r['P_single'],
                            tta_vote_agreement_of_8=r['AGREE'], mean_max_softmax_tta=r['CONF'],
                            class_names=np.array(C.CLASSES), note=np.array('class index 0..5 = config.CLASSES order'))
        r['per_patch'].to_csv(os.path.join(pdir, f'test_per_patch_results_{tag}.csv'), index=False)
        if tag == 'best_val_ema':
            rf_format(r['cm_tta'], 'test', os.path.join(ev, 'rf_format'), f'MariNeXt consolidated run_{run} - test (8x TTA)')
            Y = np.load(fp['labels_test'], mmap_mode='r'); Xr = np.load(os.path.join(cache, 'raw_bands_test.npy'), mmap_mode='r')
            div = [len(np.unique(np.asarray(Y[i])[np.asarray(Y[i]) >= 0])) for i in range(len(tn))]
            pick = list(np.argsort(div, kind='stable')[::-1][:6])
            items = [(tn[i], impute(np.asarray(Xr[i])), np.asarray(Y[i]), r['P_tta'][i]) for i in pick]
            viz.sample_predictions(items[:3], os.path.join(pdir, 'sample_predictions_1.png'), f'run_{run}: test predictions (6 classes)')
            viz.sample_predictions(items[3:], os.path.join(pdir, 'sample_predictions_2.png'), f'run_{run}: test predictions (6 classes)')
            log(f'run_{run}: validation split with 8x TTA')
            rv = predict_split(model, fp['val'], fp['labels_val'], vn, device, seed, log)
            vdir = os.path.join(rd, 'validation', 'final_val_evaluation')
            mv = write_evaluation(vdir, rv['cm_tta'], 'tta', f'MariNeXt consolidated run_{run}, best_val_ema, validation (8x TTA)')
            rf_format(rv['cm_tta'], 'val', os.path.join(vdir, 'rf_format'), f'MariNeXt consolidated run_{run} - val (8x TTA)')
            rv['per_patch'].to_csv(os.path.join(vdir, 'val_per_patch_results.csv'), index=False)
            summary['validation_best_val_ema_tta'] = {k: float(v) for k, v in overall_row(mv).items()}
            P19.intermediate(model, fp, cache, tn, pick[:3], rd, run, seed, device)
        del model
        torch.cuda.empty_cache() if device.type == 'cuda' else None
    json.dump(summary, open(done, 'w', encoding='utf-8'), indent=2)
    resume_f = os.path.join(rd, 'checkpoints', 'resume_checkpoint.pth')
    if not keep_resume and os.path.exists(resume_f):
        os.remove(resume_f); log(f'run_{run}: removed {os.path.basename(resume_f)} (use --keep_resume to keep it)')
    b = summary['best_val_ema']['tta']
    log(f'run_{run}: TEST (best-val EMA, 8x TTA) macro F1 {100 * b["macro_f1"]:.2f}  mIoU {100 * b["miou"]:.2f}  OA {100 * b["oa"]:.2f}')


# ============================================================ stage: compare
def reference_cms(a, log):
    '''Test confusion matrices (6 x 6) of the reference models, all on the same MADOS test pixels.'''
    refs = {}
    for k in range(1, 6):        # 19-channel MariNeXt, 15 classes, predictions merged to 6
        f = os.path.join(a.baseline_19ch, f'run_{k}', 'test_evaluation', 'best_val_ema', 'confusion_matrix_counts_tta.npy')
        if os.path.exists(f):
            refs.setdefault('19ch_15class', {})[f'run_{k}'] = C.collapse_cm(np.load(f))
    for f in sorted(glob.glob(os.path.join(a.baseline_11band, 'confusion_matrix_counts_run_*.csv'))):
        k = os.path.basename(f)[len('confusion_matrix_counts_'):-4]
        refs.setdefault('11band_15class', {})[k] = C.collapse_cm(pd.read_csv(f, index_col=0).values)
    f = os.path.join(a.rf_results, 'confusion_matrices', 'test_confusion_matrix_counts.csv')
    if os.path.exists(f):
        cm = pd.read_csv(f, index_col=0)
        assert [s.split(' ', 1)[1] for s in cm.index] == C.CLASSES, 'RF class order differs'
        refs['rf_consolidated'] = {'rf': cm.values.astype(np.int64)}
    for k, v in refs.items():
        log(f'compare: reference {k}: {len(v)} confusion matrices')
    return refs


def compare(out, runs, fs, a, log):
    d = os.path.join(out, '99_comparison'); os.makedirs(d, exist_ok=True)
    rows, pcs, cms, vals = {}, {}, {}, {}
    for r in runs:
        f = os.path.join(out, f'run_{r}', 'test_evaluation', 'best_val_ema', 'confusion_matrix_counts_tta.npy')
        if not os.path.exists(f):
            log(f'compare: run_{r} has no test results yet - skipped'); continue
        cm = np.load(f); m = metrics_from_cm(cm)
        info = json.load(open(os.path.join(out, f'run_{r}', 'test_evaluation', 'TEST_COMPLETE.json')))
        rows[f'run_{r}'] = dict(seed=C.RUN_SEEDS[r], best_epoch=info['best_epoch'], **overall_row(m),
                                single_pass_macro_f1=info['best_val_ema']['single_pass']['macro_f1'],
                                single_pass_miou=info['best_val_ema']['single_pass']['miou'],
                                final_epoch_macro_f1=info['final_epoch_ema']['tta']['macro_f1'],
                                final_epoch_miou=info['final_epoch_ema']['tta']['miou'])
        pcs[f'run_{r}'] = per_class_df(m); cms[f'run_{r}'] = cm
        h = os.path.join(out, f'run_{r}', 'training', 'training_history.csv')
        if os.path.exists(h):
            vals[f'run_{r}'] = pd.read_csv(h)
    if not rows:
        log('compare: nothing to compare yet'); return
    df = pd.DataFrame(rows).T
    num = df.columns.drop(['n_pixels', 'n_classes_present'])
    df[num] = df[num].astype(float)
    df.to_csv(os.path.join(d, 'per_run_overall_metrics_test.csv'))
    pd.DataFrame({'mean': df[num].mean(), 'std': df[num].std(ddof=1), 'min': df[num].min(), 'max': df[num].max()}
                 ).to_csv(os.path.join(d, 'overall_metrics_mean_std_test.csv'))

    pooled = sum(cms.values())
    rf_format(pooled, 'test', d, f'MariNeXt consolidated ({len(cms)} run{"s" if len(cms) > 1 else ""} pooled) - test (8x TTA)')

    # ---- every model on the same test pixels, 6 classes
    refs = reference_cms(a, log)
    models = [('MariNeXt 19ch, trained on 6 classes', 'consolidated', cms)]
    labels = {'19ch_15class': 'MariNeXt 19ch, trained on 15 classes, merged to 6',
              '11band_15class': 'MariNeXt 11-band (published), 15 classes, merged to 6',
              'rf_consolidated': 'Random Forest 25 features, trained on 6 classes'}
    for k in ['19ch_15class', '11band_15class', 'rf_consolidated']:
        if k in refs:
            models.append((labels[k], k, refs[k]))
    n_ref = {k: int(sum(v.values()).sum() / len(v)) for _, k, v in models}
    if len(set(n_ref.values())) > 1:
        log(f'WARNING compare: models are evaluated on different numbers of test pixels: {n_ref}')

    ov_rows, cls_rows = [], []
    for lab, key, group in models:
        ms = {k: metrics_from_cm(v) for k, v in group.items()}
        ov = pd.DataFrame({k: overall_row(v) for k, v in ms.items()}).T.astype(float)
        for met in ['macro_f1', 'miou', 'oa', 'macro_precision', 'macro_recall', 'kappa', 'weighted_f1']:
            ov_rows.append(dict(model=lab, key=key, runs=len(ms), metric=met, mean=ov[met].mean(),
                                std=ov[met].std(ddof=1) if len(ov) > 1 else np.nan, n_pixels=int(ov.n_pixels.iloc[0])))
        for c in range(C.NUM_CLASSES):
            row = dict(model=lab, key=key, runs=len(ms), class_name=C.CLASSES[c])
            for met in ['precision', 'recall', 'f1', 'iou']:
                v = np.array([m['per_class'][met][c] for m in ms.values()], float)
                row[f'{met}_mean'] = np.nanmean(v); row[f'{met}_std'] = np.nanstd(v, ddof=1) if len(v) > 1 else np.nan
            cls_rows.append(row)
        if key == '19ch_15class' and 'run_1' in group and 'run_1' in cms:
            same = metrics_from_cm(group['run_1'])
            ov_rows.extend(dict(model=lab + ' (run_1, same seed)', key=key + '_run1', runs=1, metric=met, mean=same[met], std=np.nan,
                                n_pixels=int(same['n_pixels'])) for met in ['macro_f1', 'miou', 'oa', 'macro_precision', 'macro_recall', 'kappa', 'weighted_f1'])
            for c in range(C.NUM_CLASSES):
                cls_rows.append(dict(model=lab + ' (run_1, same seed)', key=key + '_run1', runs=1, class_name=C.CLASSES[c],
                                     **{f'{met}_mean': same['per_class'][met][c] for met in ['precision', 'recall', 'f1', 'iou']}))
    ovd = pd.DataFrame(ov_rows); cld = pd.DataFrame(cls_rows)
    ovd.to_csv(os.path.join(d, 'model_comparison_overall_test.csv'), index=False)
    cld.to_csv(os.path.join(d, 'model_comparison_classwise_test.csv'), index=False)
    for (lab, key, group) in models:
        if key != 'consolidated':
            pd.DataFrame(sum(group.values()), index=C.CLASSES, columns=C.CLASSES).to_csv(
                os.path.join(d, f'reference_confusion_matrix_counts_{key}{"_pooled" if len(group) > 1 else ""}.csv'))

    # ---- figure: class-wise F1 / IoU per model
    order = list(dict.fromkeys(cld.model))
    for met in ['f1', 'iou']:
        fig, ax = viz.plt.subplots(figsize=(12, 4.8))
        x = np.arange(C.NUM_CLASSES); w = 0.8 / len(order)
        for i, mdl in enumerate(order):
            s = cld[cld.model == mdl]
            ax.bar(x + (i - (len(order) - 1) / 2) * w, 100 * s[f'{met}_mean'], w,
                   yerr=100 * s[f'{met}_std'].fillna(0) if f'{met}_std' in s else None, capsize=2,
                   color=viz.SER[i % len(viz.SER)], label=mdl)
        ax.set_xticks(x); ax.set_xticklabels(C.CLASSES, rotation=15, ha='right'); ax.set_ylim(0, 105)
        ax.set_ylabel(f'{met.upper() if met == "iou" else "F1"} (%)'); ax.yaxis.grid(True, color=viz.GRID)
        ax.legend(frameon=False, fontsize=8, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.22))
        ax.set_title(f'MADOS test, 6 consolidated classes: class-wise {met.upper() if met == "iou" else "F1"}', loc='left')
        viz._save(fig, os.path.join(d, f'model_comparison_classwise_{met}.png'))

    # ---- pointer for a SHAP step
    best_run = df['macro_f1'].astype(float).idxmax()
    json.dump(dict(run=best_run, selection='highest test macro F1 (8x TTA) among runs ' + ', '.join(df.index),
                   test_macro_f1=float(df.loc[best_run, 'macro_f1']), test_miou=float(df.loc[best_run, 'miou']),
                   checkpoint=os.path.abspath(os.path.join(out, best_run, 'checkpoints', 'best_model_ema.pth')),
                   feature_set=fs, in_chans=len(C.FEATURE_SETS[fs]), features=C.FEATURE_SETS[fs], num_classes=C.NUM_CLASSES,
                   classes=C.CLASSES, mapping_original_to_consolidated=C.MAPPING,
                   normalisation_statistics=os.path.abspath(os.path.join(a.baseline_19ch, '02_feature_extraction', 'feature_normalisation_statistics.json')),
                   bands_mean=C.BANDS_MEAN.tolist(), bands_std=C.BANDS_STD.tolist(), z_clip_indices=C.Z_CLIP, patch_size=C.PATCH,
                   note='load with model.MariNeXt(in_chans=in_chans, num_classes=6); logits at 1/4 resolution, upsample x4 bilinear'),
              open(os.path.join(out, 'MODEL_FOR_SHAP.json'), 'w', encoding='utf-8'), indent=2)

    # ---- markdown report
    p = lambda v: '–' if pd.isna(v) else f'{100 * v:.1f}'
    ms = lambda mean, std: p(mean) + ('' if pd.isna(std) else f' ± {100 * std:.1f}')
    lines = [f'# Consolidated-class MariNeXt ({fs}, 6 classes): MADOS test results', '',
             'Untouched MADOS test split, annotated pixels only (the same pixels as the Random Forest consolidated experiment), '
             'EMA checkpoint with the best validation macro F1, 8x test-time augmentation.', '',
             'Class mapping (as the Random Forest experiment): ' + '; '.join(
                 f'**{C.CONSOLIDATED_CLASSES[c]}** = ' + ', '.join(C.ORIGINAL_CLASSES[o] for o, t in sorted(C.MAPPING.items()) if t == c)
                 for c in CLASS_IDS), '',
             '## Table 1: consolidated MariNeXt per run', '',
             '| Run | Seed | Best epoch | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Single pass F1 (%) | Last epoch F1 (%) |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for r, x in df.iterrows():
        lines.append(f'| {r} | {int(x.seed)} | {int(x.best_epoch)} | {p(x.macro_f1)} | {p(x.miou)} | {p(x.oa)} | {p(x.macro_precision)} | '
                     f'{p(x.macro_recall)} | {x.kappa:.3f} | {p(x.single_pass_macro_f1)} | {p(x.final_epoch_macro_f1)} |')
    lines += ['', '## Table 2: all models on the same test pixels, 6 classes', '',
              'Models trained on 15 classes are evaluated after merging their predictions and labels into the 6 classes '
              '(sum of the confusion-matrix blocks), so every row uses the same classes and pixels. mean ± std over runs where there are several.', '',
              '| Model | Runs | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Test pixels |', '|---|---|---|---|---|---|---|---|---|']
    for mdl in list(dict.fromkeys(ovd.model)):
        s = ovd[ovd.model == mdl].set_index('metric')
        lines.append(f'| {mdl} | {int(s.runs.iloc[0])} | ' + ' | '.join(ms(s.loc[m, 'mean'], s.loc[m, 'std']) for m in
                     ['macro_f1', 'miou', 'oa', 'macro_precision', 'macro_recall']) +
                     f' | {s.loc["kappa", "mean"]:.3f} | {int(s.n_pixels.iloc[0]):,} |')
    for met, name in [('f1', 'F1'), ('iou', 'IoU')]:
        lines += ['', f'## Table {3 if met == "f1" else 4}: class-wise {name} (%)', '',
                  '| Model | ' + ' | '.join(C.CLASSES) + ' |', '|---|' + '---|' * C.NUM_CLASSES]
        for mdl in list(dict.fromkeys(cld.model)):
            s = cld[cld.model == mdl]
            lines.append(f'| {mdl} | ' + ' | '.join(ms(v, sd) for v, sd in zip(s[f'{met}_mean'], s.get(f'{met}_std', [np.nan] * C.NUM_CLASSES))) + ' |')
    mp = metrics_from_cm(pooled)
    lines += ['', '## Confusion matrix of the consolidated MariNeXt (row-normalised, %, runs pooled)', '',
              '| GT \\ Pred | ' + ' | '.join(C.CLASS_ABBR) + ' | GT pixels | Recall (%) |', '|' + '---|' * (C.NUM_CLASSES + 3)]
    rown = pooled / np.maximum(pooled.sum(1, keepdims=True), 1)
    for i in range(C.NUM_CLASSES):
        cells = [f'{100 * rown[i, j]:.1f}' for j in range(C.NUM_CLASSES)]; cells[i] = f'**{cells[i]}**'
        lines.append(f'| **{C.CLASS_ABBR[i]}** | ' + ' | '.join(cells) + f' | {int(pooled[i].sum()):,} | {p(mp["per_class"]["recall"][i])} |')
    if vals:
        lines += ['', '## Validation (best epoch, single pass, EMA)', '',
                  '| Run | Best epoch | Val macro F1 (%) | Val mIoU (%) | Training time (min) |', '|---|---|---|---|---|']
        for r, h in vals.items():
            be = int(df.loc[r, 'best_epoch']); hb = h[h.epoch == be].iloc[0]
            lines.append(f'| {r} | {be} | {100 * hb.val_macro_f1_ema:.1f} | {100 * hb.val_miou_ema:.1f} | {h.epoch_time_s.sum() / 60:.0f} |')
    lines += ['', 'Notes: metrics follow the MariNeXt conventions (../marinext_indices/metrics.py); with all 6 classes present '
              'they equal the sklearn values of the Random Forest scripts. The Random Forest is a pixel classifier '
              '(25 features incl. GLCM textures); MariNeXt is a segmentation network on 19 channels.']
    open(os.path.join(d, 'comparison_report.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    if vals:
        viz.val_curves_all_runs(vals, os.path.join(d, 'validation_macro_f1_all_runs.png'))
    c = ovd[(ovd.key == 'consolidated') & (ovd.metric == 'macro_f1')]
    log(f'compare: consolidated MariNeXt ({len(df)} run(s)) test macro F1 {p(c["mean"].iloc[0])}  -> {d}')


# ============================================================ main
def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cache', required=True, help='cache of the 19-channel pipeline (raw_bands_*, features_*, labels_*, names_*)')
    p.add_argument('--labels_cache', default=None, help='where the 6-class label cubes go (default <cache>/consolidated_6class)')
    p.add_argument('--out', required=True, help='results folder')
    p.add_argument('--stages', nargs='+', default=['all'], choices=STAGES + ['all'])
    p.add_argument('--runs', nargs='+', type=int, default=[1])
    p.add_argument('--feature_set', default='bands11_indices8', choices=list(C.FEATURE_SETS))
    p.add_argument('--epochs', type=int, default=C.TRAIN['epochs'])
    p.add_argument('--batch', type=int, default=C.TRAIN['batch'])
    p.add_argument('--lr', type=float, default=C.TRAIN['lr'])
    p.add_argument('--snapshot_epochs', nargs='*', type=int, default=[45])
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--amp', action='store_true')
    p.add_argument('--keep_resume', action='store_true')
    p.add_argument('--baseline_19ch', default=DEF['baseline_19ch'], help='results of the 15-class 19-channel runs')
    p.add_argument('--baseline_11band', default=DEF['baseline_11band'], help='Test_Evaluation/five_runs of the 11-band model')
    p.add_argument('--rf_results', default=DEF['rf_results'], help='Random Forest MADOS results_consolidated folder')
    a = p.parse_args(argv)
    a.labels_cache = a.labels_cache or os.path.join(a.cache, 'consolidated_6class')
    stages = STAGES if 'all' in a.stages else a.stages
    os.makedirs(a.out, exist_ok=True)
    log = P19.Logger(os.path.join(a.out, 'logs', 'pipeline.log'))
    write_config(a, a.out)
    log(f'stages {stages}; runs {a.runs}; feature set {a.feature_set}; classes {C.NUM_CLASSES}; out {a.out}')
    fs = a.feature_set; in_chans = len(C.FEATURE_SETS[fs])
    for s in ['train', 'val', 'test']:
        f = os.path.join(a.cache, f'features_{fs}_{s}.npy')
        if {'train', 'test'} & set(stages) and not os.path.exists(f):
            raise FileNotFoundError(f'{f} missing: run ../marinext_indices/run_pipeline.py --stages prepare features first')

    if 'labels' in stages:
        class_mapping.main(a.cache, a.labels_cache, a.out, log)
    if {'model_summary', 'train', 'test'} & set(stages):
        import torch
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        log(f'device: {device}' + (f' ({torch.cuda.get_device_name(0)})' if device.type == 'cuda' else ''))
    if 'model_summary' in stages:
        model_summary(a.out, in_chans, fs, log)
    for r in a.runs:
        seed = C.RUN_SEEDS[r]
        rlog = P19.Logger(os.path.join(a.out, f'run_{r}', 'logs', f'run_{r}.log'))
        if 'train' in stages:
            from engine import train_run
            rlog(f'training run_{r} (seed {seed}), {C.NUM_CLASSES} classes')
            train_run(os.path.join(a.out, f'run_{r}'), feature_paths(a.cache, a.labels_cache, fs), in_chans, seed,
                      P19.hp_from_args(a), device, rlog, num_workers=a.num_workers, amp=a.amp)
        if 'test' in stages:
            test_run(a.out, a.cache, a.labels_cache, fs, r, seed, device, rlog, keep_resume=a.keep_resume)
    if 'compare' in stages:
        compare(a.out, a.runs, fs, a, log)
    log('done')


if __name__ == '__main__':
    main()
