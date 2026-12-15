"""
Consolidated-class MariNeXt on MADOS with the 11 Sentinel-2 bands as input (the original MariNeXt input, no spectral
indices), trained and evaluated on the 6 consolidated classes of the Random Forest experiment (Marine Debris,
Oil Spill, Algae, Water, Sediment-Laden Water, Non-Pollutants).

Self-contained folder: the data are read straight from the MADOS GeoTIFFs into memory (data.py); model, engine,
metrics, figures are copies of ../marinext_indices (see README.md). Training recipe, checkpoint selection and the 8x TTA
test are the same as the 15-class runs; only the input (11 bands) and the classes (6) differ from the 19-channel
consolidated run.

Stages (in order; resumable; finished work is skipped):
  labels         validate the mapping, class distribution (label files only)          -> class_distribution/
  model_summary  parameter counts, architecture                                       -> 03_model_architecture/
  train          run k (seed k - 1)                                                   -> run_k/{logs,training,validation,checkpoints}
  test           best-val EMA (+ last-epoch EMA) on the untouched test split, 8x TTA  -> run_k/{test_evaluation,test_predictions,...}
  compare        this model vs the other MariNeXt / Random Forest results (read only), same test pixels -> 99_comparison/

  python run_pipeline.py --mados C:/PROJECT/marine_pollution_detection/MADOS --out ../../results_consolidated_11band --runs 1
"""
import os, sys, json, glob, time, argparse, platform, hashlib, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
import config as C
import visualize as viz
import data as D
from metrics import metrics_from_cm, overall_row, per_class_df
import eval_utils as EU

STAGES = ['labels', 'model_summary', 'train', 'test', 'compare']
CLASS_IDS = sorted(C.CONSOLIDATED_CLASSES)
MODEL_LABEL = 'MariNeXt 11-band, trained on 6 classes'
DEF = dict(
    mados='C:/PROJECT/marine_pollution_detection/MADOS',
    consolidated_19ch=os.path.join(REPO, 'MariNeXt', 'results_consolidated_19ch'),
    baseline_19ch=os.path.join(REPO, 'MariNeXt', 'results_19ch_indices'),
    baseline_11band=os.path.join(REPO, 'MariNeXt', 'Test_Evaluation', 'five_runs'),
    rf_results=os.path.join(REPO, 'Random Forest', 'MADOS', 'consolidated_classes', 'results_consolidated'))


# ============================================================ helpers (copied from ../marinext_indices/run_pipeline.py)
class Logger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True); self.path = path

    def __call__(self, msg):
        line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
        print(line, flush=True)
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def hp_from_args(a):
    hp = dict(C.TRAIN)
    hp.update(epochs=a.epochs, batch=a.batch, lr=a.lr, snapshot_epochs=a.snapshot_epochs)
    return hp


class Splits:
    """MADOS splits loaded on first use and kept in memory; drop() frees one."""

    def __init__(self, mados, log):
        self.mados, self.log, self.d = mados, log, {}

    def __call__(self, split):
        if split not in self.d:
            self.d[split] = D.load_split(self.mados, split, self.log)
        return self.d[split]

    def drop(self, split):
        self.d.pop(split, None)


def write_config(args, out):
    d = os.path.join(out, '00_config'); os.makedirs(d, exist_ok=True)
    cfg = dict(command=' '.join(sys.argv), arguments=vars(args), features=C.FEATURES, in_chans=C.IN_CHANS,
               normalisation='(reflectance - BANDS_MEAN) / BANDS_STD, NaN -> band mean (original MariNeXt)',
               bands_mean=C.BANDS_MEAN.tolist(), bands_std=C.BANDS_STD.tolist(),
               classes=C.CLASSES, original_classes=C.ORIGINAL_CLASSES,
               mapping_original_to_consolidated=C.MAPPING, class_distribution_for_loss=C.CLASS_DISTR.tolist(),
               training=hp_from_args(args), run_seeds={k: C.RUN_SEEDS[k] for k in args.runs},
               python=platform.python_version(), platform=platform.platform())
    try:
        import torch
        cfg.update(torch=torch.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        pass
    code_hash = {}
    for f in sorted(glob.glob(os.path.join(HERE, '*.py'))):
        code_hash[os.path.basename(f)] = hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]
        shutil.copy(f, os.path.join(d, 'code_snapshot_' + os.path.basename(f)))
    cfg['code_sha256_16'] = code_hash
    json.dump(cfg, open(os.path.join(d, f'pipeline_config_{time.strftime("%Y%m%d_%H%M%S")}.json'), 'w', encoding='utf-8'),
              indent=2, default=str)


# ============================================================ stage: model summary
def model_summary(out, log):
    import torch
    from model import MariNeXt, count_parameters
    d = os.path.join(out, '03_model_architecture'); os.makedirs(d, exist_ok=True)
    m = MariNeXt(in_chans=C.IN_CHANS, num_classes=C.NUM_CLASSES).eval()
    rows, total = count_parameters(m)
    pd.DataFrame(rows + [('TOTAL', total)], columns=['module', 'parameters']).to_csv(os.path.join(d, 'parameter_counts.csv'), index=False)
    with torch.no_grad():
        o = m(torch.zeros(1, C.IN_CHANS, C.PATCH, C.PATCH))
    json.dump(dict(input_channels=C.IN_CHANS, features=C.FEATURES, num_classes=C.NUM_CLASSES, classes=C.CLASSES,
                   n_parameters=total, n_parameters_15_class_model=count_parameters(MariNeXt(in_chans=C.IN_CHANS, num_classes=15))[1],
                   classifier='decode_head.cls_seg: Conv2d(256 -> %d, 1x1)' % C.NUM_CLASSES, logits_shape=list(o.shape)),
              open(os.path.join(d, 'model_summary.json'), 'w', encoding='utf-8'), indent=2)
    open(os.path.join(d, 'architecture.txt'), 'w', encoding='utf-8').write(str(m))
    log(f'model summary: {C.IN_CHANS} input channels, {C.NUM_CLASSES} classes, {total:,} parameters')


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


def intermediate(model, X, tn, pick, rd, run, seed, device):
    """Intermediate activations of 3 test patches (copied from ../marinext_indices/run_pipeline.py)."""
    import torch
    from engine import seed_all
    d = os.path.join(rd, 'intermediate_features'); os.makedirs(d, exist_ok=True)
    dims = {}
    for i in pick:
        seed_all(seed)
        with torch.no_grad():
            logits, inter = model(torch.from_numpy(np.array(X[i], np.float32))[None].to(device), return_intermediate=True)
        arrs = {k: v[0].float().cpu().numpy() for k, v in inter.items()}
        np.savez_compressed(os.path.join(d, f'{tn[i]}_intermediate_activations.npz'),
                            input_features=np.asarray(X[i], np.float16), **{k: v.astype(np.float16) for k, v in arrs.items()})
        dims = {k: list(v.shape) for k, v in arrs.items()}
        show = {k: arrs[k] for k in ['backbone_stage1', 'backbone_stage2', 'backbone_stage3', 'backbone_stage4',
                                     'decoder_squeeze', 'decoder_hamburger', 'decoder_align', 'logits_quarter_res']}
        viz.feature_maps(show, f'run_{run}, {tn[i]}: intermediate activations (best-val EMA model)',
                         os.path.join(d, f'{tn[i]}_intermediate_activations.png'))
    json.dump(dict(patches=[tn[i] for i in pick], shapes_without_batch=dims,
                   note='arrays stored as float16; logits_quarter_res is upsampled x4 (bilinear) for the final prediction'),
              open(os.path.join(d, 'intermediate_feature_dimensions.json'), 'w', encoding='utf-8'), indent=2)


def test_run(out, data, mados, run, seed, device, log, keep_resume=False):
    import torch
    from model import MariNeXt
    from engine import predict_split, write_evaluation
    rd = os.path.join(out, f'run_{run}')
    done = os.path.join(rd, 'test_evaluation', 'TEST_COMPLETE.json')
    if os.path.exists(done):
        log(f'run_{run}: test already complete'); return
    ck_best = os.path.join(rd, 'checkpoints', 'best_model_ema.pth')
    ck_final = os.path.join(rd, 'checkpoints', 'final_model_ema.pth')
    if not os.path.exists(ck_final):
        raise FileNotFoundError(f'run_{run}: training not finished ({ck_final} missing)')
    best_info = json.load(open(os.path.join(rd, 'training', 'TRAINING_COMPLETE.json')))
    Xt, Yt, tn = data('test')
    summary = dict(run=run, seed=seed, best_epoch=best_info['best_epoch'], test_patches=len(tn), classes=C.CLASSES,
                   features=C.FEATURES)
    for tag, ck in [('best_val_ema', ck_best), ('final_epoch_ema', ck_final)]:
        model = MariNeXt(in_chans=C.IN_CHANS, num_classes=C.NUM_CLASSES).to(device)
        model.load_state_dict(torch.load(ck, map_location=device)); model.eval()
        log(f'run_{run}: testing {tag} ({os.path.basename(ck)}) on {len(tn)} test patches, 8x TTA')
        r = predict_split(model, Xt, Yt, tn, device, seed, log)
        title = f'MariNeXt 11-band consolidated run_{run}, {tag}, test'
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
            rf_format(r['cm_tta'], 'test', os.path.join(ev, 'rf_format'), f'MariNeXt 11-band consolidated run_{run} - test (8x TTA)')
            div = [len(np.unique(Yt[i][Yt[i] >= 0])) for i in range(len(tn))]
            pick = list(np.argsort(div, kind='stable')[::-1][:6])
            items = [(tn[i], D.impute(D.load_patch_raw(mados, tn[i])), np.asarray(Yt[i]), r['P_tta'][i]) for i in pick]
            viz.sample_predictions(items[:3], os.path.join(pdir, 'sample_predictions_1.png'), f'run_{run}: test predictions (11 bands, 6 classes)')
            viz.sample_predictions(items[3:], os.path.join(pdir, 'sample_predictions_2.png'), f'run_{run}: test predictions (11 bands, 6 classes)')
            log(f'run_{run}: validation split with 8x TTA')
            Xv, Yv, vn = data('val')
            rv = predict_split(model, Xv, Yv, vn, device, seed, log)
            vdir = os.path.join(rd, 'validation', 'final_val_evaluation')
            mv = write_evaluation(vdir, rv['cm_tta'], 'tta', f'MariNeXt 11-band consolidated run_{run}, best_val_ema, validation (8x TTA)')
            rf_format(rv['cm_tta'], 'val', os.path.join(vdir, 'rf_format'), f'MariNeXt 11-band consolidated run_{run} - val (8x TTA)')
            rv['per_patch'].to_csv(os.path.join(vdir, 'val_per_patch_results.csv'), index=False)
            summary['validation_best_val_ema_tta'] = {k: float(v) for k, v in overall_row(mv).items()}
            intermediate(model, Xt, tn, pick[:3], rd, run, seed, device)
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
    '''Test confusion matrices (6 x 6) of the other models (result files, read only), all on the same MADOS test pixels.'''
    refs = {}
    for k in range(1, 6):        # 19-channel MariNeXt trained on the same 6 classes
        f = os.path.join(a.consolidated_19ch, f'run_{k}', 'test_evaluation', 'best_val_ema', 'confusion_matrix_counts_tta.npy')
        if os.path.exists(f):
            refs.setdefault('19ch_6class', {})[f'run_{k}'] = np.load(f)
    for f in sorted(glob.glob(os.path.join(a.baseline_11band, 'confusion_matrix_counts_run_*.csv'))):
        k = os.path.basename(f)[len('confusion_matrix_counts_'):-4]      # published 11-band MariNeXt, 15 classes
        refs.setdefault('11band_15class', {})[k] = C.collapse_cm(pd.read_csv(f, index_col=0).values)
    for k in range(1, 6):        # 19-channel MariNeXt, 15 classes
        f = os.path.join(a.baseline_19ch, f'run_{k}', 'test_evaluation', 'best_val_ema', 'confusion_matrix_counts_tta.npy')
        if os.path.exists(f):
            refs.setdefault('19ch_15class', {})[f'run_{k}'] = C.collapse_cm(np.load(f))
    f = os.path.join(a.rf_results, 'confusion_matrices', 'test_confusion_matrix_counts.csv')
    if os.path.exists(f):
        cm = pd.read_csv(f, index_col=0)
        assert [s.split(' ', 1)[1] for s in cm.index] == C.CLASSES, 'RF class order differs'
        refs['rf_consolidated'] = {'rf': cm.values.astype(np.int64)}
    for k, v in refs.items():
        log(f'compare: reference {k}: {len(v)} confusion matrices')
    return refs


def compare(out, runs, a, log):
    d = os.path.join(out, '99_comparison'); os.makedirs(d, exist_ok=True)
    rows, cms, vals = {}, {}, {}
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
        cms[f'run_{r}'] = cm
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
    rf_format(pooled, 'test', d, f'MariNeXt 11-band consolidated ({len(cms)} run{"s" if len(cms) > 1 else ""} pooled) - test (8x TTA)')

    # ---- every model on the same test pixels, 6 classes
    refs = reference_cms(a, log)
    models = [(MODEL_LABEL, 'consolidated_11band', cms)]
    labels = {'19ch_6class': 'MariNeXt 19ch (11 bands + 8 indices), trained on 6 classes',
              '11band_15class': 'MariNeXt 11-band (published), 15 classes, merged to 6',
              '19ch_15class': 'MariNeXt 19ch, trained on 15 classes, merged to 6',
              'rf_consolidated': 'Random Forest 25 features, trained on 6 classes'}
    for k in labels:
        if k in refs:
            models.append((labels[k], k, refs[k]))
    n_ref = {k: int(sum(v.values()).sum() / len(v)) for _, k, v in models}
    if len(set(n_ref.values())) > 1:
        log(f'WARNING compare: models are evaluated on different numbers of test pixels: {n_ref}')

    mets = ['macro_f1', 'miou', 'oa', 'macro_precision', 'macro_recall', 'kappa', 'weighted_f1']
    ov_rows, cls_rows = [], []
    for lab, key, group in models:
        ms = {k: metrics_from_cm(v) for k, v in group.items()}
        ov = pd.DataFrame({k: overall_row(v) for k, v in ms.items()}).T.astype(float)
        for met in mets:
            ov_rows.append(dict(model=lab, key=key, runs=len(ms), metric=met, mean=ov[met].mean(),
                                std=ov[met].std(ddof=1) if len(ov) > 1 else np.nan, n_pixels=int(ov.n_pixels.iloc[0])))
        for c in range(C.NUM_CLASSES):
            row = dict(model=lab, key=key, runs=len(ms), class_name=C.CLASSES[c])
            for met in ['precision', 'recall', 'f1', 'iou']:
                v = np.array([m['per_class'][met][c] for m in ms.values()], float)
                row[f'{met}_mean'] = np.nanmean(v); row[f'{met}_std'] = np.nanstd(v, ddof=1) if len(v) > 1 else np.nan
            cls_rows.append(row)
        if key == '19ch_6class' and 'run_1' in group and 'run_1' in cms and len(group) > 1:
            same = metrics_from_cm(group['run_1'])
            ov_rows.extend(dict(model=lab + ' (run_1, same seed)', key=key + '_run1', runs=1, metric=met, mean=same[met], std=np.nan,
                                n_pixels=int(same['n_pixels'])) for met in mets)
            for c in range(C.NUM_CLASSES):
                cls_rows.append(dict(model=lab + ' (run_1, same seed)', key=key + '_run1', runs=1, class_name=C.CLASSES[c],
                                     **{f'{met}_mean': same['per_class'][met][c] for met in ['precision', 'recall', 'f1', 'iou']}))
    ovd = pd.DataFrame(ov_rows); cld = pd.DataFrame(cls_rows)
    ovd.to_csv(os.path.join(d, 'model_comparison_overall_test.csv'), index=False)
    cld.to_csv(os.path.join(d, 'model_comparison_classwise_test.csv'), index=False)
    for (lab, key, group) in models[1:]:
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
                   feature_set='bands11', in_chans=C.IN_CHANS, features=C.FEATURES, num_classes=C.NUM_CLASSES,
                   classes=C.CLASSES, mapping_original_to_consolidated=C.MAPPING,
                   normalisation='(reflectance - bands_mean) / bands_std, NaN -> band mean (original MariNeXt), no clipping',
                   bands_mean=C.BANDS_MEAN.tolist(), bands_std=C.BANDS_STD.tolist(), patch_size=C.PATCH,
                   mados_root=os.path.abspath(a.mados), data_loading='data.py load_patch_raw + standardise',
                   note='load with model.MariNeXt(in_chans=11, num_classes=6) from this folder; logits at 1/4 resolution, upsample x4 bilinear'),
              open(os.path.join(out, 'MODEL_FOR_SHAP.json'), 'w', encoding='utf-8'), indent=2)

    # ---- markdown report
    p = lambda v: '–' if pd.isna(v) else f'{100 * v:.1f}'
    ms_ = lambda mean, std: p(mean) + ('' if pd.isna(std) else f' ± {100 * std:.1f}')
    lines = ['# Consolidated-class MariNeXt (11 bands, 6 classes): MADOS test results', '',
             'Input: the 11 Sentinel-2 bands only (original MariNeXt input and normalisation, no spectral indices). '
             'Untouched MADOS test split, annotated pixels only (the same pixels as the Random Forest consolidated experiment), '
             'EMA checkpoint with the best validation macro F1, 8x test-time augmentation.', '',
             'Class mapping (as the Random Forest experiment): ' + '; '.join(
                 f'**{C.CONSOLIDATED_CLASSES[c]}** = ' + ', '.join(C.ORIGINAL_CLASSES[o] for o, t in sorted(C.MAPPING.items()) if t == c)
                 for c in CLASS_IDS), '',
             '## Table 1: 11-band consolidated MariNeXt per run', '',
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
        lines.append(f'| {mdl} | {int(s.runs.iloc[0])} | ' + ' | '.join(ms_(s.loc[m, 'mean'], s.loc[m, 'std']) for m in
                     ['macro_f1', 'miou', 'oa', 'macro_precision', 'macro_recall']) +
                     f' | {s.loc["kappa", "mean"]:.3f} | {int(s.n_pixels.iloc[0]):,} |')
    for met, name in [('f1', 'F1'), ('iou', 'IoU')]:
        lines += ['', f'## Table {3 if met == "f1" else 4}: class-wise {name} (%)', '',
                  '| Model | ' + ' | '.join(C.CLASSES) + ' |', '|---|' + '---|' * C.NUM_CLASSES]
        for mdl in list(dict.fromkeys(cld.model)):
            s = cld[cld.model == mdl]
            lines.append(f'| {mdl} | ' + ' | '.join(ms_(v, sd) for v, sd in zip(s[f'{met}_mean'], s.get(f'{met}_std', [np.nan] * C.NUM_CLASSES))) + ' |')
    mp = metrics_from_cm(pooled)
    lines += ['', '## Confusion matrix of the 11-band consolidated MariNeXt (row-normalised, %, runs pooled)', '',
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
    lines += ['', 'Notes: metrics follow the MariNeXt conventions (metrics.py); with all 6 classes present they equal the '
              'sklearn values of the Random Forest scripts. The Random Forest is a pixel classifier (25 features incl. GLCM '
              'textures); MariNeXt is a segmentation network on 11 bands (this model) or 19 channels (11 bands + 8 indices). '
              'The reference rows are read from the result folders of those experiments.']
    open(os.path.join(d, 'comparison_report.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    if vals:
        viz.val_curves_all_runs(vals, os.path.join(d, 'validation_macro_f1_all_runs.png'))
    c = ovd[(ovd.key == 'consolidated_11band') & (ovd.metric == 'macro_f1')]
    log(f'compare: 11-band consolidated MariNeXt ({len(df)} run(s)) test macro F1 {p(c["mean"].iloc[0])}  -> {d}')


# ============================================================ main
def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mados', default=DEF['mados'], help='MADOS root (Scene_* folders + splits/)')
    p.add_argument('--out', required=True, help='results folder')
    p.add_argument('--stages', nargs='+', default=['all'], choices=STAGES + ['all'])
    p.add_argument('--runs', nargs='+', type=int, default=[1])
    p.add_argument('--epochs', type=int, default=C.TRAIN['epochs'])
    p.add_argument('--batch', type=int, default=C.TRAIN['batch'])
    p.add_argument('--lr', type=float, default=C.TRAIN['lr'])
    p.add_argument('--snapshot_epochs', nargs='*', type=int, default=[45])
    p.add_argument('--num_workers', type=int, default=0,
                   help='DataLoader workers; 0 because the data are in memory (Windows workers would each copy them)')
    p.add_argument('--amp', action='store_true')
    p.add_argument('--keep_resume', action='store_true')
    p.add_argument('--max_patches', type=int, default=0, help='smoke test only: use the first N patches of each split')
    p.add_argument('--consolidated_19ch', default=DEF['consolidated_19ch'], help='results of the 6-class 19-channel runs (read only)')
    p.add_argument('--baseline_11band', default=DEF['baseline_11band'], help='Test_Evaluation/five_runs of the published 11-band model (read only)')
    p.add_argument('--baseline_19ch', default=DEF['baseline_19ch'], help='results of the 15-class 19-channel runs (read only)')
    p.add_argument('--rf_results', default=DEF['rf_results'], help='Random Forest MADOS results_consolidated folder (read only)')
    a = p.parse_args(argv)
    stages = STAGES if 'all' in a.stages else a.stages
    os.makedirs(a.out, exist_ok=True)
    log = Logger(os.path.join(a.out, 'logs', 'pipeline.log'))
    write_config(a, a.out)
    log(f'stages {stages}; runs {a.runs}; input {C.IN_CHANS} bands; classes {C.NUM_CLASSES}; MADOS {a.mados}; out {a.out}')
    if a.max_patches:
        D.MAX_PATCHES = a.max_patches
        log(f'SMOKE TEST: only the first {a.max_patches} patches of each split')
    data = Splits(a.mados, log)

    if 'labels' in stages:
        D.class_distribution_report(a.mados, a.out, log)
    if {'model_summary', 'train', 'test'} & set(stages):
        import torch
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        log(f'device: {device}' + (f' ({torch.cuda.get_device_name(0)})' if device.type == 'cuda' else ''))
    if 'model_summary' in stages:
        model_summary(a.out, log)
    for r in a.runs:
        seed = C.RUN_SEEDS[r]
        rlog = Logger(os.path.join(a.out, f'run_{r}', 'logs', f'run_{r}.log'))
        if 'train' in stages and not os.path.exists(os.path.join(a.out, f'run_{r}', 'training', 'TRAINING_COMPLETE.json')):
            from engine import train_run
            rlog(f'training run_{r} (seed {seed}), {C.IN_CHANS} bands, {C.NUM_CLASSES} classes')
            (Xtr, Ytr, _), (Xv, Yv, _) = data('train'), data('val')
            train_run(os.path.join(a.out, f'run_{r}'), dict(train=Xtr, labels_train=Ytr, val=Xv, labels_val=Yv),
                      C.IN_CHANS, seed, hp_from_args(a), device, rlog, num_workers=a.num_workers, amp=a.amp)
            del Xtr, Ytr, Xv, Yv
        if 'test' in stages:
            data.drop('train')                           # free ~3.6 GB before loading the test split
            test_run(a.out, data, a.mados, r, seed, device, rlog, keep_resume=a.keep_resume)
    if 'compare' in stages:
        compare(a.out, a.runs, a, log)
    log('done')


if __name__ == '__main__':
    main()
