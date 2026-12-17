"""
SegFormer-B0 pipeline, shared by the four experiments (SegFormer/<MADOS|MARIDA>/<consolidated_classes|full_classes>).
Adapted from MariNeXt/model_code/marinext_marida_19ch/run_pipeline.py: same stages, files and report, with the model
swapped for SegFormer-B0 and the comparison generalised to the reference results listed in the experiment's config.py.

Stages (in order; resumable; finished work is skipped):
  labels         check the mapping, class distribution, loss weights                  -> class_distribution/
  model_summary  parameter counts, architecture                                       -> 03_model_architecture/
  train          run k (seed k - 1)                                                   -> run_k/{logs,training,validation,checkpoints}
  test           best-val EMA (+ last-epoch EMA) on the untouched test split, 8x TTA  -> run_k/{test_evaluation,test_predictions,...}
  compare        SegFormer runs vs MariNeXt / Random Forest / LightGBM / SVM          -> 99_comparison/
"""
import os, sys, json, glob, time, argparse, platform, hashlib, shutil

import numpy as np
import pandas as pd
import config as C
import visualize as viz
import data as D
from metrics import metrics_from_cm, overall_row
import eval_utils as EU

CORE = os.path.dirname(os.path.abspath(__file__))
STAGES = ['labels', 'model_summary', 'train', 'test', 'compare']
METS = ['macro_f1', 'miou', 'oa', 'macro_precision', 'macro_recall', 'kappa', 'weighted_f1']


def model_label():
    return f'SegFormer-B0, {C.FEATURE_DESCRIPTION} ({C.NUM_CLASSES} classes)'


# ============================================================ helpers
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
    if a.epochs:
        hp.update(epochs=a.epochs)
    return hp


class Splits:
    """Splits loaded on first use and kept; drop() frees one."""

    def __init__(self, log):
        self.log, self.d = log, {}

    def __call__(self, split):
        if split not in self.d:
            self.d[split] = D.load_split(split, self.log)
        return self.d[split]

    def drop(self, split):
        self.d.pop(split, None)


def normalisation_text():
    if C.DATASET == 'MADOS':
        return ('MADOS 19-channel cache of MariNeXt: NaN -> band mean; bands (x - mean) / std with the original MariNeXt '
                'statistics; indices (x - mean) / std with MADOS training-split statistics, clipped to +-10'
                + ('' if C.IN_CHANS > 11 else '; only the first 11 channels (the bands) are used'))
    return ('MARIDA GeoTIFFs: NaN -> band mean; ' + ('8 indices from the imputed reflectance; ' if C.IN_CHANS > 11 else '')
            + '(x - mean) / std with MARIDA training-split statistics' + (', indices clipped to +-10' if C.IN_CHANS > 11 else ''))


def write_config(args, out):
    d = os.path.join(out, '00_config'); os.makedirs(d, exist_ok=True)
    cfg = dict(command=' '.join(sys.argv), arguments=vars(args), experiment=C.EXPERIMENT, model='SegFormer-B0',
               dataset=C.DATASET, data_root=C.DATA_ROOT, cache=C.CACHE, feature_set=C.FEATURE_SET, features=C.FEATURES,
               in_chans=C.IN_CHANS, patch=C.PATCH, normalisation=normalisation_text(),
               feature_mean=C.FEATURE_MEAN.tolist(), feature_std=C.FEATURE_STD.tolist(),
               classes=C.CLASSES, original_classes=C.ORIGINAL_CLASSES, mapping_original_to_target=C.MAPPING,
               class_distribution_for_loss=C.CLASS_DISTR.tolist(), training=hp_from_args(args),
               run_seeds={k: C.RUN_SEEDS[k] for k in args.runs}, num_workers=C.NUM_WORKERS,
               python=platform.python_version(), platform=platform.platform())
    try:
        import torch
        cfg.update(torch=torch.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        pass
    code_hash = {}
    for f in sorted(glob.glob(os.path.join(CORE, '*.py'))) + [os.path.join(C.HERE, 'config.py')]:
        tag = ('config.py' if os.path.dirname(f) == C.HERE else 'segformer_' + os.path.basename(f))
        code_hash[tag] = hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]
        shutil.copy(f, os.path.join(d, 'code_snapshot_' + tag))
    cfg['code_sha256_16'] = code_hash
    json.dump(cfg, open(os.path.join(d, f'pipeline_config_{time.strftime("%Y%m%d_%H%M%S")}.json'), 'w', encoding='utf-8'),
              indent=2, default=str)


# ============================================================ stage: model summary
def model_summary(out, log):
    import torch
    from model import build_model, count_parameters, MODEL_NAME
    d = os.path.join(out, '03_model_architecture'); os.makedirs(d, exist_ok=True)
    m = build_model(C.IN_CHANS, C.NUM_CLASSES).eval()
    rows, total = count_parameters(m)
    pd.DataFrame(rows + [('TOTAL', total)], columns=['module', 'parameters']).to_csv(os.path.join(d, 'parameter_counts.csv'), index=False)
    with torch.no_grad():
        o = m(torch.zeros(1, C.IN_CHANS, C.PATCH, C.PATCH))
    hf = m.net.config
    settings = {k: getattr(hf, k) for k in ['hidden_sizes', 'depths', 'num_attention_heads', 'sr_ratios', 'mlp_ratios',
                                         'drop_path_rate', 'decoder_hidden_size', 'classifier_dropout_prob']}
    json.dump(dict(model=MODEL_NAME, library='transformers.SegformerForSemanticSegmentation', settings=settings, input_channels=C.IN_CHANS, features=C.FEATURES,
                   input_size=[C.PATCH, C.PATCH], num_classes=C.NUM_CLASSES, classes=C.CLASSES, n_parameters=total,
                   classifier='net.decode_head.classifier: Conv2d(256 -> %d, 1x1)' % C.NUM_CLASSES, logits_shape=list(o.shape)),
              open(os.path.join(d, 'model_summary.json'), 'w', encoding='utf-8'), indent=2)
    open(os.path.join(d, 'architecture.txt'), 'w', encoding='utf-8').write(str(m))
    log(f'model summary: SegFormer-B0, {C.IN_CHANS} input channels, {C.NUM_CLASSES} classes, {total:,} parameters')


# ============================================================ stage: test (one run)
def cm_to_arrays(cm):
    cm = np.asarray(cm, np.int64); k = cm.shape[0]
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing='ij')
    return np.repeat(i.ravel() + 1, cm.ravel()), np.repeat(j.ravel() + 1, cm.ravel())


def rf_format(cm, split, base_dir, title):
    """Metric files in exactly the Random Forest format."""
    y, p = cm_to_arrays(cm)
    ov, pc, cm2 = EU.save_evaluation(y, p, sorted(C.TARGET_CLASSES), C.CLASSES, split,
                                     os.path.join(base_dir, 'confusion_matrices'), os.path.join(base_dir, 'metrics'), title)
    assert (cm2 == cm).all()
    EU.plot_per_class(pc, f'{title}: per-class scores', os.path.join(base_dir, 'metrics', f'{split}_per_class_scores.png'))
    return ov


def intermediate(model, X, tn, pick, rd, run, seed, device):
    """Encoder / decoder activations and attention maps of 3 test patches."""
    import torch
    from engine import seed_all
    d = os.path.join(rd, 'intermediate_features'); os.makedirs(d, exist_ok=True)
    dims, adims = {}, {}
    for i in pick:
        seed_all(seed)
        with torch.no_grad():
            _, inter, attns = model(torch.from_numpy(np.array(X[i], np.float32))[None].to(device), return_intermediate=True)
        arrs = {k: v[0].float().cpu().numpy() for k, v in inter.items()}
        att = {k: v[0].mean(0).float().cpu().numpy() for k, v in attns.items()}       # mean over heads: (queries, keys)
        np.savez_compressed(os.path.join(d, f'{tn[i]}_intermediate_activations.npz'),
                            input_features=np.asarray(X[i], np.float16), **{k: v.astype(np.float16) for k, v in arrs.items()})
        np.savez_compressed(os.path.join(d, f'{tn[i]}_attention_maps.npz'), **{k: v.astype(np.float16) for k, v in att.items()})
        dims = {k: list(v.shape) for k, v in arrs.items()}; adims = {k: list(v.shape) for k, v in att.items()}
        viz.feature_maps(arrs, f'run_{run}, {tn[i]}: intermediate activations (best-val EMA model)',
                         os.path.join(d, f'{tn[i]}_intermediate_activations.png'))
    json.dump(dict(patches=[tn[i] for i in pick], shapes_without_batch=dims, attention_shapes=adims,
                   note='arrays stored as float16; logits_quarter_res is upsampled x4 (bilinear) for the final prediction; '
                        'attention maps are averaged over heads, shape (query tokens, key tokens after spatial reduction)'),
              open(os.path.join(d, 'intermediate_feature_dimensions.json'), 'w', encoding='utf-8'), indent=2)


def test_run(out, data, run, seed, device, log, keep_resume=False):
    import torch
    from model import build_model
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
    summary = dict(run=run, seed=seed, best_epoch=best_info['best_epoch'], test_patches=len(tn), classes=C.CLASSES)
    for tag, ck in [('best_val_ema', ck_best), ('final_epoch_ema', ck_final)]:
        model = build_model(C.IN_CHANS, C.NUM_CLASSES).to(device)
        model.load_state_dict(torch.load(ck, map_location=device)); model.eval()
        log(f'run_{run}: testing {tag} ({os.path.basename(ck)}) on {len(tn)} test patches, 8x TTA')
        r = predict_split(model, Xt, Yt, tn, device, seed, log)
        title = f'{C.EXPERIMENT}, run_{run}, {tag}, test'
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
                            class_names=np.array(C.CLASSES), note=np.array('class index = config.CLASSES order'))
        r['per_patch'].to_csv(os.path.join(pdir, f'test_per_patch_results_{tag}.csv'), index=False)
        if tag == 'best_val_ema':
            rf_format(r['cm_tta'], 'test', os.path.join(ev, 'rf_format'), f'{C.EXPERIMENT} run_{run} - test (8x TTA)')
            div = [len(np.unique(np.asarray(Yt[i])[np.asarray(Yt[i]) >= 0])) for i in range(len(tn))]
            pick = list(np.argsort(div, kind='stable')[::-1][:6])
            items = [(tn[i], D.raw_patch('test', i, tn[i]), np.asarray(Yt[i]), r['P_tta'][i]) for i in pick]
            viz.sample_predictions(items[:3], os.path.join(pdir, 'sample_predictions_1.png'), f'run_{run}: test predictions')
            if items[3:]:
                viz.sample_predictions(items[3:], os.path.join(pdir, 'sample_predictions_2.png'), f'run_{run}: test predictions')
            log(f'run_{run}: validation split with 8x TTA')
            Xv, Yv, vn = data('val')
            rv = predict_split(model, Xv, Yv, vn, device, seed, log)
            vdir = os.path.join(rd, 'validation', 'final_val_evaluation')
            mv = write_evaluation(vdir, rv['cm_tta'], 'tta', f'{C.EXPERIMENT}, run_{run}, best_val_ema, validation (8x TTA)')
            rf_format(rv['cm_tta'], 'val', os.path.join(vdir, 'rf_format'), f'{C.EXPERIMENT} run_{run} - val (8x TTA)')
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
def collapse(cm, index_map):
    """Confusion matrix of a model with more classes -> this experiment's classes (sum of the merged blocks).
    index_map[i] = this experiment's class index of the reference's class i."""
    M = np.zeros((len(index_map), C.NUM_CLASSES), np.int64)
    M[np.arange(len(index_map)), index_map] = 1
    return M.T @ np.asarray(cm, np.int64) @ M


def read_named_csv(path):
    """Confusion-matrix CSV with class names (Random Forest / LightGBM / SVM format) -> counts in config.CLASSES order."""
    cm = pd.read_csv(path, index_col=0)
    strip = lambda s: s.split(' ', 1)[1] if s.split(' ', 1)[0].isdigit() else s      # '1 Marine Debris' -> 'Marine Debris'
    cm.index = [strip(s) for s in cm.index]; cm.columns = [strip(s) for s in cm.columns]
    if set(cm.index) != set(C.CLASSES) or set(cm.columns) != set(C.CLASSES):
        raise ValueError(f'classes {list(cm.index)} differ from {C.CLASSES}')
    return cm.loc[C.CLASSES, C.CLASSES].values.astype(np.int64)


def load_reference(ref, log):
    """One entry of config.REFERENCES -> {run name: K x K counts} (empty if the results do not exist yet)."""
    kind, group = ref['kind'], {}
    try:
        if kind == 'runs':          # MariNeXt / SegFormer result folder: run_k/test_evaluation/best_val_ema/*.npy
            for k in range(1, 6):
                f = os.path.join(ref['path'], f'run_{k}', 'test_evaluation', 'best_val_ema', 'confusion_matrix_counts_tta.npy')
                if os.path.exists(f):
                    group[f'run_{k}'] = np.load(f)
        elif kind == 'csv_runs':    # one CSV per run, classes in the reference's own fixed order (no names check)
            for k, f in enumerate(ref['paths'], 1):
                if os.path.exists(f):
                    group[f'run_{k}'] = pd.read_csv(f, index_col=0).values.astype(np.int64)
        elif kind == 'csv':         # one named CSV (Random Forest / LightGBM / SVM)
            if os.path.exists(ref['path']):
                group['single'] = read_named_csv(ref['path'])
        else:
            raise ValueError(f'unknown reference kind {kind}')
        if ref.get('collapse') is not None:
            group = {k: collapse(v, ref['collapse']) for k, v in group.items()}
        bad = [k for k, v in group.items() if v.shape != (C.NUM_CLASSES, C.NUM_CLASSES)]
        if bad:
            raise ValueError(f'shape {group[bad[0]].shape} instead of {C.NUM_CLASSES} x {C.NUM_CLASSES}')
    except Exception as e:                                          # never stop the comparison for a reference
        log(f'compare: reference "{ref["label"]}" skipped ({e})'); return {}
    log(f'compare: reference "{ref["label"]}": ' + (f'{len(group)} run(s)' if group else 'no results yet - skipped'))
    return group


def segformer_references():
    """The other SegFormer results of this dataset, added to the comparison when they exist."""
    refs = []
    for fs, (tag, desc) in [('bands11_indices8', ('19ch', '11 Sentinel-2 bands + 8 spectral indices')),
                            ('bands11', ('11band', '11 Sentinel-2 bands'))]:
        if fs != C.FEATURE_SET:
            refs.append(dict(label=f'SegFormer-B0, {desc} ({C.NUM_CLASSES} classes)', kind='runs',
                             path=os.path.join(C.HERE, f'results_{tag}')))
        full = getattr(C, 'SEGFORMER_FULL_CLASSES', None)
        if full:
            refs.append(dict(label=f'SegFormer-B0, {desc}, trained on {full["classes"]} classes, merged to {C.NUM_CLASSES}',
                             kind='runs', path=os.path.join(full['dir'], f'results_{tag}'), collapse=full['collapse']))
    return refs


def compare(out, runs, log):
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
    rf_format(pooled, 'test', d, f'{C.EXPERIMENT} ({len(cms)} run{"s" if len(cms) > 1 else ""} pooled) - test (8x TTA)')

    models = [(model_label(), 'segformer', cms)]
    n_ours = int(pooled.sum() / len(cms))
    for i, ref in enumerate(segformer_references() + list(C.REFERENCES)):
        group = load_reference(ref, log)
        if not group:
            continue
        models.append((ref['label'], f'ref{i}', group))
        n_ref = int(next(iter(group.values())).sum())
        if n_ref != n_ours:
            log(f'WARNING compare: "{ref["label"]}" is scored on {n_ref:,} test pixels, SegFormer on {n_ours:,}')
        if len(group) == 1:
            pd.DataFrame(next(iter(group.values())), index=C.CLASSES, columns=C.CLASSES).to_csv(
                os.path.join(d, f'reference_confusion_matrix_counts_{i:02d}.csv'))

    ov_rows, cls_rows = [], []
    for lab, key, group in models:
        ms = {k: metrics_from_cm(v) for k, v in group.items()}
        ov = pd.DataFrame({k: overall_row(v) for k, v in ms.items()}).T.astype(float)
        for met in METS:
            ov_rows.append(dict(model=lab, key=key, runs=len(ms), metric=met, mean=ov[met].mean(),
                                std=ov[met].std(ddof=1) if len(ov) > 1 else np.nan, n_pixels=int(ov.n_pixels.iloc[0])))
        for c in range(C.NUM_CLASSES):
            row = dict(model=lab, key=key, runs=len(ms), class_name=C.CLASSES[c])
            for met in ['precision', 'recall', 'f1', 'iou']:
                v = np.array([m['per_class'][met][c] for m in ms.values()], float)
                row[f'{met}_mean'] = np.nanmean(v) if np.isfinite(v).any() else np.nan
                row[f'{met}_std'] = np.nanstd(v, ddof=1) if len(v) > 1 and np.isfinite(v).sum() > 1 else np.nan
            cls_rows.append(row)
    ovd = pd.DataFrame(ov_rows); cld = pd.DataFrame(cls_rows)
    ovd.to_csv(os.path.join(d, 'model_comparison_overall_test.csv'), index=False)
    cld.to_csv(os.path.join(d, 'model_comparison_classwise_test.csv'), index=False)

    order = list(dict.fromkeys(cld.model))
    for met in ['f1', 'iou']:
        fig, ax = viz.plt.subplots(figsize=(max(12, 1.1 * C.NUM_CLASSES + 4), 5.2))
        x = np.arange(C.NUM_CLASSES); w = 0.8 / len(order)
        pal = viz.SER + ['#7f7f7f', '#bcbd22', '#17becf', '#8c564b', '#e377c2']
        for i, mdl in enumerate(order):
            s = cld[cld.model == mdl]
            ax.bar(x + (i - (len(order) - 1) / 2) * w, 100 * s[f'{met}_mean'], w,
                   yerr=100 * s[f'{met}_std'].fillna(0), capsize=2, color=pal[i % len(pal)], label=mdl)
        ax.set_xticks(x); ax.set_xticklabels(C.CLASSES, rotation=25, ha='right'); ax.set_ylim(0, 105)
        ax.set_ylabel(f'{met.upper() if met == "iou" else "F1"} (%)'); ax.yaxis.grid(True, color=viz.GRID)
        ax.legend(frameon=False, fontsize=7, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.3))
        ax.set_title(f'{C.DATASET} test, {C.NUM_CLASSES} classes: class-wise {met.upper() if met == "iou" else "F1"}', loc='left')
        viz._save(fig, os.path.join(d, f'model_comparison_classwise_{met}.png'))

    best_run = df['macro_f1'].astype(float).idxmax()
    json.dump(dict(model='SegFormer-B0', run=best_run, selection='highest test macro F1 (8x TTA) among runs ' + ', '.join(df.index),
                   test_macro_f1=float(df.loc[best_run, 'macro_f1']), test_miou=float(df.loc[best_run, 'miou']),
                   checkpoint=os.path.abspath(os.path.join(out, best_run, 'checkpoints', 'best_model_ema.pth')),
                   dataset=C.DATASET, feature_set=C.FEATURE_SET, in_chans=C.IN_CHANS, features=C.FEATURES,
                   patch_size=C.PATCH, num_classes=C.NUM_CLASSES, classes=C.CLASSES, mapping_original_to_target=C.MAPPING,
                   normalisation=normalisation_text(), feature_mean=C.FEATURE_MEAN.tolist(),
                   feature_std=C.FEATURE_STD.tolist(), z_clip_indices=C.Z_CLIP,
                   note=f'load with SegFormer/segformer/model.build_model({C.IN_CHANS}, {C.NUM_CLASSES}) (HuggingFace SegformerForSemanticSegmentation); '
                        'logits at 1/4 resolution, upsample x4 bilinear'),
              open(os.path.join(out, 'MODEL_FOR_SHAP.json'), 'w', encoding='utf-8'), indent=2)

    p = lambda v: '–' if pd.isna(v) else f'{100 * v:.1f}'
    ms_ = lambda mean, std: p(mean) + ('' if pd.isna(std) else f' ± {100 * std:.1f}')
    ids = sorted(C.TARGET_CLASSES)
    lines = [f'# {C.EXPERIMENT}: test results', '',
             f'Model: SegFormer-B0 (HuggingFace transformers SegformerForSemanticSegmentation, 3.7M parameters, trained from scratch). Input: {C.FEATURE_DESCRIPTION} '
             f'({C.IN_CHANS} channels; {normalisation_text()}). Untouched {C.DATASET} test split, labelled pixels only '
             '(ignored classes excluded), EMA checkpoint with the best validation macro F1, 8x test-time augmentation. '
             'Training recipe identical to MariNeXt.', '',
             'Classes: ' + '; '.join(f'**{C.TARGET_CLASSES[c]}** = ' + ', '.join(C.ORIGINAL_CLASSES[o] for o, t in sorted(C.MAPPING.items()) if t == c)
                                     for c in ids)
             + ('' if all(t != C.IGNORE_ID for t in C.MAPPING.values()) else
                '; ignored: ' + ', '.join(C.ORIGINAL_CLASSES[o] for o, t in sorted(C.MAPPING.items()) if t == C.IGNORE_ID)), '',
             '## Table 1: SegFormer per run', '',
             '| Run | Seed | Best epoch | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Single pass F1 (%) | Last epoch F1 (%) |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for r, x in df.iterrows():
        lines.append(f'| {r} | {int(x.seed)} | {int(x.best_epoch)} | {p(x.macro_f1)} | {p(x.miou)} | {p(x.oa)} | {p(x.macro_precision)} | '
                     f'{p(x.macro_recall)} | {x.kappa:.3f} | {p(x.single_pass_macro_f1)} | {p(x.final_epoch_macro_f1)} |')
    lines += ['', '## Table 2: all models on the same test pixels', '',
              'Models trained on more classes are scored after merging their predictions and labels into these classes '
              '(sum of the confusion-matrix blocks). mean ± std over runs where there are several.', '',
              '| Model | Runs | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa | Test pixels |', '|---|---|---|---|---|---|---|---|---|']
    for mdl in order:
        s = ovd[ovd.model == mdl].set_index('metric')
        lines.append(f'| {mdl} | {int(s.runs.iloc[0])} | ' + ' | '.join(ms_(s.loc[m, 'mean'], s.loc[m, 'std']) for m in
                     ['macro_f1', 'miou', 'oa', 'macro_precision', 'macro_recall']) +
                     f' | {s.loc["kappa", "mean"]:.3f} | {int(s.n_pixels.iloc[0]):,} |')
    for t, (met, name) in enumerate([('f1', 'F1'), ('iou', 'IoU'), ('precision', 'precision'), ('recall', 'recall')], 3):
        lines += ['', f'## Table {t}: class-wise {name} (%)', '',
                  '| Model | ' + ' | '.join(C.CLASSES) + ' |', '|---|' + '---|' * C.NUM_CLASSES]
        for mdl in order:
            s = cld[cld.model == mdl]
            lines.append(f'| {mdl} | ' + ' | '.join(ms_(v, sd) for v, sd in zip(s[f'{met}_mean'], s[f'{met}_std'])) + ' |')
    mp = metrics_from_cm(pooled)
    lines += ['', '## Confusion matrix of SegFormer (row-normalised, %, runs pooled)', '',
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
    lines += ['', 'Notes: metrics follow the MariNeXt conventions (metrics.py); with all classes present they equal the '
              'sklearn values of the Random Forest scripts. Reference rows are read from their own result folders and never '
              'changed. MariNeXt (SegNeXt: convolutional attention) is trained with the same recipe and inputs; the Random Forest, LightGBM and SVM are pixel classifiers on 25 features '
              '(11 bands, 8 indices, 6 GLCM textures).']
    open(os.path.join(d, 'comparison_report.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    if vals:
        viz.val_curves_all_runs(vals, os.path.join(d, 'validation_macro_f1_all_runs.png'))
    c = ovd[(ovd.key == 'segformer') & (ovd.metric == 'macro_f1')]
    log(f'compare: SegFormer ({len(df)} run(s)) test macro F1 {p(c["mean"].iloc[0])}  -> {d}')


# ============================================================ main
def main(args):
    stages = STAGES if 'all' in args.stages else args.stages
    out = args.out or C.RESULTS
    os.makedirs(out, exist_ok=True)
    log = Logger(os.path.join(out, 'logs', 'pipeline.log'))
    write_config(args, out)
    log(f'{C.EXPERIMENT}: SegFormer-B0, {C.FEATURE_SET} ({C.IN_CHANS} channels); stages {stages}; runs {args.runs}; out {out}')
    if args.max_patches:
        D.MAX_PATCHES = args.max_patches
        log(f'SMOKE TEST: only the first {args.max_patches} patches of each split')
    data = Splits(log)
    if 'labels' in stages:
        D.class_distribution_report(out, log)
    if {'model_summary', 'train', 'test'} & set(stages):
        import torch
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        log(f'device: {device}' + (f' ({torch.cuda.get_device_name(0)})' if device.type == 'cuda' else ''))
    if 'model_summary' in stages:
        model_summary(out, log)
    for r in args.runs:
        seed = C.RUN_SEEDS[r]
        rlog = Logger(os.path.join(out, f'run_{r}', 'logs', f'run_{r}.log'))
        if 'train' in stages and not os.path.exists(os.path.join(out, f'run_{r}', 'training', 'TRAINING_COMPLETE.json')):
            from engine import train_run
            rlog(f'training run_{r} (seed {seed}), SegFormer-B0, {C.IN_CHANS} features, {C.NUM_CLASSES} classes')
            (Xtr, Ytr, _), (Xv, Yv, _) = data('train'), data('val')
            train_run(os.path.join(out, f'run_{r}'), dict(train=Xtr, labels_train=Ytr, val=Xv, labels_val=Yv),
                      C.IN_CHANS, seed, hp_from_args(args), device, rlog, num_workers=C.NUM_WORKERS)
            del Xtr, Ytr, Xv, Yv
        if 'test' in stages:
            data.drop('train')
            test_run(out, data, r, seed, device, rlog, keep_resume=args.keep_resume)
    if 'compare' in stages:
        compare(out, args.runs, log)
    log('done')


def parse_args(argv=None):
    from config_tools import FEATURE_SETS, DEFAULT_FEATURE_SET
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--features', default=DEFAULT_FEATURE_SET, choices=list(FEATURE_SETS),
                   help='input: bands11_indices8 (19 channels, default) or bands11 (the 11 bands only)')
    p.add_argument('--runs', nargs='+', type=int, default=[1], help='runs to train / test (run k uses seed k-1)')
    p.add_argument('--stages', nargs='+', default=['all'], choices=STAGES + ['all'])
    p.add_argument('--out', default=None, help='output folder (default: results_19ch or results_11band next to config.py)')
    p.add_argument('--epochs', type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument('--max_patches', type=int, default=0, help=argparse.SUPPRESS)      # smoke test only
    p.add_argument('--keep_resume', action='store_true', help=argparse.SUPPRESS)
    return p.parse_args(argv)
