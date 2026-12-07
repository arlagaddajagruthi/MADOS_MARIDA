"""
19-channel MariNeXt pipeline: 11 Sentinel-2 bands + 8 spectral indices (NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI),
5 independent training runs, full evaluation and cross-run comparison.

Stages (run in order; every stage is resumable and skips work that is already done):
  prepare        MADOS GeoTIFFs -> raw cube + labels (memory maps)       -> 01_data_preparation/
  features       spectral indices + standardisation -> feature cube        -> 02_feature_extraction/
  model_summary  architecture, parameter counts, layer output shapes       -> 03_model_architecture/
  train          5 runs (seed = run - 1)                                   -> run_k/{logs,training,validation,checkpoints}
  test           best-val EMA checkpoint on the untouched test split       -> run_k/{test_predictions,test_evaluation,
                 (8x TTA + single pass) + val split with TTA, intermediate      validation/final_val_evaluation,
                 activations                                                     intermediate_features}
  compare        mean +- std over runs, comparison with the 11-band runs   -> 99_comparison/

Example (Colab):
  python run_pipeline.py --mados /content/MADOS --cache /content/cache --out /content/drive/MyDrive/.../results_19ch_indices \
                         --stages all --runs 1 2 3 4 5
"""
import os, sys, json, glob, time, argparse, platform, hashlib, shutil
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config as C
from data_prep import stage1_prepare, stage2_features, impute
from spectral_indices import compute_indices
from metrics import metrics_from_cm, overall_row, per_class_df, table1_md, table2_md
import visualize as viz

STAGES = ['prepare', 'features', 'model_summary', 'train', 'test', 'compare']


class Logger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True); self.path = path

    def __call__(self, msg):
        line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
        print(line, flush=True)
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def feature_paths(cache, fs):
    p = {s: os.path.join(cache, f'features_{fs}_{s}.npy') for s in ['train', 'val', 'test']}
    p.update({f'labels_{s}': os.path.join(cache, f'labels_{s}.npy') for s in ['train', 'val', 'test']})
    return p


def names(cache, split):
    return [n for n in open(os.path.join(cache, f'names_{split}.txt')).read().split('\n') if n]


# ============================================================ stage: config snapshot
def write_config(args, out):
    d = os.path.join(out, '00_config'); os.makedirs(d, exist_ok=True)
    cfg = dict(command=' '.join(sys.argv), arguments=vars(args), feature_set=args.feature_set,
               features=C.FEATURE_SETS[args.feature_set], index_definitions=C.INDEX_FORMULAS,
               bands=C.BANDS, wavelengths_nm=C.WAVELENGTHS_NM, classes=C.CLASSES,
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
    json.dump(cfg, open(os.path.join(d, f'pipeline_config_{time.strftime("%Y%m%d_%H%M%S")}.json'), 'w', encoding='utf-8'), indent=2, default=str)


def hp_from_args(a):
    hp = dict(C.TRAIN)
    hp.update(epochs=a.epochs, batch=a.batch, lr=a.lr, snapshot_epochs=a.snapshot_epochs)
    return hp


# ============================================================ stage: model summary
def _shape(o):
    import torch
    if torch.is_tensor(o):
        return tuple(o.shape)
    if isinstance(o, dict):
        return {k: _shape(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_shape(t) for t in o]
    return str(type(o).__name__)


def model_summary(out, in_chans, log):
    import torch
    from model import MariNeXt, count_parameters
    d = os.path.join(out, '03_model_architecture'); os.makedirs(d, exist_ok=True)
    m = MariNeXt(in_chans=in_chans).eval()
    rows, total = count_parameters(m)
    pd.DataFrame(rows + [('TOTAL', total)], columns=['module', 'parameters']).to_csv(
        os.path.join(d, 'parameter_counts.csv'), index=False)
    shapes = []
    hooks = []
    for n, mod in m.named_modules():
        if n.count('.') <= 2 and n and not isinstance(mod, torch.nn.ModuleList):
            hooks.append(mod.register_forward_hook(
                lambda mod, i, o, n=n: shapes.append((n, type(mod).__name__, _shape(o)))))
    torch.manual_seed(0)
    with torch.no_grad():
        out_t, inter = m(torch.zeros(1, in_chans, 240, 240), return_intermediate=True)
    for h in hooks:
        h.remove()
    pd.DataFrame(shapes, columns=['module', 'type', 'output_shape']).to_csv(os.path.join(d, 'layer_output_shapes.csv'), index=False)
    dims = {k: list(v.shape) for k, v in inter.items()}
    dims['input'] = [1, in_chans, 240, 240]; dims['logits_upsampled'] = [1, C.NUM_CLASSES, 240, 240]
    json.dump(dict(input_channels=in_chans, features=C.FEATURE_SETS[args.feature_set], n_parameters=total,
                   first_layer='backbone.patch_embed1.proj.0: Conv2d(%d -> 16, 3x3, stride 2)' % in_chans,
                   n_parameters_11_band_model=count_parameters(MariNeXt(in_chans=11))[1],
                   feature_dimensions=dims), open(os.path.join(d, 'model_summary.json'), 'w', encoding='utf-8'), indent=2)
    open(os.path.join(d, 'architecture.txt'), 'w', encoding='utf-8').write(str(m))
    log(f'model summary: {in_chans} input channels, {total:,} parameters; logits {tuple(out_t.shape)} at 1/4 resolution')


# ============================================================ stage: test (one run)
def test_run(out, cache, fs, run, seed, device, log, keep_resume=False):
    import torch
    from model import MariNeXt
    from engine import predict_split, write_evaluation
    rd = os.path.join(out, f'run_{run}')
    in_chans = len(C.FEATURE_SETS[fs]); fp = feature_paths(cache, fs)
    done = os.path.join(rd, 'test_evaluation', 'TEST_COMPLETE.json')
    if os.path.exists(done):
        log(f'run_{run}: test already complete'); return
    ck_best = os.path.join(rd, 'checkpoints', 'best_model_ema.pth')
    ck_final = os.path.join(rd, 'checkpoints', 'final_model_ema.pth')
    if not os.path.exists(ck_final):
        raise FileNotFoundError(f'run_{run}: training not finished ({ck_final} missing)')
    best_info = json.load(open(os.path.join(rd, 'training', 'TRAINING_COMPLETE.json')))
    tn = names(cache, 'test'); vn = names(cache, 'val')
    summary = dict(run=run, seed=seed, best_epoch=best_info['best_epoch'], test_patches=len(tn))
    for tag, ck in [('best_val_ema', ck_best), ('final_epoch_ema', ck_final)]:
        model = MariNeXt(in_chans=in_chans).to(device)
        model.load_state_dict(torch.load(ck, map_location=device)); model.eval()
        log(f'run_{run}: testing {tag} ({os.path.basename(ck)}) on {len(tn)} test patches, 8x TTA')
        r = predict_split(model, fp['test'], fp['labels_test'], tn, device, seed, log)
        title = f'run_{run} ({fs}), {tag}, test'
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
                            class_names=np.array(C.CLASSES), note=np.array('class index 0..14 = config.CLASSES order'))
        r['per_patch'].to_csv(os.path.join(pdir, f'test_per_patch_results_{tag}.csv'), index=False)
        if tag == 'best_val_ema':
            # sample prediction figure: 6 test patches with the most annotated classes
            Y = np.load(fp['labels_test'], mmap_mode='r'); Xr = np.load(os.path.join(cache, 'raw_bands_test.npy'), mmap_mode='r')
            div = [len(np.unique(np.asarray(Y[i])[np.asarray(Y[i]) >= 0])) for i in range(len(tn))]
            pick = list(np.argsort(div, kind='stable')[::-1][:6])
            items = [(tn[i], impute(np.asarray(Xr[i])), np.asarray(Y[i]), r['P_tta'][i]) for i in pick]
            viz.sample_predictions(items[:3], os.path.join(pdir, 'sample_predictions_1.png'), f'run_{run}: test predictions')
            viz.sample_predictions(items[3:], os.path.join(pdir, 'sample_predictions_2.png'), f'run_{run}: test predictions')
            # validation split with the same protocol
            log(f'run_{run}: validation split with 8x TTA')
            rv = predict_split(model, fp['val'], fp['labels_val'], vn, device, seed, log)
            vdir = os.path.join(rd, 'validation', 'final_val_evaluation')
            mv = write_evaluation(vdir, rv['cm_tta'], 'tta', f'run_{run} ({fs}), best_val_ema, validation (8x TTA)')
            rv['per_patch'].to_csv(os.path.join(vdir, 'val_per_patch_results.csv'), index=False)
            summary['validation_best_val_ema_tta'] = {k: float(v) for k, v in overall_row(mv).items()}
            intermediate(model, fp, cache, tn, pick[:3], rd, run, seed, device)
        del model
        torch.cuda.empty_cache() if device.type == 'cuda' else None
    json.dump(summary, open(done, 'w', encoding='utf-8'), indent=2)
    # training and testing are both finished: the resume checkpoint (model + EMA + optimizer state) is no longer needed
    resume_f = os.path.join(rd, 'checkpoints', 'resume_checkpoint.pth')
    if not keep_resume and os.path.exists(resume_f):
        os.remove(resume_f); log(f'run_{run}: removed {os.path.basename(resume_f)} (use --keep_resume to keep it)')
    b = summary['best_val_ema']['tta']
    log(f'run_{run}: TEST (best-val EMA, 8x TTA) macro F1 {100 * b["macro_f1"]:.2f}  mIoU {100 * b["miou"]:.2f}  OA {100 * b["oa"]:.2f}')


def intermediate(model, fp, cache, tn, pick, rd, run, seed, device):
    import torch
    from engine import seed_all
    d = os.path.join(rd, 'intermediate_features'); os.makedirs(d, exist_ok=True)
    X = np.load(fp['test'], mmap_mode='r')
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


# ============================================================ stage: compare
def baseline_metrics(base_dir):
    """11-band runs from Test_Evaluation/five_runs (same test split, same TTA protocol)."""
    if not base_dir or not os.path.isdir(base_dir):
        return None
    out = {}
    for f in sorted(glob.glob(os.path.join(base_dir, 'confusion_matrix_counts_run_*.csv'))):
        k = os.path.basename(f)[len('confusion_matrix_counts_'):-4]
        out[k] = pd.read_csv(f, index_col=0).values.astype(np.int64)
    return out or None


def compare(out, runs, fs, base_dir, log):
    d = os.path.join(out, '99_comparison'); os.makedirs(d, exist_ok=True)
    rows, pcs, cms, rowps, vals = {}, {}, {}, [], {}
    for r in runs:
        ev = os.path.join(out, f'run_{r}', 'test_evaluation', 'best_val_ema')
        f = os.path.join(ev, 'confusion_matrix_counts_tta.npy')
        if not os.path.exists(f):
            log(f'compare: run_{r} has no test results yet - skipped'); continue
        cm = np.load(f); m = metrics_from_cm(cm)
        info = json.load(open(os.path.join(out, f'run_{r}', 'test_evaluation', 'TEST_COMPLETE.json')))
        rows[f'run_{r}'] = dict(seed=C.RUN_SEEDS[r], best_epoch=info['best_epoch'], **overall_row(m),
                                single_pass_macro_f1=info['best_val_ema']['single_pass']['macro_f1'],
                                single_pass_miou=info['best_val_ema']['single_pass']['miou'],
                                single_pass_oa=info['best_val_ema']['single_pass']['oa'],
                                final_epoch_macro_f1=info['final_epoch_ema']['tta']['macro_f1'],
                                final_epoch_miou=info['final_epoch_ema']['tta']['miou'],
                                final_epoch_oa=info['final_epoch_ema']['tta']['oa'])
        pcs[f'run_{r}'] = per_class_df(m); cms[f'run_{r}'] = cm
        rowps.append(cm / np.maximum(cm.sum(1, keepdims=True), 1))
        h = os.path.join(out, f'run_{r}', 'training', 'training_history.csv')
        if os.path.exists(h):
            vals[f'run_{r}'] = pd.read_csv(h)
    if not rows:
        log('compare: nothing to compare yet'); return
    df = pd.DataFrame(rows).T
    num = df.columns.drop(['n_pixels', 'n_classes_present'])
    df[num] = df[num].astype(float)
    stats = pd.DataFrame({'mean': df[num].mean(), 'std': df[num].std(ddof=1), 'min': df[num].min(), 'max': df[num].max()})
    df.to_csv(os.path.join(d, 'per_run_overall_metrics_test.csv'))
    stats.to_csv(os.path.join(d, 'overall_metrics_mean_std_test.csv'))

    # class-wise mean +- std
    K = C.NUM_CLASSES; cls_rows = []
    for c in range(K):
        row = dict(class_name=C.CLASSES[c], abbr=C.CLASS_ABBR[c], gt_pixels=int(next(iter(pcs.values())).gt_pixels[c]))
        for met in ['precision', 'recall', 'f1', 'iou']:
            v = np.array([pcs[r][met][c] for r in pcs], float)
            row[f'{met}_mean'] = np.nanmean(v) if np.isfinite(v).any() else np.nan
            row[f'{met}_std'] = np.nanstd(v, ddof=1) if np.isfinite(v).sum() > 1 else np.nan
            for r, x in zip(pcs, v):
                row[f'{met}_{r}'] = x
        cls_rows.append(row)
    cdf = pd.DataFrame(cls_rows); cdf.to_csv(os.path.join(d, 'classwise_metrics_mean_std_test.csv'), index=False)
    # same layout as the 11-band Test_Evaluation/five_runs/classwise_metrics_5runs.csv (percent, 2 decimals)
    bl = pd.DataFrame({'class': C.CLASS_ABBR, 'gt_pixels': cdf.gt_pixels,
                       **{f'{met}_mean': 100 * cdf[f'{met}_mean'] for met in ['recall', 'precision', 'f1', 'iou']},
                       **{f'{met}_{r}': 100 * cdf[f'{met}_{r}'] for met in ['recall', 'iou', 'f1'] for r in pcs}})
    bl.round(2).to_csv(os.path.join(d, 'classwise_metrics_19ch_runs.csv'), index=False)

    # pointer for the SHAP step: the run with the best test macro F1 (8x TTA, best-val EMA checkpoint)
    best_run = df['macro_f1'].astype(float).idxmax()
    stats_f = os.path.join(out, '02_feature_extraction', 'feature_normalisation_statistics.json')
    json.dump(dict(run=best_run, selection='highest test macro F1 (8x TTA) among runs ' + ', '.join(df.index),
                   test_macro_f1=float(df.loc[best_run, 'macro_f1']), test_miou=float(df.loc[best_run, 'miou']),
                   checkpoint=os.path.abspath(os.path.join(out, best_run, 'checkpoints', 'best_model_ema.pth')),
                   feature_set=fs, in_chans=len(C.FEATURE_SETS[fs]), features=C.FEATURE_SETS[fs],
                   normalisation_statistics=os.path.abspath(stats_f),
                   bands_mean=C.BANDS_MEAN.tolist(), bands_std=C.BANDS_STD.tolist(), z_clip_indices=C.Z_CLIP,
                   classes=C.CLASSES, patch_size=C.PATCH,
                   note='load with model.MariNeXt(in_chans=in_chans); output logits at 1/4 resolution, upsample x4 bilinear'),
              open(os.path.join(out, 'MODEL_FOR_SHAP.json'), 'w', encoding='utf-8'), indent=2)

    # confusion matrices: pooled counts and mean of the per-run row percentages
    pooled = sum(cms.values()); mean_rowp = np.mean(rowps, 0); std_rowp = np.std(rowps, 0, ddof=1) if len(rowps) > 1 else 0 * mean_rowp
    pd.DataFrame(pooled, index=C.CLASSES, columns=C.CLASSES).to_csv(os.path.join(d, 'confusion_matrix_counts_pooled_all_runs.csv'))
    pd.DataFrame(100 * mean_rowp, index=C.CLASSES, columns=C.CLASSES).round(2).to_csv(os.path.join(d, 'confusion_matrix_row_percent_mean_over_runs.csv'))
    pd.DataFrame(100 * std_rowp, index=C.CLASSES, columns=C.CLASSES).round(2).to_csv(os.path.join(d, 'confusion_matrix_row_percent_std_over_runs.csv'))
    viz.confusion_heatmaps(pooled, os.path.join(d, 'confusion_matrix_counts_pooled_all_runs.png'),
                           os.path.join(d, 'confusion_matrix_row_percent_pooled_all_runs.png'), f'{fs}: all runs pooled')

    # baseline (11 bands, published checkpoints)
    base = baseline_metrics(base_dir); bmean = None; bpc = None
    if base:
        bm = {k: metrics_from_cm(v) for k, v in base.items()}
        bdf = pd.DataFrame({k: overall_row(v) for k, v in bm.items()}).T.astype(float)
        bdf.to_csv(os.path.join(d, 'baseline_11band_per_run_overall_metrics_test.csv'))
        bmean = bdf.mean().to_dict()
        bpc = {met: np.array([[per_class_df(v)[met][c] for c in range(K)] for v in bm.values()], float) for met in ['precision', 'recall', 'f1', 'iou']}
        cmp = []
        for met in ['macro_f1', 'miou', 'oa', 'macro_precision', 'macro_recall', 'kappa']:
            cmp.append(dict(metric=met, indices19_mean=df[met].mean(), indices19_std=df[met].std(ddof=1),
                            bands11_mean=bdf[met].mean(), bands11_std=bdf[met].std(ddof=1),
                            difference_mean=df[met].mean() - bdf[met].mean()))
        pd.DataFrame(cmp).to_csv(os.path.join(d, 'comparison_19ch_vs_11band_baseline.csv'), index=False)
        cc = []
        for c in range(K):
            r_ = dict(class_name=C.CLASSES[c])
            for met in ['f1', 'iou', 'recall', 'precision']:
                r_[f'{met}_19ch_mean'] = cdf[f'{met}_mean'][c]; r_[f'{met}_11band_mean'] = np.nanmean(bpc[met][:, c])
                r_[f'{met}_difference'] = r_[f'{met}_19ch_mean'] - r_[f'{met}_11band_mean']
            cc.append(r_)
        pd.DataFrame(cc).to_csv(os.path.join(d, 'classwise_comparison_19ch_vs_11band_baseline.csv'), index=False)

    # markdown report
    f1p = lambda v: '–' if pd.isna(v) else f'{100 * v:.1f}'
    pm = lambda met: f'{100 * df[met].mean():.1f} ± {100 * df[met].std(ddof=1):.1f}' if len(df) > 1 else f1p(df[met].iloc[0])
    lines = [f'# 19-channel MariNeXt ({fs}): test results over {len(df)} runs', '',
             'Untouched MADOS test split, annotated pixels only, EMA checkpoint with the best validation macro F1, '
             '8x test-time augmentation (as the original evaluation.py).', '',
             '## Table 1: per-run and mean ± std', '',
             '| Run | Seed | Best epoch | Macro F1 (%) | mIoU (%) | OA (%) | Macro P (%) | Macro R (%) | Kappa |', '|---|---|---|---|---|---|---|---|---|']
    for r, x in df.iterrows():
        lines.append(f'| {r} | {int(x.seed)} | {int(x.best_epoch)} | {f1p(x.macro_f1)} | {f1p(x.miou)} | {f1p(x.oa)} | '
                     f'{f1p(x.macro_precision)} | {f1p(x.macro_recall)} | {x.kappa:.3f} |')
    lines.append(f'| **mean ± std** | | | **{pm("macro_f1")}** | **{pm("miou")}** | **{pm("oa")}** | {pm("macro_precision")} | '
                 f'{pm("macro_recall")} | {df.kappa.mean():.3f} ± {df.kappa.std(ddof=1) if len(df) > 1 else 0:.3f} |')
    if bmean:
        lines.append(f'| 11-band MariNeXt (published checkpoints, mean of {len(base)}) | | | {f1p(bmean["macro_f1"])} | {f1p(bmean["miou"])} | '
                     f'{f1p(bmean["oa"])} | {f1p(bmean["macro_precision"])} | {f1p(bmean["macro_recall"])} | {bmean["kappa"]:.3f} |')
    lines += ['', '## Class-wise F1 and IoU (%), mean ± std over runs', '',
              '| Class | GT pixels | F1 | IoU | Precision | Recall |' + (' F1, 11-band | Δ F1 |' if bpc is not None else ''),
              '|---|---|---|---|---|---|' + ('---|---|' if bpc is not None else '')]
    for c, x in cdf.iterrows():
        s = lambda met: f'{f1p(x[met + "_mean"])} ± {f1p(x[met + "_std"])}'
        extra = ''
        if bpc is not None:
            b = np.nanmean(bpc['f1'][:, c]); extra = f' {f1p(b)} | ' + ('–' if pd.isna(x.f1_mean) or pd.isna(b) else f'{100 * (x.f1_mean - b):+.1f}') + ' |'
        lines.append(f'| {x.class_name} | {x.gt_pixels:,} | {s("f1")} | {s("iou")} | {s("precision")} | {s("recall")} |' + extra)
    mrow = metrics_from_cm(pooled)
    lines += ['', '## Confusion matrix: mean over runs of the row-normalised matrices (%)', '',
              table2_md_mean(mean_rowp, cdf, df), '',
              '## Validation (best epoch, single pass, EMA) per run', '',
              '| Run | Best epoch | Val macro F1 (%) | Val mIoU (%) | Training time (min) |', '|---|---|---|---|---|']
    for r, h in vals.items():
        be = int(df.loc[r, 'best_epoch']); hb = h[h.epoch == be].iloc[0]
        lines.append(f'| {r} | {be} | {100 * hb.val_macro_f1_ema:.1f} | {100 * hb.val_miou_ema:.1f} | {h.epoch_time_s.sum() / 60:.0f} |')
    open(os.path.join(d, 'comparison_report.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

    viz.runs_overall_bars(df, os.path.join(d, 'overall_metrics_per_run.png'), f'{fs}: test metrics per run', baseline=bmean)
    for met in ['f1', 'iou', 'precision', 'recall']:
        arr = np.array([pcs[r][met].values for r in pcs], float)
        viz.classwise_runs(arr, met.upper() if met == 'iou' else met.capitalize(),
                           os.path.join(d, f'classwise_{met}_mean_std.png'), f'{fs}: class-wise {met} over runs',
                           baseline=np.nanmean(bpc[met], 0) if bpc is not None else None)
    if vals:
        viz.val_curves_all_runs(vals, os.path.join(d, 'validation_macro_f1_all_runs.png'))
        viz.val_curves_all_runs(vals, os.path.join(d, 'validation_miou_all_runs.png'), col='val_miou_ema', ylabel='validation mIoU (EMA, %)')
    log(f'compare: {len(df)} runs  macro F1 {pm("macro_f1")}  mIoU {pm("miou")}  OA {pm("oa")}  -> {d}')


def table2_md_mean(rowp, cdf, df):
    K = C.NUM_CLASSES
    lines = ['| GT \\ Pred | ' + ' | '.join(C.CLASS_ABBR) + ' | Recall (%) |', '|' + '---|' * (K + 2)]
    for i in range(K):
        cells = [f'{100 * rowp[i, j]:.1f}' for j in range(K)]; cells[i] = f'**{cells[i]}**'
        lines.append(f'| **{C.CLASS_ABBR[i]}** | ' + ' | '.join(cells) + f' | {100 * cdf.recall_mean[i]:.1f} |')
    lines.append('| **IoU (%)** | ' + ' | '.join(f'{100 * v:.1f}' for v in cdf.iou_mean) + f' | **mIoU: {100 * df.miou.mean():.1f}** |')
    lines.append('| **Precision (%)** | ' + ' | '.join(f'{100 * v:.1f}' for v in cdf.precision_mean) + f' | **OA: {100 * df.oa.mean():.1f}** |')
    lines.append('| **F1 (%)** | ' + ' | '.join(f'{100 * v:.1f}' for v in cdf.f1_mean) + f' | **Macro F1: {100 * df.macro_f1.mean():.1f}** |')
    return '\n'.join(lines)


# ============================================================ main
def main(argv=None):
    global args
    if hasattr(sys.stdout, 'reconfigure'):   # Windows: log lines contain ± etc.; cp1252 stdout would raise
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mados', required=True, help='MADOS root (Scene_* folders and splits/)')
    p.add_argument('--cache', required=True, help='fast local folder for the .npy memory maps (~20 GB)')
    p.add_argument('--out', required=True, help='results folder (e.g. on Google Drive)')
    p.add_argument('--stages', nargs='+', default=['all'], choices=STAGES + ['all'])
    p.add_argument('--runs', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    p.add_argument('--feature_set', default='bands11_indices8', choices=list(C.FEATURE_SETS))
    p.add_argument('--epochs', type=int, default=C.TRAIN['epochs'])
    p.add_argument('--batch', type=int, default=C.TRAIN['batch'])
    p.add_argument('--lr', type=float, default=C.TRAIN['lr'])
    p.add_argument('--snapshot_epochs', nargs='*', type=int, default=[45], help='also keep the EMA weights of these epochs')
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--amp', action='store_true', help='mixed precision (faster, not used by the original)')
    p.add_argument('--baseline_dir', default=None, help='Test_Evaluation/five_runs of the 11-band model, for the comparison')
    p.add_argument('--keep_resume', action='store_true',
                   help='keep checkpoints/resume_checkpoint.pth after a run is tested (deleted by default)')
    p.add_argument('--max_patches', type=int, default=0, help='smoke test only: use the first N patches of each split')
    args = p.parse_args(argv)
    stages = STAGES if 'all' in args.stages else args.stages
    os.makedirs(args.out, exist_ok=True)
    log = Logger(os.path.join(args.out, 'logs', 'pipeline.log'))
    write_config(args, args.out)
    log(f'stages {stages}; runs {args.runs}; feature set {args.feature_set}; out {args.out}')
    if args.max_patches:
        import data_prep
        data_prep.MAX_PATCHES = args.max_patches
        log(f'SMOKE TEST: only the first {args.max_patches} patches of each split')

    fs = args.feature_set; in_chans = len(C.FEATURE_SETS[fs])
    if 'prepare' in stages:
        stage1_prepare(args.mados, args.cache, os.path.join(args.out, '01_data_preparation'), log)
    if 'features' in stages:
        stage2_features(args.cache, os.path.join(args.out, '02_feature_extraction'), fs, log)
    if {'model_summary', 'train', 'test'} & set(stages):
        import torch
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        log(f'device: {device}' + (f' ({torch.cuda.get_device_name(0)})' if device.type == 'cuda' else ''))
    if 'model_summary' in stages:
        model_summary(args.out, in_chans, log)
    for r in args.runs:
        seed = C.RUN_SEEDS[r]
        rlog = Logger(os.path.join(args.out, f'run_{r}', 'logs', f'run_{r}.log'))
        both = lambda m, rlog=rlog: (rlog(m), open(log.path, 'a', encoding='utf-8').write(f'    [run_{r}] {m}\n'))
        if 'train' in stages:
            from engine import train_run
            both(f'training run_{r} (seed {seed})')
            train_run(os.path.join(args.out, f'run_{r}'), feature_paths(args.cache, fs), in_chans, seed,
                      hp_from_args(args), device, rlog, num_workers=args.num_workers, amp=args.amp)
        if 'test' in stages:
            test_run(args.out, args.cache, fs, r, seed, device, rlog, keep_resume=args.keep_resume)
    if 'compare' in stages:
        compare(args.out, args.runs, fs, args.baseline_dir, log)
    log('done')


if __name__ == '__main__':
    main()
