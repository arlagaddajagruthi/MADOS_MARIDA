"""
Stage 1 - data preparation   : MADOS GeoTIFFs -> raw reflectance cube (N, 11, 240, 240) + labels (N, 240, 240)
Stage 2 - feature extraction : raw cube -> standardised feature cube (N, C, 240, 240), C = 11 (+ 8 indices)

Loading reproduces ../utils/dataset.py: bands sorted by wavelength, 20 m / 60 m bands upsampled to 10 m with
nearest neighbour (pixel replication), NaN imputed with the band means, labels 1..15 -> 0..14 and 0 -> -1.
Arrays are written as .npy memory maps in CACHE_DIR, so training does not keep everything in RAM.
"""
import os, glob, json, time
import numpy as np
import pandas as pd

from config import (BANDS, BANDS_MEAN, BANDS_STD, INDICES, INDEX_FORMULAS, FEATURE_SETS, CLASSES,
                    NUM_CLASSES, PATCH, Z_CLIP, NORMALIZED_DIFFERENCE, WAVELENGTHS_NM, NATIVE_RES_M)
from spectral_indices import compute_indices
import visualize as viz

try:
    import tifffile
    _read = tifffile.imread
except ImportError:                                   # pragma: no cover
    from PIL import Image
    _read = lambda p: np.array(Image.open(p))

SPLITS = ['train', 'val', 'test']
MAX_PATCHES = 0          # >0 only for the smoke test (first N patches of each split)


def split_names(mados_root, split):
    n = [l.strip() for l in open(os.path.join(mados_root, 'splits', f'{split}_X.txt')) if l.strip()]
    return n[:MAX_PATCHES] if MAX_PATCHES else n


def load_patch_raw(mados_root, name):
    scene, crop = name.rsplit('_', 1)
    files = glob.glob(os.path.join(mados_root, scene, '*', f'{scene}_L2R_rhorc_*_{crop}.tif'))
    files = sorted(files, key=lambda p: int(p.split('_')[-2]))
    if len(files) != 11:
        raise FileNotFoundError(f'{name}: expected 11 band files, found {len(files)}')
    bands = []
    for f in files:
        a = _read(f).astype(np.float32)
        k = int(os.path.basename(os.path.dirname(f))) // 10
        if k > 1:
            a = np.repeat(np.repeat(a, k, 0), k, 1)
        bands.append(a)
    raw = np.stack(bands)
    lab = _read(os.path.join(mados_root, scene, '10', f'{scene}_L2R_cl_{crop}.tif')).astype(np.int16) - 1
    return raw, lab.astype(np.int8)


# ============================================================== stage 1
def stage1_prepare(mados_root, cache_dir, report_dir, log):
    os.makedirs(cache_dir, exist_ok=True); os.makedirs(report_dir, exist_ok=True)
    summary = {'mados_root': mados_root, 'patch_size': PATCH, 'bands': BANDS, 'splits': {}}
    count_rows = []
    nan_tot = {s: np.zeros(11, np.int64) for s in SPLITS}
    for split in SPLITS:
        names = split_names(mados_root, split)
        f_raw = os.path.join(cache_dir, f'raw_bands_{split}.npy')
        f_lab = os.path.join(cache_dir, f'labels_{split}.npy')
        done = os.path.join(cache_dir, f'.stage1_{split}_done')
        if not os.path.exists(done):
            t = time.time()
            X = np.lib.format.open_memmap(f_raw, 'w+', np.float32, (len(names), 11, PATCH, PATCH))
            Y = np.lib.format.open_memmap(f_lab, 'w+', np.int8, (len(names), PATCH, PATCH))
            for i, n in enumerate(names):
                raw, lab = load_patch_raw(mados_root, n)
                X[i] = raw; Y[i] = lab
                if (i + 1) % 200 == 0:
                    log(f'  stage1 {split}: {i + 1}/{len(names)} patches')
            X.flush(); Y.flush(); del X, Y
            open(os.path.join(cache_dir, f'names_{split}.txt'), 'w', encoding='utf-8').write('\n'.join(names))
            open(done, 'w', encoding='utf-8').write('ok')
            log(f'stage1 {split}: {len(names)} patches loaded in {time.time() - t:.0f}s')
        X = np.load(f_raw, mmap_mode='r'); Y = np.load(f_lab, mmap_mode='r')
        cnt = np.zeros(NUM_CLASSES, np.int64); ann = 0
        for i in range(len(names)):
            y = np.asarray(Y[i]); m = y >= 0
            cnt += np.bincount(y[m].astype(np.int64), minlength=NUM_CLASSES); ann += int(m.sum())
            nan_tot[split] += np.isnan(np.asarray(X[i])).sum((1, 2))
        summary['splits'][split] = dict(patches=len(names), shape_raw=list(X.shape), shape_labels=list(Y.shape),
                                        total_pixels=int(np.prod(Y.shape)), annotated_pixels=ann,
                                        classes_present=int((cnt > 0).sum()),
                                        nan_pixels_per_band=dict(zip(BANDS, nan_tot[split].tolist())))
        for c in range(NUM_CLASSES):
            count_rows.append(dict(split=split, class_index=c, class_name=CLASSES[c], pixels=int(cnt[c])))
    cdf = pd.DataFrame(count_rows)
    cdf.pivot(index='class_name', columns='split', values='pixels').loc[CLASSES][SPLITS].to_csv(
        os.path.join(report_dir, 'class_pixel_counts_per_split.csv'))
    json.dump(summary, open(os.path.join(report_dir, 'dataset_summary.json'), 'w', encoding='utf-8'), indent=2)

    # raw band statistics on the training split (all pixels, after NaN imputation)
    X = np.load(os.path.join(cache_dir, 'raw_bands_train.npy'), mmap_mode='r')
    s = np.zeros(11); s2 = np.zeros(11); n = 0; mn = np.full(11, np.inf); mx = np.full(11, -np.inf)
    rng = np.random.default_rng(0); sample = []
    for i in range(X.shape[0]):
        r = impute(np.asarray(X[i]))
        f = r.reshape(11, -1).astype(np.float64)
        s += f.sum(1); s2 += (f ** 2).sum(1); n += f.shape[1]
        mn = np.minimum(mn, f.min(1)); mx = np.maximum(mx, f.max(1))
        sample.append(f[:, rng.integers(0, f.shape[1], 100)])
    sample = np.concatenate(sample, 1)
    mean = s / n; std = np.sqrt(s2 / n - mean ** 2)
    pd.DataFrame({'band': BANDS, 'wavelength_nm': WAVELENGTHS_NM, 'native_resolution_m': NATIVE_RES_M,
                  'mean_train': mean, 'std_train': std, 'min': mn, 'max': mx,
                  'p01': np.percentile(sample, 1, axis=1), 'p99': np.percentile(sample, 99, axis=1),
                  'mean_used_for_normalisation(original)': BANDS_MEAN, 'std_used_for_normalisation(original)': BANDS_STD}
                 ).to_csv(os.path.join(report_dir, 'band_statistics_train.csv'), index=False)
    viz.class_distribution(cdf, os.path.join(report_dir, 'class_pixel_distribution_per_split.png'))
    log('stage1 reports written')
    return summary


def impute(raw):
    nan = np.isnan(raw)
    if nan.any():
        raw = np.where(nan, BANDS_MEAN[:, None, None], raw)
    return raw.astype(np.float32)


# ============================================================== stage 2
def stage2_features(cache_dir, report_dir, feature_set, log, sample_patches=3):
    os.makedirs(report_dir, exist_ok=True)
    names_f = FEATURE_SETS[feature_set]
    use_idx = len(names_f) > 11
    C = len(names_f)
    stats_f = os.path.join(cache_dir, f'feature_stats_{feature_set}.json')

    # ---- normalisation statistics of the indices (training split, all pixels)
    if use_idx and not os.path.exists(stats_f):
        X = np.load(os.path.join(cache_dir, 'raw_bands_train.npy'), mmap_mode='r')
        s = np.zeros(8); s2 = np.zeros(8); n = 0
        for i in range(X.shape[0]):
            ind = compute_indices(impute(np.asarray(X[i]))).reshape(8, -1).astype(np.float64)
            s += ind.sum(1); s2 += (ind ** 2).sum(1); n += ind.shape[1]
        imean = s / n; istd = np.sqrt(np.maximum(s2 / n - imean ** 2, 1e-12))
        json.dump(dict(index_mean=imean.tolist(), index_std=istd.tolist(), n_pixels=int(n)), open(stats_f, 'w', encoding='utf-8'), indent=2)
    if use_idx:
        st = json.load(open(stats_f))
        fmean = np.concatenate([BANDS_MEAN, np.array(st['index_mean'], np.float32)]).astype(np.float32)
        fstd = np.concatenate([BANDS_STD, np.array(st['index_std'], np.float32)]).astype(np.float32)
    else:
        fmean, fstd = BANDS_MEAN, BANDS_STD
    json.dump(dict(feature_set=feature_set, features=names_f, mean=fmean.tolist(), std=fstd.tolist(),
                   clipping=f'indices clipped to +-{Z_CLIP} after standardisation; bands not clipped (as original)',
                   statistics_source='bands: original MariNeXt values; indices: MADOS training split, all pixels'),
              open(os.path.join(report_dir, 'feature_normalisation_statistics.json'), 'w', encoding='utf-8'), indent=2)

    rows = []
    for k in INDICES:
        rows.append(dict(feature=k, name=INDEX_FORMULAS[k][0], formula=INDEX_FORMULAS[k][1],
                         reference=INDEX_FORMULAS[k][2], clipped_to_unit_range=k in NORMALIZED_DIFFERENCE,
                         used=use_idx))
    pd.DataFrame(rows).to_csv(os.path.join(report_dir, 'spectral_index_definitions.csv'), index=False)

    dims = {'feature_set': feature_set, 'n_features': C, 'features': names_f, 'splits': {}}
    clip_rows = []
    for split in SPLITS:
        f_out = os.path.join(cache_dir, f'features_{feature_set}_{split}.npy')
        done = os.path.join(cache_dir, f'.stage2_{feature_set}_{split}_done')
        X = np.load(os.path.join(cache_dir, f'raw_bands_{split}.npy'), mmap_mode='r')
        if not os.path.exists(done):
            t = time.time()
            F = np.lib.format.open_memmap(f_out, 'w+', np.float32, (X.shape[0], C, PATCH, PATCH))
            clipped = np.zeros(C, np.int64)
            for i in range(X.shape[0]):
                r = impute(np.asarray(X[i]))
                f = r if not use_idx else np.concatenate([r, compute_indices(r)], 0)
                z = (f - fmean[:, None, None]) / fstd[:, None, None]
                if use_idx:
                    zi = z[11:]
                    clipped[11:] += (np.abs(zi) > Z_CLIP).sum((1, 2))
                    z[11:] = np.clip(zi, -Z_CLIP, Z_CLIP)
                F[i] = z
            F.flush(); del F
            np.save(os.path.join(cache_dir, f'clipped_{feature_set}_{split}.npy'), clipped)
            open(done, 'w', encoding='utf-8').write('ok')
            log(f'stage2 {split}: {X.shape[0]} patches -> {C} features in {time.time() - t:.0f}s')
        clipped = np.load(os.path.join(cache_dir, f'clipped_{feature_set}_{split}.npy'))
        F = np.load(f_out, mmap_mode='r')
        dims['splits'][split] = dict(input_raw=list(X.shape), features=list(F.shape), dtype=str(F.dtype),
                                     size_GB=round(F.size * 4 / 1e9, 3))
        for c in range(C):
            clip_rows.append(dict(split=split, feature=names_f[c], clipped_pixels=int(clipped[c]),
                                  clipped_fraction=float(clipped[c]) / (X.shape[0] * PATCH * PATCH)))
    json.dump(dims, open(os.path.join(report_dir, 'feature_dimensions.json'), 'w', encoding='utf-8'), indent=2)
    pd.DataFrame(clip_rows).to_csv(os.path.join(report_dir, 'feature_clipping_report.csv'), index=False)

    # ---- class-wise feature statistics on annotated training pixels (raw, unstandardised values)
    X = np.load(os.path.join(cache_dir, 'raw_bands_train.npy'), mmap_mode='r')
    Y = np.load(os.path.join(cache_dir, 'labels_train.npy'), mmap_mode='r')
    vals, labs = [], []
    for i in range(X.shape[0]):
        y = np.asarray(Y[i]); m = y >= 0
        if not m.any():
            continue
        r = impute(np.asarray(X[i]))
        f = np.concatenate([r, compute_indices(r)], 0)          # always report all 19 for inspection
        vals.append(f[:, m].T); labs.append(y[m])
    vals = np.concatenate(vals); labs = np.concatenate(labs).astype(int)
    all_names = BANDS + INDICES
    rows = []
    for c in range(NUM_CLASSES):
        v = vals[labs == c]
        for j, fn in enumerate(all_names):
            rows.append(dict(class_name=CLASSES[c], feature=fn, n_pixels=len(v),
                             mean=float(v[:, j].mean()) if len(v) else np.nan,
                             std=float(v[:, j].std()) if len(v) else np.nan,
                             median=float(np.median(v[:, j])) if len(v) else np.nan))
    cls_df = pd.DataFrame(rows)
    cls_df.to_csv(os.path.join(report_dir, 'feature_statistics_by_class_train.csv'), index=False)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(vals), min(200000, len(vals)), replace=False)
    corr = np.corrcoef(vals[sub].T)
    pd.DataFrame(corr, index=all_names, columns=all_names).round(4).to_csv(
        os.path.join(report_dir, 'feature_correlation_matrix_train.csv'))
    viz.correlation_heatmap(corr, all_names, os.path.join(report_dir, 'feature_correlation_matrix_train.png'))
    viz.index_boxplots(vals[:, 11:], labs, INDICES, os.path.join(report_dir, 'spectral_indices_by_class_boxplots.png'))
    viz.class_mean_heatmap(cls_df, all_names, os.path.join(report_dir, 'feature_class_means_heatmap.png'))

    # ---- sample processed patches (most diverse training patches)
    F = np.load(os.path.join(cache_dir, f'features_{feature_set}_train.npy'), mmap_mode='r')
    names = open(os.path.join(cache_dir, 'names_train.txt')).read().split('\n')
    div = [len(np.unique(np.asarray(Y[i])[np.asarray(Y[i]) >= 0])) for i in range(Y.shape[0])]
    pick = list(np.argsort(div)[::-1][:sample_patches])
    sdir = os.path.join(report_dir, 'sample_processed_patches'); os.makedirs(sdir, exist_ok=True)
    for i in pick:
        r = impute(np.asarray(X[i]))
        np.savez_compressed(os.path.join(sdir, f'{names[i]}_processed.npz'), raw_reflectance=r,
                            spectral_indices=compute_indices(r), standardised_features=np.asarray(F[i]),
                            labels=np.asarray(Y[i]), feature_names=np.array(names_f))
        viz.feature_panel(r, np.asarray(F[i]), np.asarray(Y[i]), names_f, names[i],
                          os.path.join(sdir, f'{names[i]}_features.png'))
    log('stage2 reports written')
    return dims
