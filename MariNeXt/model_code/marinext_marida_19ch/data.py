"""
MARIDA data for the 19-channel MariNeXt, read straight from the GeoTIFFs into memory (no cache is written).

MARIDA layout: patches/S2_<date>_<tile>/S2_<date>_<tile>_<k>.tif   (256, 256, 11) float32 reflectance
                                         ..._<k>_cl.tif             (256, 256) class 1..15, 0 = unlabelled
                                         ..._<k>_conf.tif           (256, 256) annotation confidence (not used)
               splits/{train,val,test}_X.txt                         patch names without the 'S2_' prefix

Processing (as ../marinext_indices does for MADOS): NaN -> band mean; 8 spectral indices from the imputed reflectance
(spectral_indices.py); (x - mean) / std per feature, indices clipped to +-10; labels mapped to the
classes of config.py (config.LUT), unlabelled and ignored pixels -> -1. The class report checks the mapping and writes
the class distribution before training. Everything experiment-specific comes from config.py.
"""
import os, json, time
import numpy as np
import pandas as pd

import config as C
import visualize as viz
from spectral_indices import compute_indices

try:
    import tifffile
    _read = tifffile.imread
except ImportError:                                   # pragma: no cover
    from PIL import Image
    _read = lambda p: np.array(Image.open(p))

SPLITS = ['train', 'val', 'test']
CLASS_IDS = sorted(C.TARGET_CLASSES)
MAX_PATCHES = 0          # >0 only for a smoke test (first N patches of each split)


# ------------------------------------------------------------------ reading
def split_names(root, split):
    n = [l.strip() for l in open(os.path.join(root, 'splits', f'{split}_X.txt')) if l.strip()]
    return n[:MAX_PATCHES] if MAX_PATCHES else n


def _base(root, name):
    tile = 'S2_' + name.rsplit('_', 1)[0]
    return os.path.join(root, 'patches', tile, 'S2_' + name)


def load_label_original(root, name):
    """Original class ids 0..15 (0 = unlabelled), int16."""
    y = _read(_base(root, name) + '_cl.tif')
    y = np.rint(y).astype(np.int16)
    if y.min() < 0 or y.max() > len(C.ORIGINAL_CLASSES):
        raise ValueError(f'{name}: unknown label ids {sorted(set(np.unique(y).tolist()) - set(range(16)))}')
    return y


def to_target(y_orig):
    """Original ids 0..15 -> model index 0..K-1, -1 = unlabelled / ignored."""
    return C.LUT[y_orig]


def load_patch_raw(root, name):
    """Reflectance (11, H, W) float32, NaN kept."""
    x = _read(_base(root, name) + '.tif').astype(np.float32)
    if x.ndim != 3 or x.shape[-1] != C.N_BANDS:
        raise ValueError(f'{name}: unexpected image shape {x.shape}')
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def impute(raw):
    nan = np.isnan(raw)
    if nan.any():
        raw = np.where(nan, C.BANDS_MEAN[:, None, None], raw)
    return raw.astype(np.float32)


def standardise(raw):
    """Reflectance (11, H, W) -> standardised 19 features (19, H, W), as ../marinext_indices/data_prep.py stage 2."""
    r = impute(raw)
    f = np.concatenate([r, compute_indices(r)], 0)
    z = (f - C.FEATURE_MEAN[:, None, None]) / C.FEATURE_STD[:, None, None]
    z[C.N_BANDS:] = np.clip(z[C.N_BANDS:], -C.Z_CLIP, C.Z_CLIP)
    return z.astype(np.float32)


def load_split(root, split, log):
    """Standardised features (N, 11, H, W) float32 and labels (N, H, W) int8 (model index, -1 = not used), in memory."""
    names = split_names(root, split)
    t = time.time()
    X = np.empty((len(names), C.IN_CHANS, C.PATCH, C.PATCH), np.float32)
    Y = np.empty((len(names), C.PATCH, C.PATCH), np.int8)
    for i, n in enumerate(names):
        X[i] = standardise(load_patch_raw(root, n))
        Y[i] = to_target(load_label_original(root, n))
        if (i + 1) % 200 == 0:
            log(f'  {split}: {i + 1}/{len(names)} patches')
    log(f'{split}: {len(names)} patches loaded from the {C.DATASET} GeoTIFFs in {time.time() - t:.0f}s '
        f'({X.nbytes / 1e9:.2f} GB in memory)')
    return X, Y, names


# ------------------------------------------------------------------ class mapping + distribution report
def md_table(df):
    fmt = lambda v: '' if isinstance(v, float) and np.isnan(v) else (f'{v:,}' if isinstance(v, (int, np.integer)) else str(v))
    rows = ['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '---|' * len(df.columns)]
    rows += ['| ' + ' | '.join(fmt(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join(rows)


def validate_mapping():
    errors = []
    orig, cons = set(C.ORIGINAL_CLASSES), set(C.TARGET_CLASSES)
    if set(C.MAPPING) != orig:
        errors.append(f'mapping keys {sorted(set(C.MAPPING) ^ orig)} differ from the original classes')
    bad_t = {k: v for k, v in C.MAPPING.items() if v not in cons and v != C.IGNORE_ID}
    if bad_t:
        errors.append(f'targets that are not classes of this experiment: {bad_t}')
    empty = [c for c in cons if c not in C.MAPPING.values()]
    if empty:
        errors.append(f'classes without an original class: {empty}')
    if len(C.CLASS_ABBR) != C.NUM_CLASSES or len(C.CLASS_COLORS) != C.NUM_CLASSES + 1:
        errors.append('CLASS_ABBR / CLASS_COLORS do not match the number of classes')
    return errors


def mapping_table():
    rows = []
    for oid, oname in sorted(C.ORIGINAL_CLASSES.items()):
        nid = C.MAPPING[oid]
        rows.append({'original_id': oid, 'original_name': oname, 'target_id': nid,
                     'target_name': C.TARGET_CLASSES.get(nid, C.IGNORE_NAME),
                     'use': 'excluded (ignored)' if nid == C.IGNORE_ID else 'train + evaluate'})
    return pd.DataFrame(rows)


def class_distribution_report(root, out, log):
    """Validate the mapping, check config's training pixel counts and band statistics against the data, write
    <out>/class_distribution/ (reads every patch once)."""
    d = os.path.join(out, 'class_distribution'); os.makedirs(d, exist_ok=True)
    errors = validate_mapping()
    for e in errors:
        log('ERROR ' + e)
    if errors:
        raise SystemExit('Invalid class mapping')
    mt = mapping_table()
    mt.to_csv(os.path.join(d, 'class_mapping.csv'), index=False)
    log('mapping:\n' + mt.to_string(index=False))

    K0 = len(C.ORIGINAL_CLASSES)
    orig_counts, cons_counts, checks = {}, {}, {}
    band = {}
    for split in SPLITS:
        names = split_names(root, split)
        c_or = np.zeros(K0 + 1, np.int64); c_t = np.zeros(C.NUM_CLASSES, np.int64)
        s = np.zeros(C.N_BANDS); s2 = np.zeros(C.N_BANDS); n = np.zeros(C.N_BANDS); nan = np.zeros(C.N_BANDS, np.int64)
        K = len(C.INDICES); si = np.zeros(K); si2 = np.zeros(K); ni = 0; clip = np.zeros(K, np.int64)
        for nm in names:
            y = load_label_original(root, nm); z = to_target(y)
            c_or += np.bincount(y.ravel(), minlength=K0 + 1)
            c_t += np.bincount(z[z >= 0].astype(np.int64), minlength=C.NUM_CLASSES)
            raw = load_patch_raw(root, nm)
            f = raw.reshape(C.N_BANDS, -1).astype(np.float64); ok = ~np.isnan(f)
            nan += (~ok).sum(1); s += np.where(ok, f, 0).sum(1); s2 += np.where(ok, f * f, 0).sum(1); n += ok.sum(1)
            ind = compute_indices(impute(raw)).reshape(K, -1).astype(np.float64)
            si += ind.sum(1); si2 += (ind ** 2).sum(1); ni += ind.shape[1]
            clip += (np.abs((ind - C.INDEX_MEAN[:, None]) / C.INDEX_STD[:, None]) > C.Z_CLIP).sum(1)
        mean = s / n; std = np.sqrt(s2 / n - mean ** 2)
        imean = si / ni; istd = np.sqrt(np.maximum(si2 / ni - imean ** 2, 1e-12))
        band[split] = dict(mean=mean, std=std, nan=nan, index_mean=imean, index_std=istd, index_clipped=clip)
        orig_counts[split] = {o: int(c_or[o]) for o in C.ORIGINAL_CLASSES}
        cons_counts[split] = {c: int(c_t[c - 1]) for c in CLASS_IDS}
        ignored = sum(orig_counts[split][o] for o, t in C.MAPPING.items() if t == C.IGNORE_ID)
        for cid in CLASS_IDS:
            expect = sum(orig_counts[split][o] for o, t in C.MAPPING.items() if t == cid)
            assert expect == cons_counts[split][cid], (split, cid, expect, cons_counts[split][cid])
        assert c_or[1:].sum() == c_t.sum() + ignored, (split, 'pixel counts not preserved')
        checks[split] = {'patches': len(names), 'labelled_pixels': int(c_or[1:].sum()),
                         'ignored_pixels (mapped to 0)': int(ignored), 'unlabelled_pixels (0 in _cl)': int(c_or[0]),
                         'pixels_used': int(c_t.sum()), 'nan_values_per_band (imputed with the band mean)': nan.tolist(),
                         'original_classes_absent': [C.ORIGINAL_CLASSES[k] for k, v in orig_counts[split].items() if v == 0],
                         'classes_absent': [C.TARGET_CLASSES[k] for k in CLASS_IDS if cons_counts[split][k] == 0]}
        log(f'labels {split}: {len(names)} patches, {int(c_t.sum()):,} pixels used ({int(ignored):,} ignored), '
            f'{int(nan.sum()):,} NaN band values')

    # config.py must hold the statistics of the training split (full data only)
    if not MAX_PATCHES:
        tr = np.array([orig_counts['train'][o] for o in sorted(C.ORIGINAL_CLASSES)])
        if not (tr == C.TRAIN_PIXELS_ORIGINAL).all():
            raise SystemExit(f'config.TRAIN_PIXELS_ORIGINAL differs from the training split: {tr.tolist()}')
        if not (np.allclose(band['train']['mean'], C.BANDS_MEAN, rtol=1e-4) and np.allclose(band['train']['std'], C.BANDS_STD, rtol=1e-4)):
            raise SystemExit(f'config.BANDS_MEAN/STD differ from the training split: {band["train"]["mean"].tolist()} '
                             f'{band["train"]["std"].tolist()}')
        if not (np.allclose(band['train']['index_mean'], C.INDEX_MEAN, rtol=1e-4, atol=1e-6) and
                np.allclose(band['train']['index_std'], C.INDEX_STD, rtol=1e-4)):
            raise SystemExit(f'config.INDEX_MEAN/STD differ from the training split: {band["train"]["index_mean"].tolist()} '
                             f'{band["train"]["index_std"].tolist()}')
        log('config.py training-split statistics (band and index mean/std, class pixel counts) verified against the data')
    pd.DataFrame({'band': C.BANDS, 'wavelength_nm': C.WAVELENGTHS_NM,
                  **{f'{s}_{k}': band[s][k] for s in SPLITS for k in ['mean', 'std', 'nan']},
                  'mean_used': C.BANDS_MEAN, 'std_used': C.BANDS_STD}
                 ).to_csv(os.path.join(d, 'band_statistics.csv'), index=False)
    pd.DataFrame({'index': C.INDICES, 'formula': [C.INDEX_FORMULAS[k][1] for k in C.INDICES],
                  **{f'{s}_{k}': band[s][k] for s in SPLITS for k in ['index_mean', 'index_std', 'index_clipped']},
                  'mean_used': C.INDEX_MEAN, 'std_used': C.INDEX_STD}
                 ).to_csv(os.path.join(d, 'index_statistics.csv'), index=False)

    ot = mt[['original_id', 'original_name', 'target_id', 'target_name']].copy()
    for s in SPLITS:
        ot[s] = ot['original_id'].map(orig_counts[s])
    ot['total'] = ot[SPLITS].sum(axis=1)
    ot.to_csv(os.path.join(d, 'original_class_counts.csv'), index=False)

    ct = pd.DataFrame({'target_id': CLASS_IDS, 'target_name': [C.TARGET_CLASSES[i] for i in CLASS_IDS]})
    ct['original_classes'] = ct['target_id'].map(
        lambda c: ', '.join(C.ORIGINAL_CLASSES[o] for o, t in sorted(C.MAPPING.items()) if t == c))
    for s in SPLITS:
        ct[s] = ct['target_id'].map(cons_counts[s])
        ct[s + '_%'] = (100 * ct[s] / ct[s].sum()).round(3)
    ct['total'] = ct[SPLITS].sum(axis=1)
    ct.to_csv(os.path.join(d, 'class_counts.csv'), index=False)

    lw = pd.DataFrame({'class': C.CLASSES, 'abbr': C.CLASS_ABBR, 'train_pixel_distribution_p': C.CLASS_DISTR,
                       'loss_weight_1/ln(1.03+p)': 1.0 / np.log(1.03 + C.CLASS_DISTR.astype(np.float64))})
    lw.to_csv(os.path.join(d, 'loss_class_weights.csv'), index=False)

    json.dump({'dataset': C.DATASET, 'experiment': C.EXPERIMENT, 'data_root': os.path.abspath(root),
               'mapping_errors': errors, 'per_split': checks, 'counts_preserved': True},
              open(os.path.join(d, 'mapping_validation.json'), 'w', encoding='utf-8'), indent=2)

    plt = viz.plt
    fig, ax = plt.subplots(figsize=(max(9, 0.8 * C.NUM_CLASSES + 3), 4.5))
    x = np.arange(len(ct)); wdt = 0.27
    for i, s in enumerate(SPLITS):
        ax.bar(x + (i - 1) * wdt, ct[s], wdt, label=s)
    ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(ct['target_name'], rotation=25, ha='right')
    ax.set_ylabel('Labelled pixels (log scale)'); ax.set_title(f'{C.EXPERIMENT}: class distribution')
    ax.legend(); ax.grid(axis='y', alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(d, 'class_distribution.png'), dpi=300); plt.close(fig)

    with open(os.path.join(d, 'class_distribution_report.md'), 'w', encoding='utf-8') as f:
        f.write(f'# {C.EXPERIMENT}: class mapping and distribution\n\n')
        f.write('Validation: every original class is mapped exactly once, every class has at least one source class, '
                'and per-class pixel counts are preserved by the mapping.\n\n')
        f.write('## Mapping\n\n' + md_table(mt) + '\n\n')
        f.write('## Original class pixel counts (labelled pixels)\n\n' + md_table(ot) + '\n\n')
        f.write('## Class pixel counts used for training / evaluation\n\n' + md_table(ct) + '\n\n')
        f.write('## Loss weights (MariNeXt rule 1 / ln(1.03 + p), p from the training split)\n\n' + md_table(lw) + '\n\n')
        f.write('## Per split\n\n')
        for s in SPLITS:
            f.write(f'- **{s}**: {checks[s]}\n')
    log('class counts:\n' + ct.to_string(index=False))
    log(f'class distribution report written to {d}')
