"""
Input data for SegFormer, identical to what MariNeXt sees. The experiment's config.py chooses the dataset, the classes
and the feature set (19 channels = 11 bands + 8 indices, or the 11 bands only).

MARIDA  read straight from the GeoTIFFs into memory, as MariNeXt/model_code/marinext_marida_19ch/data.py (copied):
        patches/S2_<date>_<tile>/S2_<date>_<tile>_<k>.tif (256, 256, 11) and ..._<k>_cl.tif (class 1..15, 0 = unlabelled);
        NaN -> band mean; 8 indices from the imputed reflectance (spectral_indices.py); (x - mean) / std per feature
        (MARIDA training-split statistics), indices clipped to +-10. The 11-band input is the first 11 of these
        19 features, i.e. the bands standardised in the same way.
MADOS   read from the 19-channel cache of MariNeXt/model_code/marinext_indices (memory maps, read only, nothing written):
        features_bands11_indices8_<split>.npy is already standardised exactly as above (original MariNeXt band
        mean / std, MADOS training-split index statistics); the 11-band input is a view of its first 11 channels,
        which equals the original MariNeXt input. Labels: labels_<split>.npy (0..14, -1 = unannotated).

Labels of both datasets are converted to original ids 0..K0 (0 = unlabelled) and then to the model's classes with
config.LUT (-1 = unlabelled or ignored, excluded from training and scoring).
"""
import os, json, time
import numpy as np
import pandas as pd

import config as C
import visualize as viz

try:
    import tifffile
    _read = tifffile.imread
except ImportError:                                   # pragma: no cover
    from PIL import Image
    _read = lambda p: np.array(Image.open(p))

SPLITS = ['train', 'val', 'test']
MAX_PATCHES = 0          # >0 only for a smoke test (first N patches of each split)


class ChannelSlice:
    """Read-only view of the first k channels of a (N, C, H, W) memory map, indexed patch by patch."""

    def __init__(self, a, k):
        self.a, self.k = a, k
        self.shape = (a.shape[0], k) + tuple(a.shape[2:])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i):
        return np.asarray(self.a[i, :self.k])


# ================================================================== MARIDA (GeoTIFFs)
def _marida_names(split):
    n = [l.strip() for l in open(os.path.join(C.DATA_ROOT, 'splits', f'{split}_X.txt')) if l.strip()]
    return n[:MAX_PATCHES] if MAX_PATCHES else n


def _marida_base(name):
    tile = 'S2_' + name.rsplit('_', 1)[0]
    return os.path.join(C.DATA_ROOT, 'patches', tile, 'S2_' + name)


def _marida_label_original(name):
    y = np.rint(_read(_marida_base(name) + '_cl.tif')).astype(np.int16)
    if y.min() < 0 or y.max() > len(C.ORIGINAL_CLASSES):
        raise ValueError(f'{name}: unknown label ids {sorted(set(np.unique(y).tolist()) - set(range(16)))}')
    return y


def _marida_raw(name):
    x = _read(_marida_base(name) + '.tif').astype(np.float32)
    if x.ndim != 3 or x.shape[-1] != C.N_BANDS:
        raise ValueError(f'{name}: unexpected image shape {x.shape}')
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def impute(raw):
    nan = np.isnan(raw)
    return (np.where(nan, C.BANDS_MEAN[:, None, None], raw) if nan.any() else raw).astype(np.float32)


def _marida_standardise(raw):
    r = impute(raw)
    if C.IN_CHANS > C.N_BANDS:
        from spectral_indices import compute_indices
        r = np.concatenate([r, compute_indices(r)], 0)
    z = (r - C.FEATURE_MEAN[:, None, None]) / C.FEATURE_STD[:, None, None]
    z[C.N_BANDS:] = np.clip(z[C.N_BANDS:], -C.Z_CLIP, C.Z_CLIP)
    return z.astype(np.float32)


def _marida_load_split(split, log):
    names = _marida_names(split)
    t = time.time()
    X = np.empty((len(names), C.IN_CHANS, C.PATCH, C.PATCH), np.float32)
    Y = np.empty((len(names), C.PATCH, C.PATCH), np.int8)
    for i, n in enumerate(names):
        X[i] = _marida_standardise(_marida_raw(n))
        Y[i] = C.LUT[_marida_label_original(n)]
        if (i + 1) % 200 == 0:
            log(f'  {split}: {i + 1}/{len(names)} patches')
    log(f'{split}: {len(names)} patches loaded from the MARIDA GeoTIFFs in {time.time() - t:.0f}s '
        f'({X.nbytes / 1e9:.2f} GB in memory, {C.IN_CHANS} channels)')
    return X, Y, names


# ================================================================== MADOS (19-channel cache)
def _cache(f):
    p = os.path.join(C.CACHE, f)
    if not os.path.exists(p):
        raise SystemExit(f'{p} missing: the MADOS input is the 19-channel cache of MariNeXt/model_code/marinext_indices '
                         f'(run its "prepare features" stages, or set CACHE in segformer/dataset_info.py)')
    return p


def _mados_names(split):
    n = [l.strip() for l in open(_cache(f'names_{split}.txt')) if l.strip()]
    return n[:MAX_PATCHES] if MAX_PATCHES else n


def _mados_label_original(split):
    """Original ids 0..15 (0 = unannotated), int16, for the whole split."""
    y = np.load(_cache(f'labels_{split}.npy'))
    y = y[:MAX_PATCHES] if MAX_PATCHES else y
    if y.min() < -1 or y.max() >= len(C.ORIGINAL_CLASSES):
        raise ValueError(f'labels_{split}.npy: unexpected label ids')
    return y.astype(np.int16) + 1


def _mados_load_split(split, log):
    names = _mados_names(split)
    X = np.load(_cache('features_bands11_indices8_' + split + '.npy'), mmap_mode='r')
    if X.shape[1] != 19 or X.shape[-1] != C.PATCH:
        raise SystemExit(f'unexpected cache shape {X.shape}')
    if MAX_PATCHES:
        X = X[:MAX_PATCHES]
    if C.IN_CHANS < X.shape[1]:
        X = ChannelSlice(X, C.IN_CHANS)
    Y = C.LUT[_mados_label_original(split)]
    if len(names) != X.shape[0] or Y.shape[0] != X.shape[0]:
        raise SystemExit(f'{split}: cache names / features / labels disagree ({len(names)}, {X.shape[0]}, {Y.shape[0]})')
    log(f'{split}: {len(names)} patches from the MADOS cache {C.CACHE} (memory map, {C.IN_CHANS} of 19 channels)')
    return X, Y, names


# ================================================================== common interface
def load_split(split, log):
    """Standardised features (N, IN_CHANS, H, W) and labels (N, H, W) int8 (model index, -1 = not used), patch names."""
    return _mados_load_split(split, log) if C.DATASET == 'MADOS' else _marida_load_split(split, log)


def raw_patch(split, index, name):
    """Imputed reflectance (11, H, W) of one patch, for the RGB panels of the figures."""
    if C.DATASET == 'MADOS':
        return impute(np.array(np.load(_cache(f'raw_bands_{split}.npy'), mmap_mode='r')[index], np.float32))
    return impute(_marida_raw(name))


def labels_original(split):
    """Per-split original ids (list or array of (H, W) int16, 0 = unlabelled)."""
    if C.DATASET == 'MADOS':
        return _mados_label_original(split)
    return [_marida_label_original(n) for n in _marida_names(split)]


# ================================================================== class mapping + distribution report
def md_table(df):
    fmt = lambda v: '' if isinstance(v, float) and np.isnan(v) else (f'{v:,}' if isinstance(v, (int, np.integer)) else str(v))
    rows = ['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '---|' * len(df.columns)]
    rows += ['| ' + ' | '.join(fmt(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join(rows)


def mapping_table():
    return pd.DataFrame([{'original_id': o, 'original_name': n, 'target_id': C.MAPPING[o],
                          'target_name': C.TARGET_CLASSES.get(C.MAPPING[o], C.IGNORE_NAME),
                          'use': 'excluded (ignored)' if C.MAPPING[o] == C.IGNORE_ID else 'train + evaluate'}
                         for o, n in sorted(C.ORIGINAL_CLASSES.items())])


def class_distribution_report(out, log):
    """Checks the mapping on the labels and writes <out>/class_distribution/ before training."""
    d = os.path.join(out, 'class_distribution'); os.makedirs(d, exist_ok=True)
    mt = mapping_table(); mt.to_csv(os.path.join(d, 'class_mapping.csv'), index=False)
    log('mapping:\n' + mt.to_string(index=False))
    K0, ids = len(C.ORIGINAL_CLASSES), sorted(C.TARGET_CLASSES)
    orig_counts, tgt_counts, checks = {}, {}, {}
    for split in SPLITS:
        c_or = np.zeros(K0 + 1, np.int64); c_t = np.zeros(C.NUM_CLASSES, np.int64)
        labs = labels_original(split)
        for y in labs:
            z = C.LUT[y]
            c_or += np.bincount(y.ravel(), minlength=K0 + 1)
            c_t += np.bincount(z[z >= 0].astype(np.int64), minlength=C.NUM_CLASSES)
        orig_counts[split] = {o: int(c_or[o]) for o in C.ORIGINAL_CLASSES}
        tgt_counts[split] = {c: int(c_t[c - 1]) for c in ids}
        ignored = sum(orig_counts[split][o] for o, t in C.MAPPING.items() if t == C.IGNORE_ID)
        for c in ids:
            assert sum(orig_counts[split][o] for o, t in C.MAPPING.items() if t == c) == tgt_counts[split][c], (split, c)
        assert c_or[1:].sum() == c_t.sum() + ignored, (split, 'pixel counts not preserved')
        checks[split] = {'patches': len(labs), 'labelled_pixels': int(c_or[1:].sum()), 'ignored_pixels': int(ignored),
                         'unlabelled_pixels': int(c_or[0]), 'pixels_used': int(c_t.sum()),
                         'classes_absent': [C.TARGET_CLASSES[k] for k in ids if tgt_counts[split][k] == 0]}
        log(f'labels {split}: {len(labs)} patches, {int(c_t.sum()):,} pixels used ({int(ignored):,} ignored)')
    if C.TRAIN_PIXELS_ORIGINAL is not None and not MAX_PATCHES:
        tr = np.array([orig_counts['train'][o] for o in sorted(C.ORIGINAL_CLASSES)])
        if not (tr == C.TRAIN_PIXELS_ORIGINAL).all():
            raise SystemExit(f'dataset_info TRAIN_PIXELS_ORIGINAL differs from the training split: {tr.tolist()}')
        log('training-split pixel counts of dataset_info.py verified against the labels')

    ot = mt[['original_id', 'original_name', 'target_id', 'target_name']].copy()
    for s in SPLITS:
        ot[s] = ot['original_id'].map(orig_counts[s])
    ot['total'] = ot[SPLITS].sum(axis=1)
    ot.to_csv(os.path.join(d, 'original_class_counts.csv'), index=False)
    ct = pd.DataFrame({'target_id': ids, 'target_name': [C.TARGET_CLASSES[i] for i in ids]})
    ct['original_classes'] = ct['target_id'].map(
        lambda c: ', '.join(C.ORIGINAL_CLASSES[o] for o, t in sorted(C.MAPPING.items()) if t == c))
    for s in SPLITS:
        ct[s] = ct['target_id'].map(tgt_counts[s]); ct[s + '_%'] = (100 * ct[s] / max(ct[s].sum(), 1)).round(3)
    ct['total'] = ct[SPLITS].sum(axis=1)
    ct.to_csv(os.path.join(d, 'class_counts.csv'), index=False)
    lw = pd.DataFrame({'class': C.CLASSES, 'abbr': C.CLASS_ABBR, 'p_for_loss': C.CLASS_DISTR,
                       'loss_weight_1/ln(1.03+p)': 1.0 / np.log(1.03 + C.CLASS_DISTR.astype(np.float64))})
    lw.to_csv(os.path.join(d, 'loss_class_weights.csv'), index=False)
    json.dump({'dataset': C.DATASET, 'experiment': C.EXPERIMENT, 'per_split': checks, 'counts_preserved': True},
              open(os.path.join(d, 'mapping_validation.json'), 'w', encoding='utf-8'), indent=2)

    plt = viz.plt
    fig, ax = plt.subplots(figsize=(max(9, 0.8 * C.NUM_CLASSES + 3), 4.5))
    x = np.arange(len(ct)); w = 0.27
    for i, s in enumerate(SPLITS):
        ax.bar(x + (i - 1) * w, ct[s], w, label=s)
    ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(ct['target_name'], rotation=25, ha='right')
    ax.set_ylabel('Labelled pixels (log scale)'); ax.set_title(f'{C.EXPERIMENT}: class distribution')
    ax.legend(); ax.grid(axis='y', alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(d, 'class_distribution.png'), dpi=300); plt.close(fig)
    with open(os.path.join(d, 'class_distribution_report.md'), 'w', encoding='utf-8') as f:
        f.write(f'# {C.EXPERIMENT}: class mapping and distribution\n\n')
        f.write('## Mapping\n\n' + md_table(mt) + '\n\n')
        f.write('## Original class pixel counts (labelled pixels)\n\n' + md_table(ot) + '\n\n')
        f.write('## Class pixel counts used for training / evaluation\n\n' + md_table(ct) + '\n\n')
        f.write('## Loss weights (MariNeXt rule 1 / ln(1.03 + p))\n\n' + md_table(lw) + '\n\n')
        f.write('## Per split\n\n' + ''.join(f'- **{s}**: {checks[s]}\n' for s in SPLITS))
    log('class counts:\n' + ct.to_string(index=False))
