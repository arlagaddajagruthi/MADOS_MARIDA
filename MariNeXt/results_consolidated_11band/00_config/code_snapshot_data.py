"""
MADOS data for the 11-band consolidated MariNeXt, read straight from the MADOS GeoTIFFs into memory (like the original
../utils/dataset.py MADOS class; no .npy cache is written, so no extra disk space is needed).

Loading reproduces ../utils/dataset.py (the reader is copied from ../marinext_indices/data_prep.py load_patch_raw):
  * the 11 rhorc bands of a crop, sorted by wavelength; 20 m / 60 m bands upsampled to 10 m by nearest neighbour
    (pixel replication, = rasterio Resampling.nearest with an integer factor);
  * NaN replaced by the band mean; standardised with the original MariNeXt band mean / std;
  * labels: file value 1..15 -> 0..14, 0 (unannotated) -> -1; then 15 -> 6 consolidated classes (config.MAPPING).

The class-mapping checks and the class-distribution report are adapted from
../marinext_consolidated/class_mapping.py (same checks and files), computed from the MADOS label files.
"""
import os, glob, json, time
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
CLASS_IDS = sorted(C.CONSOLIDATED_CLASSES)
MAX_PATCHES = 0          # >0 only for a smoke test (first N patches of each split)

# 15 -> 6 lookup on original 0-based labels shifted by one (index 0 = unannotated -1)
_LUT = np.full(len(C.ORIGINAL_CLASSES) + 1, -1, np.int8)
_LUT[1:] = C.INDEX_MAP_15_TO_6


# ------------------------------------------------------------------ reading
def split_names(mados_root, split):
    n = [l.strip() for l in open(os.path.join(mados_root, 'splits', f'{split}_X.txt')) if l.strip()]
    return n[:MAX_PATCHES] if MAX_PATCHES else n


def _label_path(mados_root, name):
    scene, crop = name.rsplit('_', 1)
    return os.path.join(mados_root, scene, '10', f'{scene}_L2R_cl_{crop}.tif')


def load_label15(mados_root, name):
    """Original labels 0..14, -1 = unannotated."""
    lab = _read(_label_path(mados_root, name)).astype(np.int16) - 1
    if lab.min() < -1 or lab.max() >= len(C.ORIGINAL_CLASSES):
        raise ValueError(f'{name}: unknown label ids {sorted(set(np.unique(lab).tolist()) - set(range(-1, 15)))}')
    return lab


def to6(lab15):
    return _LUT[lab15 + 1]


def load_patch_raw(mados_root, name):
    """Raw reflectance (11, 240, 240) float32 (NaN kept) - as ../marinext_indices/data_prep.py load_patch_raw."""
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
    return np.stack(bands)


def impute(raw):
    nan = np.isnan(raw)
    if nan.any():
        raw = np.where(nan, C.BANDS_MEAN[:, None, None], raw)
    return raw.astype(np.float32)


def standardise(raw):
    return ((impute(raw) - C.BANDS_MEAN[:, None, None]) / C.BANDS_STD[:, None, None]).astype(np.float32)


def load_split(mados_root, split, log):
    """Standardised 11-band features (N, 11, 240, 240) float32 and 6-class labels (N, 240, 240) int8, in memory."""
    names = split_names(mados_root, split)
    t = time.time()
    X = np.empty((len(names), C.IN_CHANS, C.PATCH, C.PATCH), np.float32)
    Y = np.empty((len(names), C.PATCH, C.PATCH), np.int8)
    for i, n in enumerate(names):
        X[i] = standardise(load_patch_raw(mados_root, n))
        Y[i] = to6(load_label15(mados_root, n))
        if (i + 1) % 200 == 0:
            log(f'  {split}: {i + 1}/{len(names)} patches')
    log(f'{split}: {len(names)} patches loaded from the MADOS GeoTIFFs in {time.time() - t:.0f}s '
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
    orig, cons = set(C.ORIGINAL_CLASSES), set(C.CONSOLIDATED_CLASSES)
    if set(C.MAPPING) != orig:
        errors.append(f'mapping keys {sorted(set(C.MAPPING) ^ orig)} differ from the original classes')
    bad_t = {k: v for k, v in C.MAPPING.items() if v not in cons and v != C.IGNORE_ID}
    if bad_t:
        errors.append(f'targets that are not consolidated classes: {bad_t}')
    empty = [c for c in cons if c not in C.MAPPING.values()]
    if empty:
        errors.append(f'consolidated classes without an original class: {empty}')
    if any(v == C.IGNORE_ID for v in C.MAPPING.values()):
        errors.append('the MariNeXt labels have no "ignored" class: map every original class')
    return errors


def mapping_table():
    rows = []
    for oid, oname in sorted(C.ORIGINAL_CLASSES.items()):
        nid = C.MAPPING[oid]
        rows.append({'original_id': oid, 'original_name': oname, 'consolidated_id': nid,
                     'consolidated_name': C.CONSOLIDATED_CLASSES.get(nid, C.IGNORE_NAME),
                     'use': 'excluded (ignored)' if nid == C.IGNORE_ID else 'train + evaluate'})
    return pd.DataFrame(rows)


def class_distribution_report(mados_root, out, log):
    """Validate the mapping and write <out>/class_distribution/ from the MADOS label files (labels only, fast)."""
    d = os.path.join(out, 'class_distribution'); os.makedirs(d, exist_ok=True)
    errors = validate_mapping()
    for e in errors:
        log('ERROR ' + e)
    if errors:
        raise SystemExit('Invalid class mapping')
    mt = mapping_table()
    mt.to_csv(os.path.join(d, 'class_mapping.csv'), index=False)
    log('mapping:\n' + mt.to_string(index=False))

    k15 = len(C.ORIGINAL_CLASSES)
    orig_counts, cons_counts, checks = {}, {}, {}
    for split in SPLITS:
        names = split_names(mados_root, split)
        c15 = np.zeros(k15, np.int64); c6 = np.zeros(C.NUM_CLASSES, np.int64); unl_in = unl_out = 0
        for n in names:
            y = load_label15(mados_root, n); z = to6(y)
            c15 += np.bincount(y[y >= 0], minlength=k15); c6 += np.bincount(z[z >= 0].astype(np.int64), minlength=C.NUM_CLASSES)
            unl_in += int((y < 0).sum()); unl_out += int((z < 0).sum())
        orig_counts[split] = {o: int(c15[o - 1]) for o in C.ORIGINAL_CLASSES}
        cons_counts[split] = {C.IGNORE_ID: 0, **{c: int(c6[c - 1]) for c in CLASS_IDS}}
        for cid in CLASS_IDS:      # each consolidated count must equal the sum of its original classes
            expect = sum(orig_counts[split][o] for o, t in C.MAPPING.items() if t == cid)
            assert expect == cons_counts[split][cid], (split, cid, expect, cons_counts[split][cid])
        assert c15.sum() == c6.sum() and unl_in == unl_out, (split, 'pixel counts not preserved')
        checks[split] = {'patches': len(names), 'labelled_pixels': int(c15.sum()), 'ignored_pixels (mapped to 0)': 0,
                         'unlabelled_pixels (class 0 in _cl)': unl_in, 'pixels_used': int(c6.sum()),
                         'original_classes_absent': [C.ORIGINAL_CLASSES[k] for k, v in orig_counts[split].items() if v == 0],
                         'consolidated_classes_absent': [C.CONSOLIDATED_CLASSES[k] for k in CLASS_IDS if cons_counts[split][k] == 0]}
        log(f'labels {split}: {len(names)} patches, {c15.sum():,} annotated pixels mapped 15 -> {C.NUM_CLASSES} classes')

    ot = mt[['original_id', 'original_name', 'consolidated_id', 'consolidated_name']].copy()
    for s in SPLITS:
        ot[s] = ot['original_id'].map(orig_counts[s])
    ot['total'] = ot[SPLITS].sum(axis=1)
    ot.to_csv(os.path.join(d, 'original_class_counts.csv'), index=False)

    ct = pd.DataFrame({'consolidated_id': [C.IGNORE_ID] + CLASS_IDS,
                       'consolidated_name': [C.IGNORE_NAME] + [C.CONSOLIDATED_CLASSES[i] for i in CLASS_IDS]})
    ct['original_classes'] = ct['consolidated_id'].map(
        lambda c: ', '.join(C.ORIGINAL_CLASSES[o] for o, t in sorted(C.MAPPING.items()) if t == c))
    for s in SPLITS:
        ct[s] = ct['consolidated_id'].map(cons_counts[s])
        used = ct.loc[ct.consolidated_id != C.IGNORE_ID, s].sum()
        ct[s + '_%_of_used'] = np.where(ct.consolidated_id == C.IGNORE_ID, np.nan, 100 * ct[s] / used).round(3)
    ct['total'] = ct[SPLITS].sum(axis=1)
    ct.to_csv(os.path.join(d, 'consolidated_class_counts.csv'), index=False)

    lw = pd.DataFrame({'class': C.CLASSES, 'abbr': C.CLASS_ABBR, 'pixel_distribution_p': C.CLASS_DISTR,
                       'loss_weight_1/ln(1.03+p)': 1.0 / np.log(1.03 + C.CLASS_DISTR.astype(np.float64))})
    lw.to_csv(os.path.join(d, 'loss_class_weights.csv'), index=False)

    json.dump({'dataset': C.DATASET, 'mados_root': os.path.abspath(mados_root), 'mapping_errors': errors,
               'per_split': checks, 'every_original_class_mapped': True, 'counts_preserved': True},
              open(os.path.join(d, 'mapping_validation.json'), 'w', encoding='utf-8'), indent=2)

    plt = viz.plt
    used = ct[ct.consolidated_id != C.IGNORE_ID]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(used)); wdt = 0.27
    for i, s in enumerate(SPLITS):
        ax.bar(x + (i - 1) * wdt, used[s], wdt, label=s)
    ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(used['consolidated_name'], rotation=20, ha='right')
    ax.set_ylabel('Labelled pixels (log scale)')
    ax.set_title(f'{C.DATASET}: consolidated class distribution (MariNeXt patches)')
    ax.legend(); ax.grid(axis='y', alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(d, 'consolidated_class_distribution.png'), dpi=300); plt.close(fig)

    with open(os.path.join(d, 'class_distribution_report.md'), 'w', encoding='utf-8') as f:
        f.write(f'# {C.DATASET}: original -> consolidated class mapping and distribution (MariNeXt, 11 bands)\n\n')
        f.write('Validation: every original class is mapped exactly once, every consolidated class has at '
                'least one source class, and per-class pixel counts are preserved by the mapping.\n\n')
        f.write('## Mapping\n\n' + md_table(mt) + '\n\n')
        f.write('## Original class pixel counts (labelled pixels)\n\n' + md_table(ot) + '\n\n')
        f.write('## Consolidated class pixel counts\n\n' + md_table(ct) + '\n\n')
        f.write('## Loss weights (original MariNeXt rule, distribution summed over merged classes)\n\n'
                + md_table(lw) + '\n\n')
        f.write('## Ignored / excluded pixels\n\n')
        for s in SPLITS:
            f.write(f'- **{s}**: {checks[s]}\n')
    log('consolidated counts:\n' + ct.to_string(index=False))
    log(f'class distribution report written to {d}')
