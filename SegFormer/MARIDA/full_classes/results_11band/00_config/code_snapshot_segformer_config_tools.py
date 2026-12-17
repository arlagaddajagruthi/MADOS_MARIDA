"""
Builds the derived settings of an experiment's config.py, so the four configs only state what differs:
the dataset, the classes and their mapping, the reference results and the recipe.

config.py ends with  config_tools.derive(globals())  which adds:
  ORIGINAL_CLASSES, BANDS, B, N_BANDS, WAVELENGTHS_NM, INDICES, INDEX_FORMULAS, NORMALIZED_DIFFERENCE, Z_CLIP, PATCH,
  CLASSES, NUM_CLASSES, LUT, CLASS_DISTR, BANDS_MEAN / STD, INDEX_MEAN / STD
and the input-feature settings FEATURE_SET, FEATURES, IN_CHANS, FEATURE_MEAN, FEATURE_STD, FEATURE_TAG, RESULTS,
which set_features(name) changes (run_pipeline.py calls it with --features before anything else runs).
"""
import os
import numpy as np
import dataset_info as DI

FEATURE_SETS = {'bands11_indices8': ('19ch', '11 Sentinel-2 bands + 8 spectral indices'),
                'bands11': ('11band', '11 Sentinel-2 bands')}
DEFAULT_FEATURE_SET = 'bands11_indices8'


def derive(ns):
    ds = ns['DATASET_INFO']
    ns.update(DATASET=ds.NAME, DATA_ROOT=ds.DATA_ROOT, CACHE=ds.CACHE, PATCH=ds.PATCH,
              ORIGINAL_CLASSES=ds.ORIGINAL_CLASSES, BANDS=list(DI.BANDS), B={b: i for i, b in enumerate(DI.BANDS)},
              N_BANDS=len(DI.BANDS), WAVELENGTHS_NM=ds.WAVELENGTHS_NM, INDICES=list(DI.INDICES),
              INDEX_FORMULAS=DI.INDEX_FORMULAS, NORMALIZED_DIFFERENCE=DI.NORMALIZED_DIFFERENCE, Z_CLIP=DI.Z_CLIP,
              BANDS_MEAN=ds.BANDS_MEAN, BANDS_STD=ds.BANDS_STD, INDEX_MEAN=ds.INDEX_MEAN, INDEX_STD=ds.INDEX_STD,
              TRAIN_PIXELS_ORIGINAL=ds.TRAIN_PIXELS_ORIGINAL, IGNORE_ID=0, IGNORE_NAME='Ignored')
    tc, mp = ns['TARGET_CLASSES'], ns['MAPPING']
    ns['CLASSES'] = [tc[i] for i in sorted(tc)]
    ns['NUM_CLASSES'] = len(ns['CLASSES'])
    # loss weights 1 / ln(1.03 + p): p from the dataset's class statistic, summed over the members of each class
    cnt = np.array([sum(ds.WEIGHT_BASIS[o - 1] for o, t in mp.items() if t == c) for c in sorted(tc)], np.float64)
    ns['CLASS_DISTR'] = (cnt if ds.WEIGHT_BASIS_IS_DISTRIBUTION else cnt / cnt.sum()).astype(np.float32)
    # original id 0..K0 (0 = unlabelled) -> model index 0..K-1, -1 = not used
    lut = np.full(len(ds.ORIGINAL_CLASSES) + 1, -1, np.int8)
    for o, t in mp.items():
        lut[o] = t - 1 if t != 0 else -1
    ns['LUT'] = lut

    def set_features(name=DEFAULT_FEATURE_SET):
        if name not in FEATURE_SETS:
            raise ValueError(f'unknown feature set {name!r}; choose one of {list(FEATURE_SETS)}')
        tag, desc = FEATURE_SETS[name]
        feats = list(DI.BANDS) + (list(DI.INDICES) if name == 'bands11_indices8' else [])
        mean = np.concatenate([ds.BANDS_MEAN, ds.INDEX_MEAN]) if len(feats) > 11 else ds.BANDS_MEAN
        std = np.concatenate([ds.BANDS_STD, ds.INDEX_STD]) if len(feats) > 11 else ds.BANDS_STD
        ns.update(FEATURE_SET=name, FEATURE_TAG=tag, FEATURE_DESCRIPTION=desc, FEATURES=feats, IN_CHANS=len(feats),
                  FEATURE_MEAN=mean.astype(np.float32), FEATURE_STD=std.astype(np.float32),
                  RESULTS=os.path.join(ns['HERE'], f'results_{tag}'))

    ns['set_features'] = set_features
    set_features()
    errors = validate(ns)
    if errors:
        raise SystemExit('config.py: ' + '; '.join(errors))


def validate(ns):
    errors = []
    orig, tc, mp = set(ns['ORIGINAL_CLASSES']), set(ns['TARGET_CLASSES']), ns['MAPPING']
    if set(mp) != orig:
        errors.append(f'MAPPING keys {sorted(set(mp) ^ orig)} differ from the original classes')
    bad = {k: v for k, v in mp.items() if v not in tc and v != 0}
    if bad:
        errors.append(f'MAPPING targets that are not classes of this experiment: {bad}')
    empty = [c for c in tc if c not in mp.values()]
    if empty:
        errors.append(f'classes without an original class: {empty}')
    if sorted(tc) != list(range(1, len(tc) + 1)):
        errors.append('TARGET_CLASSES ids must be 1..K')
    if len(ns['CLASS_ABBR']) != len(tc) or len(ns['CLASS_COLORS']) != len(tc) + 1:
        errors.append('CLASS_ABBR / CLASS_COLORS do not match the number of classes')
    return errors
