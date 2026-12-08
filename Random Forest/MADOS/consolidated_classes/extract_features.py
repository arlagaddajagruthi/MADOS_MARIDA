# -*- coding: utf-8 -*-
'''
extract_features.py - builds the 25-feature table of every labelled pixel, per split, with its
ORIGINAL class id (the consolidated mapping is applied afterwards by class_mapping.py /
train_eval_consolidated.py; the features themselves do not depend on the labels).

Features (existing order): 11 Sentinel-2 bands, 8 spectral indices computed with the functions of
the existing random_forest/engineering_patches.py, 6 GLCM textures (glcm_vectorized.py, numerically
identical to engineering_patches.texture(); checked against skimage on sample pixels at run time).

Output: results_consolidated/features/features_original_labels.h5 (keys train / val / test)
        results_consolidated/features/feature_extraction_summary.json
Raw values are stored (NaN / inf kept); cleaning happens identically for every split at training time.
'''
import os
import sys
import time
import argparse
from glob import glob
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cc_utils import (C, DIRS, FEATURES_H5, SPLITS, WORK, Budget, get_logger, save_json,  # noqa: E402
                      load_json)
import dataset_io as D  # noqa: E402
from glcm_vectorized import padded_levels, glcm_features, verify_against_skimage  # noqa: E402

sys.path.insert(0, os.path.join(C.RF_ROOT, 'random_forest'))
import engineering_patches as EP  # noqa: E402  (existing index formulas)


def indices_image(b):
    '''8 spectral indices from the raw 11-band stack (bands numbered 1..11 as in engineering_patches).'''
    with np.errstate(all='ignore'):
        si = [EP.ndvi(b[3], b[7]), EP.fai(b[3], b[7], b[9]), EP.fdi(b[5], b[7], b[9]),
              EP.si(b[1], b[2], b[3]), EP.ndwi(b[2], b[7]), EP.nrd(b[3], b[7]),
              EP.ndmi(b[7], b[9]), EP.bsi(b[1], b[3], b[7], b[9])]
    return np.stack(si).astype(np.float32)


def pixel_features(bands, rows, cols):
    '''(N, 25) raw features for the pixels (rows, cols) in config.FEATURES order.'''
    raw = bands[:, rows, cols].T
    si = indices_image(bands)[:, rows, cols].T
    tex = glcm_features(padded_levels(bands[1], bands[2], bands[3]), rows, cols)
    return np.concatenate([raw, si, tex], axis=1).astype(np.float32)


def _flush(parts_dir, split, frames, meta):
    if not meta['patches']:
        return
    i = len(glob(os.path.join(parts_dir, f'{split}_*.json')))
    base = os.path.join(parts_dir, f'{split}_{i:05d}')
    if frames:
        pd.concat(frames, ignore_index=True).to_pickle(base + '.pkl')
    save_json(meta, base + '.json')                 # written last: marks the part as complete


def main(args, budget=None):
    budget = budget or Budget(0)
    log = get_logger('01_feature_extraction')
    log.info('=' * 70)
    log.info(f'{C.DATASET}: feature extraction from {C.DATA_PATH}')
    parts_dir = os.path.join(WORK, 'feature_parts'); os.makedirs(parts_dir, exist_ok=True)
    split_ids = {s: D.list_split(s) for s in SPLITS}

    for split in SPLITS:
        metas = [load_json(p) for p in sorted(glob(os.path.join(parts_dir, f'{split}_*.json')))]
        done = {p for m in metas for p in m['patches']}
        todo = [p for p in split_ids[split] if p not in done]
        if not todo:
            continue
        frames = []
        meta = {'patches': [], 'total_pixels': 0, 'unlabelled_pixels': 0, 'seconds': 0.0, 'glcm_check': None}
        try:
            for k, pid in enumerate(todo):
                budget.check(15)
                t = time.time()
                bands, cl, conf, _ = D.load_patch(pid)
                if not done and k == 0 and args.verify_px > 0:   # GLCM equivalence check, first patch of the split
                    diff, n = verify_against_skimage(bands[1], bands[2], bands[3], n_pixels=args.verify_px)
                    meta['glcm_check'] = {'patch': pid, 'pixels': n, 'max_abs_diff': diff}
                    log.info(f'GLCM check vs skimage on {pid}: max |diff| = {diff:.3g} over {n} px')
                    assert diff < 1e-6, 'vectorised GLCM differs from the skimage implementation'
                rows, cols = np.nonzero(cl > 0)
                if len(rows):
                    df = pd.DataFrame(pixel_features(bands, rows, cols), columns=C.FEATURES)
                    df.insert(0, 'patch', pid)
                    df.insert(1, 'row', rows.astype(np.int16))
                    df.insert(2, 'col', cols.astype(np.int16))
                    df.insert(3, 'orig_class', cl[rows, cols].astype(np.int16))
                    df.insert(4, 'conf', conf[rows, cols].astype(np.int16))
                    frames.append(df)
                meta['patches'].append(pid)
                meta['total_pixels'] += int(cl.size)
                meta['unlabelled_pixels'] += int(cl.size - len(rows))
                meta['seconds'] += time.time() - t
                if len(meta['patches']) % 200 == 0:
                    _flush(parts_dir, split, frames, meta)
                    log.info(f'  {split}: {len(done) + k + 1}/{len(split_ids[split])} patches')
                    frames = []
                    meta = {'patches': [], 'total_pixels': 0, 'unlabelled_pixels': 0, 'seconds': 0.0, 'glcm_check': None}
        finally:
            _flush(parts_dir, split, frames, meta)
        log.info(f'{split}: all {len(split_ids[split])} patches extracted')

    # ---- merge the parts into the feature table + summary
    summary = {'dataset': C.DATASET, 'data_path': C.DATA_PATH, 'features': C.FEATURES,
               'n_features': len(C.FEATURES), 'splits': {}, 'glcm_check': []}
    tmp_h5 = os.path.join(WORK, 'features_original_labels.h5')   # written locally, then copied in one go
    for f in (tmp_h5, FEATURES_H5):
        if os.path.exists(f):
            os.remove(f)
    total_sec = 0.0
    for split in SPLITS:
        jsons = sorted(glob(os.path.join(parts_dir, f'{split}_*.json')))
        metas = [load_json(p) for p in jsons]
        dfs = [pd.read_pickle(p.replace('.json', '.pkl')) for p in jsons if os.path.exists(p.replace('.json', '.pkl'))]
        df = pd.concat(dfs, ignore_index=True)
        pats = [p for m in metas for p in m['patches']]
        assert sorted(pats) == sorted(split_ids[split]), f'{split}: extracted patches != split list'
        df.to_hdf(tmp_h5, key=split, mode='a', format='table', min_itemsize={'patch': 40}, complib='blosc:zstd', complevel=5)
        feats = df[C.FEATURES].values
        sec = sum(m['seconds'] for m in metas)
        total_sec += sec
        summary['glcm_check'] += [m['glcm_check'] for m in metas if m['glcm_check']]
        summary['splits'][split] = {
            'patches': len(split_ids[split]),
            'patches_with_labels': int(df['patch'].nunique()),
            'total_pixels': int(sum(m['total_pixels'] for m in metas)),
            'unlabelled_pixels': int(sum(m['unlabelled_pixels'] for m in metas)),
            'labelled_pixels': int(len(df)),
            'feature_matrix_shape': list(feats.shape),
            'nan_values_per_feature': {f: int(np.isnan(feats[:, j]).sum()) for j, f in enumerate(C.FEATURES)},
            'inf_values_per_feature': {f: int(np.isinf(feats[:, j]).sum()) for j, f in enumerate(C.FEATURES)},
            'conf_values': {int(k): int(v) for k, v in df['conf'].value_counts().items()},
            'seconds': round(sec, 1)}
        log.info(f'{split}: {len(split_ids[split])} patches, {len(df):,} labelled px, feature matrix {feats.shape}')
    summary['excluded_crops_without_labels'] = getattr(D, 'EXCLUDED', {})
    import shutil
    shutil.copyfile(tmp_h5, FEATURES_H5)
    summary['extraction_seconds_total'] = round(total_sec, 1)
    save_json(summary, os.path.join(DIRS['features'], 'feature_extraction_summary.json'))
    with open(os.path.join(DIRS['features'], 'feature_order.txt'), 'w') as f:
        f.write('\n'.join(f'{i:2d} {n}' for i, n in enumerate(C.FEATURES)) + '\n')
    log.info(f'Feature table: {FEATURES_H5}  (extraction {total_sec:.0f} s)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--verify_px', type=int, default=300, help='pixels per split checked against skimage (0 = skip)')
    p.add_argument('--budget', type=float, default=0, help='stop cleanly after this many seconds (0 = no limit)')
    a = p.parse_args()
    main(a, Budget(a.budget))
