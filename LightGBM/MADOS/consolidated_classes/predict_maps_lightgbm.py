# -*- coding: utf-8 -*-
'''
predict_maps_lightgbm.py - prediction maps of every TEST patch with the 25-feature LightGBM model.

Uses the same per-patch features and NaN handling as the RF maps (predict_maps.image_features,
cc_utils.clean_features). The variant (plain or validation-tuned class weights) is the one chosen
on validation macro F1 by train_eval_lightgbm.py (models/map_variant.json).

Resumable: with --budget the script stops cleanly and continues with the next patch in the next call.

Output: LightGBM/<DATASET>/consolidated_classes/results_consolidated/predictions/
  maps/<patch id>_lgbm_consolidated.tif, previews/<patch id>.png, prediction_maps_summary.json
  results_consolidated/logs/timing_maps.json, predict_maps_lightgbm.log
Usage, from LightGBM/<DATASET>/consolidated_classes:  python predict_maps_lightgbm.py [--budget S]
'''
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import rasterio
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'configuration'))
import config_lightgbm as L  # noqa: E402
sys.path.insert(0, L.RF_CC)                                 # same feature code and data reader as the RF maps
from cc_utils import C, CLASS_IDS, CLASS_NAMES, Budget, OutOfTime, save_json, load_json, clean_features  # noqa: E402
import dataset_io as D  # noqa: E402
from predict_maps import image_features, preview  # noqa: E402
assert C.DATASET == L.DATASET

OUT = L.RESULTS
MODELS = os.path.join(OUT, 'models')
PRED = os.path.join(OUT, 'predictions')


def main(args, budget):
    import logging
    log = logging.getLogger('lightgbm_maps')
    os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)
    if not log.handlers:
        log.setLevel(logging.INFO); log.propagate = False
        for h in (logging.FileHandler(os.path.join(OUT, 'logs', 'predict_maps_lightgbm.log'), mode='a', encoding='utf-8'),
                  logging.StreamHandler(sys.stdout)):
            h.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')); log.addHandler(h)
    maps_dir = os.path.join(PRED, 'maps'); os.makedirs(maps_dir, exist_ok=True)
    prev_dir = os.path.join(PRED, 'previews'); os.makedirs(prev_dir, exist_ok=True)
    os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)
    tpath = os.path.join(OUT, 'logs', 'timing_maps.json')
    timing = load_json(tpath) if os.path.exists(tpath) else {'seconds': 0.0, 'calls': 0, 'per_patch': {}, 'done': False}
    t_call = time.time()

    booster = lgb.Booster(model_file=os.path.join(MODELS, 'lgbm_all25.txt'))
    variant = load_json(os.path.join(MODELS, 'map_variant.json'))['map_variant']
    w = np.ones(len(CLASS_IDS))
    if variant == 'lgbm_tuned':
        cw = load_json(os.path.join(MODELS, 'class_weights_tuned.json'))['class_weights']
        w = np.array([cw[n] for n in CLASS_NAMES])
    ids = np.array(CLASS_IDS)
    patches = D.list_split('test')
    mpath = lambda p: os.path.join(maps_dir, f'{p}_lgbm_consolidated.tif')  # noqa: E731
    per = float(np.percentile(list(timing['per_patch'].values()), 90)) if timing['per_patch'] else 10.0
    try:
        for pid in patches:
            if os.path.exists(mpath(pid)):
                continue
            budget.check(per * 1.5 + 5)
            t = time.time()
            bands, cl, conf, meta = D.load_patch(pid)
            feats, (H, W) = image_features(bands)
            X, _ = clean_features(feats)
            pred = ids[np.argmax(booster.predict(X) * w, axis=1)].reshape(H, W).astype(np.uint8)
            tags = meta.pop('tags', {})
            meta.update(count=1, dtype='uint8', nodata=None, driver='GTiff')
            tmp = mpath(pid) + '.part'
            with rasterio.open(tmp, 'w', **meta) as dst:
                dst.write(pred, 1)
                dst.update_tags(**tags, lgbm_classes=str({int(i): n for i, n in zip(CLASS_IDS, CLASS_NAMES)}), lgbm_variant=variant)
            os.replace(tmp, mpath(pid))
            timing['per_patch'][pid] = round(time.time() - t, 2)
            per = float(np.percentile(list(timing['per_patch'].values()), 90))
            if len(timing['per_patch']) % 25 == 0:
                log.info(f'  {len(timing["per_patch"])}/{len(patches)} LightGBM maps')

        budget.check(100)
        ref = pd.read_hdf(os.path.join(PRED, 'test_pixel_predictions.h5'), 'test')
        ref = {p: g for p, g in ref.groupby('patch')}
        area = np.zeros(len(CLASS_IDS), dtype=np.int64)
        invalid = checked = mismatched = 0
        diversity = []
        for pid in patches:
            with rasterio.open(mpath(pid)) as src:
                pred = src.read(1)
            invalid += int(np.isin(pred, CLASS_IDS, invert=True).sum())
            area += np.array([(pred == c).sum() for c in CLASS_IDS])
            if pid in ref:
                g = ref[pid]
                mismatched += int((pred[g['row'].values, g['col'].values] != g['pred'].values).sum())
                checked += len(g)
                diversity.append((g['label'].nunique(), len(g), pid))
        sel = [p for _, _, p in sorted(diversity, reverse=True)[:C.N_PREVIEW_MAPS]]
        for pid in sel:
            bands, cl, _, _ = D.load_patch(pid)
            with rasterio.open(mpath(pid)) as src:
                pr = src.read(1)
            preview(pid, bands, cl, pr, os.path.join(prev_dir, f'{pid}.png'))
        summ = {'dataset': C.DATASET, 'model': 'LightGBM, 25 features', 'variant': variant,
                'test_patches': len(patches), 'maps_written': len(patches), 'pixels_with_invalid_class_id': invalid,
                'predicted_pixels_per_class': {n: int(a) for n, a in zip(CLASS_NAMES, area)},
                'labelled_pixels_checked_against_test_evaluation': checked, 'mismatches_with_test_evaluation': mismatched,
                'preview_patches': sel, 'map_seconds_total': round(sum(timing['per_patch'].values()), 1),
                'map_seconds_per_patch_mean': round(float(np.mean(list(timing['per_patch'].values()))), 2)}
        save_json(summ, os.path.join(PRED, 'prediction_maps_summary.json'))
        timing['done'] = True
        log.info(f'LightGBM maps done: {summ}')
    finally:
        timing['seconds'] = round(timing['seconds'] + time.time() - t_call, 1)
        timing['calls'] += 1
        save_json(timing, tpath)
    print('ALL DONE' if timing['done'] else 'PAUSED')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--budget', type=float, default=0, help='stop cleanly after this many seconds (0 = no limit)')
    a = p.parse_args()
    try:
        main(a, Budget(a.budget))
    except OutOfTime:
        print('PAUSED')
        sys.exit(3)
