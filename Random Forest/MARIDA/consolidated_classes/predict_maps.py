# -*- coding: utf-8 -*-
'''
predict_maps.py - full prediction maps of every TEST patch with the 25-feature consolidated RF.

Per patch: the same 25 features as the training table (bands, the existing index formulas, GLCM via
glcm_vectorized.glcm_image) and the same NaN handling (cc_utils.clean_features), then model.predict.

Output: results_consolidated/predictions/
  maps/<patch id>_rf_consolidated.tif   (uint8, consolidated class ids 1..K, georeferencing of the patch)
  previews/<patch id>.png               (RGB | ground truth | prediction) for N_PREVIEW_MAPS patches
  prediction_maps_summary.json          (valid-id check, predicted class areas, consistency with the
                                          pixel-level test evaluation)
'''
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import rasterio
from joblib import load
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cc_utils import (C, DIRS, CLASS_IDS, CLASS_NAMES, WORK, Budget, get_logger, save_json,  # noqa: E402
                      load_json, clean_features, map_labels)
import dataset_io as D  # noqa: E402
from extract_features import indices_image  # noqa: E402
from glcm_vectorized import glcm_image  # noqa: E402

PALETTE = {'Marine Debris': '#e41a1c', 'Algae': '#2ca02c', 'Water': '#1f3b8c', 'Sediment-Laden Water': '#e6c229',
           'Non-Pollutants': '#8c564b', 'Oil Spill': '#b15dd6'}


def image_features(bands):
    H, W = bands.shape[1:]
    raw = bands.reshape(11, -1).T
    si = indices_image(bands).reshape(8, -1).T
    tex = glcm_image(bands[1], bands[2], bands[3]).reshape(-1, 6)
    return np.concatenate([raw, si, tex], axis=1), (H, W)


def preview(pid, bands, cl, pred, path):
    rgb = np.clip(np.nan_to_num(np.moveaxis(bands[[3, 2, 1]], 0, -1)), 0, 0.15) / 0.15
    disp_gt = np.full(cl.shape, -1, dtype=np.int16)            # -1 unlabelled
    lab = cl > 0
    disp_gt[lab] = map_labels(cl[lab])                          # 0 = ignored (e.g. clouds)
    colors = ['white', 'lightgrey'] + [PALETTE[n] for n in CLASS_NAMES]
    cmap = ListedColormap(colors)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
    axs[0].imshow(rgb); axs[0].set_title('RGB (B4, B3, B2)')
    axs[1].imshow(disp_gt + 1, cmap=cmap, vmin=0, vmax=len(colors) - 1, interpolation='nearest')
    axs[1].set_title('Ground truth (consolidated)')
    axs[2].imshow(pred.astype(int) + 1, cmap=cmap, vmin=0, vmax=len(colors) - 1, interpolation='nearest')
    axs[2].set_title('RF prediction (25 features)')
    for a in axs:
        a.axis('off')
    handles = [Patch(color='white', label='Unlabelled', ec='k'), Patch(color='lightgrey', label=C.IGNORE_NAME)] + \
              [Patch(color=PALETTE[n], label=f'{i} {n}') for i, n in zip(CLASS_IDS, CLASS_NAMES)]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), fontsize=8, frameon=False)
    fig.suptitle(f'{C.DATASET} test patch {pid}')
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(path, dpi=200); plt.close(fig)


def main(args, budget=None):
    budget = budget or Budget(0)
    log = get_logger('05_prediction_maps')
    log.info('=' * 70)
    model = load(os.path.join(DIRS['models'], 'rf_consolidated_all25.joblib'))
    maps_dir = os.path.join(DIRS['predictions'], 'maps'); os.makedirs(maps_dir, exist_ok=True)
    prev_dir = os.path.join(DIRS['predictions'], 'previews'); os.makedirs(prev_dir, exist_ok=True)
    ids = D.list_split('test')
    if args.limit:
        ids = ids[:args.limit]
    os.makedirs(WORK, exist_ok=True)
    tpath = os.path.join(WORK, 'maps_seconds.json')
    sec = load_json(tpath) if os.path.exists(tpath) else {}
    mpath = lambda p: os.path.join(maps_dir, f'{p}_rf_consolidated.tif')  # noqa: E731
    per_patch = max(sec.values()) if sec else 10.0
    for k, pid in enumerate(ids):
        if os.path.exists(mpath(pid)):
            continue
        budget.check(per_patch * 1.5 + 5)
        t = time.time()
        bands, cl, conf, meta = D.load_patch(pid)
        feats, (H, W) = image_features(bands)
        X, _ = clean_features(feats)
        pred = model.predict(X).reshape(H, W).astype(np.uint8)
        tags = meta.pop('tags', {})
        meta.update(count=1, dtype='uint8', nodata=None, driver='GTiff')
        tmp = mpath(pid) + '.part'
        with rasterio.open(tmp, 'w', **meta) as dst:
            dst.write(pred, 1)
            dst.update_tags(**tags, rf_classes=str({int(i): n for i, n in zip(CLASS_IDS, CLASS_NAMES)}))
        os.replace(tmp, mpath(pid))
        sec[pid] = time.time() - t
        per_patch = max(per_patch if len(sec) > 1 else 0, sec[pid])
        save_json(sec, tpath)
        if len(sec) % 25 == 0:
            log.info(f'  {len(sec)}/{len(ids)} maps ({np.mean(list(sec.values())):.1f} s/patch)')

    # ---- checks over all written maps
    budget.check(100)
    t0 = time.time()
    ref = pd.read_hdf(os.path.join(DIRS['predictions'], 'test_pixel_predictions.h5'), 'test')
    ref = {p: g for p, g in ref.groupby('patch')}
    area = np.zeros(len(CLASS_IDS), dtype=np.int64)
    invalid, checked, mismatched, diversity = 0, 0, 0, []
    for pid in ids:
        with rasterio.open(mpath(pid)) as src:
            pred = src.read(1)
        invalid += int(np.isin(pred, CLASS_IDS, invert=True).sum())
        area += np.array([(pred == c).sum() for c in CLASS_IDS])
        if pid in ref:                                       # same pixels as in the test evaluation
            g = ref[pid]
            mismatched += int((pred[g['row'].values, g['col'].values] != g['pred'].values).sum())
            checked += len(g)
            gt = set(g['label'].tolist())
            diversity.append((len(gt), len(g), pid))

    # previews for the most class-diverse patches
    sel = [p for _, _, p in sorted(diversity, reverse=True)[:C.N_PREVIEW_MAPS]]
    for pid in sel:
        bands, cl, _, _ = D.load_patch(pid)
        with rasterio.open(os.path.join(maps_dir, f'{pid}_rf_consolidated.tif')) as src:
            pred = src.read(1)
        preview(pid, bands, cl, pred, os.path.join(prev_dir, f'{pid}.png'))

    summ = {'dataset': C.DATASET, 'test_patches': len(ids), 'maps_written': len(ids),
            'pixels_with_invalid_class_id': invalid, 'valid_ids': CLASS_IDS,
            'predicted_pixels_per_class': {n: int(a) for n, a in zip(CLASS_NAMES, area)},
            'labelled_pixels_checked_against_test_evaluation': checked,
            'mismatches_with_test_evaluation': mismatched, 'preview_patches': sel,
            'map_seconds_total': round(sum(sec.values()), 1),
            'map_seconds_per_patch_mean': round(float(np.mean(list(sec.values()))), 2) if sec else None,
            'check_and_preview_seconds': round(time.time() - t0, 1)}
    save_json(summ, os.path.join(DIRS['predictions'], 'prediction_maps_summary.json'))
    assert invalid == 0, 'invalid class ids in prediction maps'
    assert mismatched == 0, 'prediction maps disagree with the pixel-level test evaluation'
    log.info(f'Prediction maps done: {summ}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--limit', type=int, default=0, help='only the first N test patches (0 = all)')
    p.add_argument('--budget', type=float, default=0, help='stop cleanly after this many seconds (0 = no limit)')
    a = p.parse_args()
    main(a, Budget(a.budget))
