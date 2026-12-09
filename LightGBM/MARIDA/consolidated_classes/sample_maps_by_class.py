# -*- coding: utf-8 -*-
'''
sample_maps_by_class.py - example prediction maps for every consolidated class, comparing the
Random Forest and LightGBM models on the same test patches.

For each class, the N_PER_CLASS test patches with the most labelled pixels of that class are chosen.
Each figure shows: RGB | ground truth | Random Forest map | LightGBM map, with the share of that
patch's labelled pixels each model gets right, overall and for the class.

LightGBM maps that do not exist yet are computed (same code as predict_maps_lightgbm.py);
RF maps are read from Random Forest/<DATASET>/consolidated_classes/results_consolidated/predictions/maps/.

Output: results_consolidated/predictions/sample_maps_by_class/<class>/<patch>.png and sample_maps_index.csv
Usage, from LightGBM/<DATASET>/consolidated_classes:  python sample_maps_by_class.py [--n 3] [--budget S]
'''
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import rasterio
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'configuration'))
import config_lightgbm as L  # noqa: E402
sys.path.insert(0, L.RF_CC)
from cc_utils import C, CLASS_IDS, CLASS_NAMES, Budget, OutOfTime, load_json, save_json, clean_features, map_labels  # noqa: E402
import dataset_io as D  # noqa: E402
from predict_maps import image_features, PALETTE  # noqa: E402

PRED = os.path.join(L.RESULTS, 'predictions')
OUTD = os.path.join(PRED, 'sample_maps_by_class')
RF_MAPS = os.path.join(C.RESULTS, 'predictions', 'maps')
LG_MAPS = os.path.join(PRED, 'maps')


def lgbm_map(pid, booster, w):
    path = os.path.join(LG_MAPS, f'{pid}_lgbm_consolidated.tif')
    if os.path.exists(path):
        with rasterio.open(path) as src:
            return src.read(1)
    bands, cl, conf, meta = D.load_patch(pid)
    feats, (H, W) = image_features(bands)
    X, _ = clean_features(feats)
    pred = np.array(CLASS_IDS)[np.argmax(booster.predict(X) * w, axis=1)].reshape(H, W).astype(np.uint8)
    tags = meta.pop('tags', {})
    meta.update(count=1, dtype='uint8', nodata=None, driver='GTiff')
    os.makedirs(LG_MAPS, exist_ok=True)
    with rasterio.open(path + '.part', 'w', **meta) as dst:
        dst.write(pred, 1)
        dst.update_tags(**tags)
    os.replace(path + '.part', path)
    return pred


def figure(pid, cls_name, bands, cl, rf, lg, path):
    lab = cl > 0
    gt = np.full(cl.shape, -1, dtype=np.int16)
    gt[lab] = map_labels(cl[lab])
    colors = ['white', 'lightgrey'] + [PALETTE[n] for n in CLASS_NAMES]
    cmap = ListedColormap(colors)
    use = gt > 0
    cid = CLASS_IDS[CLASS_NAMES.index(cls_name)]
    cm = gt == cid
    acc = lambda p, m: 100 * (p[m] == gt[m]).mean() if m.any() else float('nan')  # noqa: E731
    rgb = np.clip(np.nan_to_num(np.moveaxis(bands[[3, 2, 1]], 0, -1)), 0, 0.15) / 0.15
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.8))
    axs[0].imshow(rgb); axs[0].set_title('RGB (B4, B3, B2)')
    axs[1].imshow(gt + 1, cmap=cmap, vmin=0, vmax=len(colors) - 1, interpolation='nearest')
    axs[1].set_title(f'Ground truth ({int(cm.sum())} {cls_name} px)')
    for ax, p, n in ((axs[2], rf, 'Random Forest'), (axs[3], lg, 'LightGBM')):
        ax.imshow(p.astype(int) + 1, cmap=cmap, vmin=0, vmax=len(colors) - 1, interpolation='nearest')
        ax.set_title(f'{n}\nlabelled px correct {acc(p, use):.1f}% | {cls_name} {acc(p, cm):.1f}%', fontsize=10)
    for a in axs:
        a.axis('off')
    handles = [Patch(color='white', label='Unlabelled', ec='k'), Patch(color='lightgrey', label=C.IGNORE_NAME)] + \
              [Patch(color=PALETTE[n], label=f'{i} {n}') for i, n in zip(CLASS_IDS, CLASS_NAMES)]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), fontsize=8, frameon=False)
    fig.suptitle(f'{C.DATASET} test patch {pid}: example for {cls_name}', y=0.99)
    fig.tight_layout(rect=(0, 0.07, 1, 0.92)); fig.savefig(path, dpi=200); plt.close(fig)
    return acc(rf, use), acc(lg, use), acc(rf, cm), acc(lg, cm)


def main(args, budget):
    ref = pd.read_hdf(os.path.join(PRED, 'test_pixel_predictions.h5'), 'test')
    counts = ref.groupby(['label', 'patch']).size().reset_index(name='n')
    sel = []
    for cid, name in zip(CLASS_IDS, CLASS_NAMES):
        top = counts[counts.label == cid].sort_values('n', ascending=False).head(args.n)
        sel += [(name, p) for p in top.patch]
    booster = lgb.Booster(model_file=os.path.join(L.RESULTS, 'models', 'lgbm_all25.txt'))
    variant = load_json(os.path.join(L.RESULTS, 'models', 'map_variant.json'))['map_variant']
    w = np.ones(len(CLASS_IDS))
    if variant == 'lgbm_tuned':
        cw = load_json(os.path.join(L.RESULTS, 'models', 'class_weights_tuned.json'))['class_weights']
        w = np.array([cw[n] for n in CLASS_NAMES])
    ipath = os.path.join(OUTD, 'sample_maps_index.csv')
    done = pd.read_csv(ipath) if os.path.exists(ipath) and not args.redo else pd.DataFrame()
    rows = done.to_dict('records')
    have = {(r['class'], r['patch']) for r in rows}
    t0 = time.time()
    try:
        for name, pid in sel:
            if (name, pid) in have:
                continue
            budget.check(25)
            lg = lgbm_map(pid, booster, w)
            with rasterio.open(os.path.join(RF_MAPS, f'{pid}_rf_consolidated.tif')) as src:
                rf = src.read(1)
            bands, cl, _, _ = D.load_patch(pid)
            d = os.path.join(OUTD, name.replace(' ', '_')); os.makedirs(d, exist_ok=True)
            a = figure(pid, name, bands, cl, rf, lg, os.path.join(d, f'{pid}.png'))
            rows.append({'class': name, 'patch': pid, 'class_pixels': int(counts[(counts.patch == pid) &
                         (counts.label == CLASS_IDS[CLASS_NAMES.index(name)])].n.iloc[0]),
                         'rf_labelled_correct_pct': round(a[0], 2), 'lgbm_labelled_correct_pct': round(a[1], 2),
                         'rf_class_correct_pct': round(a[2], 2), 'lgbm_class_correct_pct': round(a[3], 2),
                         'figure': os.path.join('sample_maps_by_class', name.replace(' ', '_'), f'{pid}.png')})
    finally:
        os.makedirs(OUTD, exist_ok=True)
        pd.DataFrame(rows).to_csv(ipath, index=False)
    save_json({'dataset': C.DATASET, 'variant': variant, 'per_class': args.n, 'figures': len(rows),
               'seconds_last_call': round(time.time() - t0, 1)}, os.path.join(OUTD, 'sample_maps_summary.json'))
    print('ALL DONE', len(rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=3)
    p.add_argument('--budget', type=float, default=0)
    p.add_argument('--redo', action='store_true', help='redraw all figures')
    a = p.parse_args()
    try:
        main(a, Budget(a.budget))
    except OutOfTime:
        print('PAUSED'); sys.exit(3)
