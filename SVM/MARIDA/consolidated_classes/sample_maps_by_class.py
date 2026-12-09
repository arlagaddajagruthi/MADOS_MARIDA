# -*- coding: utf-8 -*-
'''
sample_maps_by_class.py - example SVM prediction maps for every consolidated class, next to the
Random Forest and LightGBM maps of the same test patches.

For each class, the N test patches with the most labelled pixels of that class are chosen (the same rule
as the LightGBM examples, so the patches match). Each figure shows:
RGB | ground truth | Random Forest | LightGBM | SVM, with the share of that patch's labelled pixels each
model gets right, overall and for the class. Only these patches are mapped with the SVM.

Output: results_consolidated/predictions/maps/<patch>_svm_consolidated.tif,
        results_consolidated/predictions/sample_maps_by_class/<class>/<patch>.png, sample_maps_index.csv
Usage, from SVM/<DATASET>/consolidated_classes:  python sample_maps_by_class.py [--n 3] [--budget S] [--redo]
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
sys.path.insert(0, os.path.join(HERE, 'configuration'))
import config_svm as S  # noqa: E402
sys.path.insert(0, S.RF_CC)
from cc_utils import C, CLASS_IDS, CLASS_NAMES, Budget, OutOfTime, load_json, save_json, clean_features, map_labels  # noqa: E402
import dataset_io as D  # noqa: E402
from predict_maps import image_features, PALETTE  # noqa: E402

PRED = os.path.join(S.RESULTS, 'predictions')
OUTD = os.path.join(PRED, 'sample_maps_by_class')
SVM_MAPS = os.path.join(PRED, 'maps')
OTHER = {'Random Forest': os.path.join(C.RESULTS, 'predictions', 'maps', '{}_rf_consolidated.tif'),
         'LightGBM': os.path.join(S.LGBM_CC, 'results_consolidated', 'predictions', 'maps', '{}_lgbm_consolidated.tif')}
IDS = np.array(CLASS_IDS)


def svm_map(pid, pipe, b):
    path = os.path.join(SVM_MAPS, f'{pid}_svm_consolidated.tif')
    if os.path.exists(path):
        with rasterio.open(path) as src:
            return src.read(1)
    bands, cl, conf, meta = D.load_patch(pid)
    feats, (H, W) = image_features(bands)
    X, _ = clean_features(feats)
    dec = np.vstack([pipe.decision_function(X[i:i + S.PREDICT_CHUNK]) for i in range(0, len(X), S.PREDICT_CHUNK)])
    pred = IDS[np.argmax(dec + b, axis=1)].reshape(H, W).astype(np.uint8)
    tags = meta.pop('tags', {})
    meta.update(count=1, dtype='uint8', nodata=None, driver='GTiff')
    os.makedirs(SVM_MAPS, exist_ok=True)
    with rasterio.open(path + '.part', 'w', **meta) as dst:
        dst.write(pred, 1)
        dst.update_tags(**tags)
    os.replace(path + '.part', path)
    return pred


def read_map(tmpl, pid):
    p = tmpl.format(pid)
    if not os.path.exists(p):
        return None
    with rasterio.open(p) as src:
        return src.read(1)


def figure(pid, cls_name, bands, cl, preds, path):
    lab = cl > 0
    gt = np.full(cl.shape, -1, dtype=np.int16)
    gt[lab] = map_labels(cl[lab])
    colors = ['white', 'lightgrey'] + [PALETTE[n] for n in CLASS_NAMES]
    cmap = ListedColormap(colors)
    use = gt > 0
    cm = gt == CLASS_IDS[CLASS_NAMES.index(cls_name)]
    acc = lambda p, m: 100 * (p[m] == gt[m]).mean() if m.any() else float('nan')  # noqa: E731
    rgb = np.clip(np.nan_to_num(np.moveaxis(bands[[3, 2, 1]], 0, -1)), 0, 0.15) / 0.15
    fig, axs = plt.subplots(1, 2 + len(preds), figsize=(4.2 * (2 + len(preds)), 4.9))
    axs[0].imshow(rgb); axs[0].set_title('RGB (B4, B3, B2)')
    axs[1].imshow(gt + 1, cmap=cmap, vmin=0, vmax=len(colors) - 1, interpolation='nearest')
    axs[1].set_title(f'Ground truth ({int(cm.sum())} {cls_name} px)')
    out = {}
    for ax, (n, p) in zip(axs[2:], preds.items()):
        ax.imshow(p.astype(int) + 1, cmap=cmap, vmin=0, vmax=len(colors) - 1, interpolation='nearest')
        out[n] = (acc(p, use), acc(p, cm))
        ax.set_title(f'{n}\nlabelled {out[n][0]:.1f}% | {cls_name} {out[n][1]:.1f}%', fontsize=10)
    for a in axs:
        a.axis('off')
    handles = [Patch(color='white', label='Unlabelled', ec='k'), Patch(color='lightgrey', label=C.IGNORE_NAME)] + \
              [Patch(color=PALETTE[n], label=f'{i} {n}') for i, n in zip(CLASS_IDS, CLASS_NAMES)]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), fontsize=8, frameon=False)
    fig.suptitle(f'{C.DATASET} test patch {pid}: example for {cls_name} (% of labelled pixels correct)', y=0.99)
    fig.tight_layout(rect=(0, 0.07, 1, 0.92)); fig.savefig(path, dpi=200); plt.close(fig)
    return out


def main(args, budget):
    ref = pd.read_hdf(os.path.join(PRED, 'test_pixel_predictions.h5'), 'test')
    counts = ref.groupby(['label', 'patch']).size().reset_index(name='n')
    sel = []
    for cid, name in zip(CLASS_IDS, CLASS_NAMES):
        top = counts[counts.label == cid].sort_values('n', ascending=False).head(args.n)
        sel += [(name, p, int(n)) for p, n in zip(top.patch, top.n)]
    pipe = load(os.path.join(S.RESULTS, 'models', 'svm_all25.joblib'))
    variant = load_json(os.path.join(S.RESULTS, 'models', 'map_variant.json'))['map_variant']
    b = np.zeros(len(CLASS_IDS))
    if variant == 'svm_tuned':
        off = load_json(os.path.join(S.RESULTS, 'models', 'score_offsets_tuned.json'))['score_offsets']
        b = np.array([off[n] for n in CLASS_NAMES])
    ipath = os.path.join(OUTD, 'sample_maps_index.csv')
    done = pd.read_csv(ipath) if os.path.exists(ipath) and not args.redo else pd.DataFrame()
    rows = done.to_dict('records')
    have = {(r['class'], r['patch']) for r in rows}
    t0 = time.time()
    try:
        for name, pid, n in sel:
            if (name, pid) in have:
                continue
            budget.check(30)
            sv = svm_map(pid, pipe, b)
            preds = {k: m for k, m in ((k, read_map(t, pid)) for k, t in OTHER.items()) if m is not None}
            preds['SVM'] = sv
            bands, cl, _, _ = D.load_patch(pid)
            d = os.path.join(OUTD, name.replace(' ', '_')); os.makedirs(d, exist_ok=True)
            a = figure(pid, name, bands, cl, preds, os.path.join(d, f'{pid}.png'))
            row = {'class': name, 'patch': pid, 'class_pixels': n}
            for k, (al, ac) in a.items():
                key = {'Random Forest': 'rf', 'LightGBM': 'lgbm', 'SVM': 'svm'}[k]
                row[f'{key}_labelled_correct_pct'] = round(al, 2); row[f'{key}_class_correct_pct'] = round(ac, 2)
            row['figure'] = os.path.join('sample_maps_by_class', name.replace(' ', '_'), f'{pid}.png')
            rows.append(row)
    finally:
        os.makedirs(OUTD, exist_ok=True)
        pd.DataFrame(rows).to_csv(ipath, index=False)
    save_json({'dataset': C.DATASET, 'svm_variant': variant, 'per_class': args.n, 'figures': len(rows),
               'seconds_last_call': round(time.time() - t0, 1)}, os.path.join(OUTD, 'sample_maps_summary.json'))
    print('ALL DONE', len(rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=3)
    p.add_argument('--budget', type=float, default=0)
    p.add_argument('--redo', action='store_true')
    a = p.parse_args()
    try:
        main(a, Budget(a.budget))
    except OutOfTime:
        print('PAUSED'); sys.exit(3)
