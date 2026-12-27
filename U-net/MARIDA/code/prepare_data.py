# -*- coding: utf-8 -*-
'''
prepare_data.py - run BEFORE training. Checks the data that U-Net will see and writes
results/class_distribution/ (class and input statistics). Nothing in the dataset is changed.
  * class mapping identical to the Random Forest and MariNeXt config files
  * split lists: 694 / 328 / 359 patches, no patch and no scene shared between splits
  * per-class pixel counts equal to those reported by both existing experiments
  * 11 bands, 256 x 256, NaN counts; training band mean / std equal to the official constants
  * class weights 1 / ln(1.03 + p) of the consolidated training masks
'''
import os, re, ast, json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from classes import *
from dataloader import GenDEBRIS, bands_mean, bands_std, class_pixels, class_distr, gen_weights, dataset_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get('MADOS_MARIDA_ROOT', os.path.dirname(os.path.dirname(ROOT)))
OUT = os.path.join(ROOT, 'results', 'class_distribution'); os.makedirs(OUT, exist_ok=True)
BANDS = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']
NM = [440, 490, 560, 665, 705, 740, 783, 842, 865, 1600, 2200]
SPLITS = {'train': 694, 'val': 328, 'test': 359}
report = {'dataset_path': dataset_path}


def literal(path, name):
    '''value of a literal assignment in a config file, without importing it'''
    for node in ast.parse(open(path, encoding='utf-8').read()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') == name:
            return ast.literal_eval(node.value)
    raise KeyError(name)


rf = os.path.join(REPO, 'Random Forest', 'MARIDA', 'consolidated_classes')
mx = os.path.join(REPO, 'MariNeXt')
for tag, cfg, cls in [('RF', os.path.join(rf, 'configuration', 'config.py'), 'CONSOLIDATED_CLASSES'),
                      ('MariNeXt', os.path.join(mx, 'model_code', 'marinext_marida_consolidated', 'config.py'), 'TARGET_CLASSES')]:
    assert literal(cfg, 'MAPPING') == MAPPING and literal(cfg, cls) == CONSOLIDATED_CLASSES \
        and literal(cfg, 'ORIGINAL_CLASSES') == ORIGINAL_CLASSES and literal(cfg, 'IGNORE_ID') == IGNORE_ID, tag
    report[f'mapping_identical_to_{tag}'] = True
ref = {'RF': pd.read_csv(os.path.join(rf, 'results_consolidated', 'class_distribution', 'original_class_counts.csv')),
       'MariNeXt': pd.read_csv(os.path.join(mx, 'results_marida_consolidated_5class', 'class_distribution', 'original_class_counts.csv'))}

from dataloader import labels_file
L = np.load(labels_file); row = {str(n): k for k, n in enumerate(L['names'])}; L = L['labels']
names, counts, orig, stats = {}, {}, {}, {}
for s, n in SPLITS.items():
    ds = GenDEBRIS(s)                                        # the loader used for training / evaluation
    names[s] = [str(x) for x in ds.ROIs]
    assert len(ds) == n == len(set(names[s])), s
    assert all(x.shape == (11, 256, 256) for x in ds.X) and all(y.shape == (256, 256) for y in ds.y)
    assert not any(np.isinf(x).any() for x in ds.X)
    counts[s] = sum(np.bincount(y.ravel(), minlength=6) for y in ds.y)
    o = np.zeros(16, np.int64)
    for r in names[s]:
        o += np.bincount(L[row[r]].ravel(), minlength=16)
    orig[s] = o
    for tag, d in ref.items():
        assert (d.sort_values('original_id')[s].values == o[1:]).all(), f'{s}: counts differ from {tag}'
    sm = np.zeros(11); sq = np.zeros(11); ok = np.zeros(11, np.int64)
    for x in ds.X:
        v = x.reshape(11, -1).astype(np.float64)
        ok += (~np.isnan(v)).sum(1); sm += np.nansum(v, 1); sq += np.nansum(v * v, 1)
    stats[s] = dict(mean=sm / ok, std=np.sqrt(sq / ok - (sm / ok) ** 2), nan=n * 65536 - ok)
    report[s] = {'patches': n, 'patches_without_usable_label (only Clouds)': int(sum(not (y > 0).any() for y in ds.y)),
                 'labelled_pixels': int(o[1:].sum()), 'ignored_clouds': int(o[6]), 'unlabelled': int(o[0]),
                 'pixels_used': int(counts[s][1:].sum()), 'nan_band_values': int(stats[s]['nan'].sum()),
                 'class_pixels': {CONSOLIDATED_CLASSES[c]: int(counts[s][c]) for c in CLASS_IDS}}
    assert counts[s][0] == o[0] + o[6]
    del ds
report['counts_identical_to_RF_and_MariNeXt'] = True
assert (counts['train'][1:] == class_pixels.numpy()).all()
assert np.allclose(stats['train']['mean'], bands_mean, rtol=1e-4) and np.allclose(stats['train']['std'], bands_std, rtol=1e-4)
report['official_band_mean_std_equal_training_split'] = True
for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
    report[f'shared_patches_{a}_{b}'] = len(set(names[a]) & set(names[b]))
    report[f'shared_scenes_{a}_{b}'] = len({x.rsplit('_', 1)[0] for x in names[a]} & {x.rsplit('_', 1)[0] for x in names[b]})
    assert report[f'shared_patches_{a}_{b}'] == 0

pd.DataFrame({'original_id': range(1, 16), 'original_name': [ORIGINAL_CLASSES[i] for i in range(1, 16)],
              'consolidated_id': [MAPPING[i] for i in range(1, 16)],
              'consolidated_name': [CONSOLIDATED_CLASSES.get(MAPPING[i], IGNORE_NAME) for i in range(1, 16)],
              **{s: orig[s][1:] for s in SPLITS}}).to_csv(os.path.join(OUT, 'original_class_counts_and_mapping.csv'), index=False)
w = gen_weights(class_distr, c=1.03).numpy()
ct = pd.DataFrame({'class_id': CLASS_IDS, 'class_name': CLASS_NAMES})
for s in SPLITS:
    ct[s] = counts[s][1:]; ct[s + '_%'] = (100 * ct[s] / ct[s].sum()).round(3)
ct['loss_weight'] = w
ct.to_csv(os.path.join(OUT, 'consolidated_class_counts.csv'), index=False)
pd.DataFrame({'band': BANDS, 'wavelength_nm': NM, 'mean_used': bands_mean, 'std_used': bands_std,
              **{f'{s}_{k}': stats[s][k] for s in SPLITS for k in ('mean', 'std', 'nan')}}).to_csv(os.path.join(OUT, 'input_band_statistics.csv'), index=False)
json.dump(report, open(os.path.join(OUT, 'data_validation.json'), 'w'), indent=2)

fig, ax = plt.subplots(figsize=(9, 4.5)); x = np.arange(NUM_CLASSES)
for i, s in enumerate(SPLITS):
    b = ax.bar(x + (i - 1) * .27, counts[s][1:], .27, label=s)
    ax.bar_label(b, [f'{v:,}' for v in counts[s][1:]], fontsize=6.5, rotation=90, padding=2)
ax.set_yscale('log'); ax.set_ylim(100, 3e6); ax.set_xticks(x, CLASS_NAMES); ax.set_ylabel('Labelled pixels (log scale)')
ax.set_title('MARIDA: consolidated class distribution (ignored pixels excluded)'); ax.legend(); ax.grid(axis='y', alpha=.3); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'visualizations', 'class_distribution.png'), dpi=300)
print(json.dumps(report, indent=2)); print(ct.to_string(index=False)); print('ALL DATA CHECKS PASSED')
