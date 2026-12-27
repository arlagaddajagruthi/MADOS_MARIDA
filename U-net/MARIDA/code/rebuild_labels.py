# -*- coding: utf-8 -*-
'''
rebuild_labels.py - run once, before prepare_data.py.

WHY: the *_cl.tif files in MADOS_MARIDA/MARIDA_5Class are NOT the original MARIDA labels (ids 0..15). They
already hold another, older grouping: 0 Ignored (unlabelled, Clouds, Cloud Shadows), 1 Water (incl.
Sediment-Laden Water), 2 Marine Debris, 3 Algae, 4 Other (Natural Organic Material, Ship, Foam).
The consolidated classes of the RF / MariNeXt experiments cannot be derived from them.

HOW: the same dataset folder contains the original annotation polygons (shapefiles/, attribute id = 1..15) and the
untouched confidence rasters (*_conf.tif > 0 exactly on the originally labelled pixels). The polygons are
rasterised on each patch grid (all_touched, i.e. every touched pixel) and the result is accepted only if
  * the labelled footprint equals conf > 0 on every pixel of every patch,
  * every pixel agrees with the grouping stored in *_cl.tif,
  * all 15 x 3 per-class pixel counts equal those reported by both the RF and the MariNeXt experiment.
The dataset itself is only read. Output: results/labels_15class/original_labels_15class.npz
'''
import os, json
import numpy as np
import pandas as pd
import fiona
import rasterio
from rasterio.features import rasterize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get('MADOS_MARIDA_ROOT', os.path.dirname(os.path.dirname(ROOT)))
DATA = os.environ.get('MARIDA_PATH', os.path.join(REPO, 'MARIDA_5Class'))
OUT = os.path.join(ROOT, 'results', 'labels_15class'); os.makedirs(OUT, exist_ok=True)
# original id -> id stored in MARIDA_5Class/*_cl.tif
OLD_GROUP = {1: 2, 2: 3, 3: 3, 4: 4, 5: 4, 6: 0, 7: 1, 8: 1, 9: 4, 10: 1, 11: 1, 12: 1, 13: 0, 14: 1, 15: 1}

counts_rf = pd.read_csv(os.path.join(REPO, 'Random Forest', 'MARIDA', 'consolidated_classes', 'results_consolidated', 'class_distribution', 'original_class_counts.csv'))
counts_mx = pd.read_csv(os.path.join(REPO, 'MariNeXt', 'results_marida_consolidated_5class', 'class_distribution', 'original_class_counts.csv'))
polygons, names, labels, overlaps, report = {}, [], [], [], {}
for split in ('train', 'val', 'test'):
    total = np.zeros(16, np.int64)
    for roi in open(os.path.join(DATA, 'splits', f'{split}_X.txt')).read().split():
        scene = 'S2_' + roi.rsplit('_', 1)[0]
        base = os.path.join(DATA, 'patches', scene, 'S2_' + roi)
        if scene not in polygons:
            with fiona.open(os.path.join(DATA, 'shapefiles', scene + '.shp')) as src:
                polygons[scene] = [(f['geometry'], int(f['properties']['id'])) for f in src]
        with rasterio.open(base + '.tif') as d: transform, shape = d.transform, d.shape
        with rasterio.open(base + '_cl.tif') as d: old = d.read(1)
        with rasterio.open(base + '_conf.tif') as d: labelled = d.read(1) > 0
        y = np.zeros(shape, np.uint8); n = np.zeros(shape, np.uint8)
        for c in sorted({i for _, i in polygons[scene]}, reverse=True):      # lower id wins where two classes touch one pixel
            hit = rasterize([(g, 1) for g, i in polygons[scene] if i == c], shape, transform=transform, all_touched=True, dtype='uint8') > 0
            hit &= (old == OLD_GROUP[c])
            n += hit; y[hit] = c
        assert ((y > 0) == labelled).all(), f'{roi}: footprint differs from the confidence raster'
        assert (np.array([OLD_GROUP.get(k, 0) for k in range(16)])[y] == old).all(), f'{roi}: disagrees with _cl.tif'
        for r, c in zip(*np.nonzero(n > 1)):
            overlaps.append({'split': split, 'patch': roi, 'row': int(r), 'col': int(c), 'assigned_id': int(y[r, c])})
        total += np.bincount(y.ravel(), minlength=16); names.append(roi); labels.append(y)
    for tag, d in (('RF', counts_rf), ('MariNeXt', counts_mx)):
        assert (d.sort_values('original_id')[split].values == total[1:]).all(), f'{split}: counts differ from {tag}'
    report[split] = {'labelled_pixels': int(total[1:].sum()), 'pixels_per_original_class': total[1:].tolist(), 'identical_to_RF_and_MariNeXt': True}
np.savez_compressed(os.path.join(OUT, 'original_labels_15class.npz'), names=np.array(names), labels=np.stack(labels))
report['pixels_touched_by_two_classes_of_one_old_group'] = overlaps
json.dump(report, open(os.path.join(OUT, 'rebuild_report.json'), 'w'), indent=2)
print(json.dumps(report, indent=1)); print('LABELS REBUILT AND VERIFIED:', len(names), 'patches')
