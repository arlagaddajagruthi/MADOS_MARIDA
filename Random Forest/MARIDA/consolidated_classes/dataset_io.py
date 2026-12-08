# -*- coding: utf-8 -*-
'''
dataset_io.py (MARIDA) - reads one patch of the original MARIDA release (read only):
  patches/S2_<date>_<tile>/S2_<date>_<tile>_<n>.tif   (11 bands, 256 x 256)
  ..._cl.tif (class 0..15, 0 = unlabelled), ..._conf.tif (1 High, 2 Moderate, 3 Low)
Split lists: splits/{train,val,test}_X.txt with ids <date>_<tile>_<n>.
'''
import os
import numpy as np
import rasterio
import rasterio.errors
from cc_utils import C


def list_split(split):
    ids = np.genfromtxt(os.path.join(C.DATA_PATH, 'splits', f'{split}_X.txt'), dtype='str')
    return [str(i) for i in np.atleast_1d(ids)]


def patch_paths(pid):
    folder = '_'.join(['S2'] + pid.split('_')[:-1])
    name = '_'.join(['S2'] + pid.split('_'))
    base = os.path.join(C.DATA_PATH, 'patches', folder, name)
    return base + '.tif', base + '_cl.tif', base + '_conf.tif'


def scene_of(pid):
    '''Acquisition (date_tile) the patch was cut from.'''
    return '_'.join(pid.split('_')[:-1])


def _load_patch_once(pid):
    '''-> bands (11, H, W) float32 as stored, cl (H, W) int16, conf (H, W) int16, raster meta.'''
    img, cl_p, conf_p = patch_paths(pid)
    with rasterio.open(img) as src:
        bands = src.read().astype(np.float32)
        meta = src.meta.copy()
        tags = src.tags().copy()
    with rasterio.open(cl_p) as src:
        cl = src.read(1).astype(np.int16)
    with rasterio.open(conf_p) as src:
        conf = src.read(1).astype(np.int16)
    assert bands.shape[0] == 11, f'{pid}: expected 11 bands, found {bands.shape[0]}'
    assert cl.shape == bands.shape[1:] == conf.shape
    meta['tags'] = tags
    return bands, cl, conf, meta


def load_patch(pid, retries=3):
    '''load_patch with a retry: transient read errors (e.g. on a network / synced drive) are retried.'''
    import time
    for attempt in range(retries):
        try:
            return _load_patch_once(pid)
        except rasterio.errors.RasterioIOError:
            if attempt == retries - 1:
                raise
            time.sleep(2)
