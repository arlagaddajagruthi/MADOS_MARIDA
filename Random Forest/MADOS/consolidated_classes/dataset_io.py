# -*- coding: utf-8 -*-
'''
dataset_io.py (MADOS) - reads one crop of the original MADOS release (read only):
  Scene_<s>/{10,20,60}/Scene_<s>_L2R_rhorc_<wavelength>_<crop>.tif  (one file per band)
  Scene_<s>/10/Scene_<s>_L2R_cl_<crop>.tif, ..._conf_<crop>.tif
The 20 m / 60 m bands are upsampled to 10 m with nearest neighbour and stacked in wavelength order,
exactly as the existing utils/stack_patches.py does (but in memory, nothing is written).
Split lists: splits/{train,val,test}_X.txt with ids Scene_<s>_<crop>.
'''
import os
from glob import glob
import numpy as np
import rasterio
import rasterio.errors
from rasterio.enums import Resampling
from cc_utils import C


EXCLUDED = {}   # split -> crops listed in the split file but without a 10 m label file (_cl_)
_LISTING = {}


def _has_labels(pid):
    scene, crop = _parts(pid)
    d10 = os.path.join(C.DATA_PATH, f'Scene_{scene}', '10')
    if d10 not in _LISTING:
        _LISTING[d10] = set(os.listdir(d10))
    return f'Scene_{scene}_L2R_cl_{crop}.tif' in _LISTING[d10]


def list_split(split):
    '''Crops of a split. A crop without its 10 m _cl_ file cannot be used (the existing
    utils/stack_patches.py also only reads the labels from the 10 m folder, so it skips such crops too);
    these are listed in EXCLUDED and reported in the feature extraction summary.'''
    ids = [str(i) for i in np.atleast_1d(np.genfromtxt(os.path.join(C.DATA_PATH, 'splits', f'{split}_X.txt'), dtype='str'))]
    keep = [i for i in ids if _has_labels(i)]
    EXCLUDED[split] = [i for i in ids if i not in set(keep)]
    return keep


def _parts(pid):
    _, scene, crop = pid.split('_')
    return scene, crop


def scene_of(pid):
    return 'Scene_' + _parts(pid)[0]


def band_files(pid):
    scene, crop = _parts(pid)
    files = glob(os.path.join(C.DATA_PATH, f'Scene_{scene}', '*', f'Scene_{scene}_L2R_rhorc_*_{crop}.tif'))
    files = sorted(files, key=lambda p: int(os.path.basename(p).split('_')[-2]))
    assert len(files) == 11, f'{pid}: expected 11 band files, found {len(files)}'
    return files


def _load_patch_once(pid):
    '''-> bands (11, H, W) float32, cl (H, W) int16, conf (H, W) int16, raster meta (10 m grid).'''
    scene, crop = _parts(pid)
    files = band_files(pid)
    with rasterio.open(files[1]) as src:              # second 10 m band, as stack_patches.py
        dtype = src.read(1).dtype
        meta = src.meta.copy()
        tags = src.tags().copy()
    stack = []
    for f in files:
        factor = int(os.path.basename(os.path.dirname(f))) // 10
        with rasterio.open(f) as src:
            stack.append(src.read(1, out_shape=(int(src.height * factor), int(src.width * factor)),
                                  resampling=Resampling.nearest).astype(dtype))
    bands = np.stack(stack).astype(np.float32)
    d10 = os.path.join(C.DATA_PATH, f'Scene_{scene}', '10')
    with rasterio.open(os.path.join(d10, f'Scene_{scene}_L2R_cl_{crop}.tif')) as src:
        cl = src.read(1).astype(np.int16)
    with rasterio.open(os.path.join(d10, f'Scene_{scene}_L2R_conf_{crop}.tif')) as src:
        conf = src.read(1).astype(np.int16)
    assert cl.shape == bands.shape[1:] == conf.shape, f'{pid}: shape mismatch'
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
