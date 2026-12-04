"""MADOS patch loading, identical in effect to MariNeXt/utils/dataset.py (MADOS class):
bands sorted by wavelength, 20 m / 60 m bands upsampled to 10 m with nearest-neighbour
(rasterio Resampling.nearest with an integer factor == pixel replication), NaNs imputed
with the band means, then standardised with bands_mean / bands_std.
Labels: stored 1..15 (0 = unannotated) -> returned as 0..14 with -1 = unannotated."""
import os, glob
import numpy as np
from marinext_numpy import BANDS_MEAN, BANDS_STD

try:
    import tifffile
    def _read(p): return tifffile.imread(p)
except ImportError:
    from PIL import Image
    def _read(p): return np.array(Image.open(p))


def load_patch(mados_root, name):
    scene, crop = name.rsplit('_', 1)
    files = glob.glob(os.path.join(mados_root, scene, '*', f'{scene}_L2R_rhorc_*_{crop}.tif'))
    files = sorted(files, key=lambda p: int(p.split('_')[-2]))
    assert len(files) == 11, (name, len(files))
    bands = []
    for f in files:
        a = _read(f).astype(np.float32)
        k = int(os.path.basename(os.path.dirname(f))) // 10
        if k > 1:
            a = np.repeat(np.repeat(a, k, 0), k, 1)
        bands.append(a)
    raw = np.stack(bands)                                   # (11,240,240) reflectance
    nan = np.isnan(raw)
    raw = np.where(nan, BANDS_MEAN[:, None, None], raw)
    x = (raw - BANDS_MEAN[:, None, None]) / BANDS_STD[:, None, None]
    lab = _read(os.path.join(mados_root, scene, '10', f'{scene}_L2R_cl_{crop}.tif')).astype(np.int64) - 1
    return x.astype(np.float32), raw.astype(np.float32), lab
