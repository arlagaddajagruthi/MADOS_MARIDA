"""
Spectral indices computed from MADOS Rayleigh-corrected reflectance (rhorc), band order = config.BANDS.

Input  : array (..., 11, H, W) of reflectance, NaNs already imputed with the band means.
Output : array (..., 8, H, W) in the order config.INDICES.

Numerical safety
  * divisions use a guarded denominator: where |den| < 1e-6 the index is set to 0;
  * normalized-difference indices are clipped to [-1, 1] (rhorc can be slightly negative,
    which would otherwise produce values far outside the physical range);
  * SI uses a real cube root (np.cbrt), so negative products do not produce NaN.
"""
import numpy as np
from config import B, INDICES, NORMALIZED_DIFFERENCE, WAVELENGTHS_NM

EPS = 1e-6
L_RED, L_NIR, L_SWIR1 = WAVELENGTHS_NM[B['B4']], WAVELENGTHS_NM[B['B8']], WAVELENGTHS_NM[B['B11']]
SLOPE = (L_NIR - L_RED) / (L_SWIR1 - L_RED)          # (833-665)/(1610-665)


def _div(a, b):
    ok = np.abs(b) >= EPS
    out = np.zeros(np.broadcast_shapes(a.shape, b.shape), dtype=np.float32)
    np.divide(a, b, out=out, where=ok)
    return out


def _nd(a, b):
    return _div(a - b, a + b)


def compute_indices(x):
    x = np.asarray(x, dtype=np.float32)
    band = lambda name: x[..., B[name], :, :]
    b2, b3, b4, b5, b6, b8, b11 = (band(n) for n in ['B2', 'B3', 'B4', 'B5', 'B6', 'B8', 'B11'])
    out = {
        'NDVI': _nd(b8, b4),
        'FAI': b8 - (b4 + (b11 - b4) * SLOPE),
        'FDI': b8 - (b6 + (b11 - b6) * SLOPE * 10.0),
        'SI': np.cbrt((1.0 - band('B2')) * (1.0 - b3) * (1.0 - b4)),
        'NDWI': _nd(b3, b8),
        'NRD': _nd(b8, b5),
        'NDMI': _nd(b8, b11),
        'BSI': _div((b11 + b4) - (b8 + b2), (b11 + b4) + (b8 + b2)),
    }
    for k in NORMALIZED_DIFFERENCE:
        out[k] = np.clip(out[k], -1.0, 1.0)
    return np.stack([out[k].astype(np.float32) for k in INDICES], axis=-3)
