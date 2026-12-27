"""
Copied unchanged from MariNeXt/model_code/marinext_marida_19ch/spectral_indices.py. Only used for MARIDA (the MADOS
indices are read from the 19-channel cache, computed there by the same formulas).

Spectral indices (copy of ../marinext_indices/spectral_indices.py, the MADOS 19-channel model), computed here from
MARIDA reflectance, band order = config.BANDS. The wavelength constants are those of the MADOS model
(665 / 833 / 1610 nm), so the 8 indices are defined exactly as there.

Input  : array (..., 11, H, W) of reflectance, NaNs already imputed with the band means.
Output : array (..., 8, H, W) in the order config.INDICES.

Numerical safety
  * divisions use a guarded denominator: where |den| < 1e-6 the index is set to 0;
  * normalized-difference indices are clipped to [-1, 1] (rhorc can be slightly negative,
    which would otherwise produce values far outside the physical range);
  * SI uses a real cube root (np.cbrt), so negative products do not produce NaN.
"""
import numpy as np
from config import B, INDICES, NORMALIZED_DIFFERENCE

EPS = 1e-6
L_RED, L_NIR, L_SWIR1 = 665, 833, 1610                 # ../marinext_indices/config.py WAVELENGTHS_NM of B4, B8, B11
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
