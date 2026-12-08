# -*- coding: utf-8 -*-
'''
glcm_vectorized.py - the 6 GLCM texture features of random_forest/engineering_patches.py::texture(),
computed for many pixels at once with numpy instead of one skimage call per pixel.

Same definition as the existing pipeline (and the official MARIDA code):
  * grayscale of the RGB composite (B4, B3, B2) clipped to [0, 0.15] and scaled to [0, 1] (skimage rgb2gray)
  * quantised with np.digitize(gray, np.linspace(0, 1, max_value)) -> levels 0..max_value (17 levels)
  * 13 x 13 window, image padded with mode='reflect'
  * GLCM at distance 1, angles 0, 45, 90, 135 deg, symmetric, normed, then averaged over the 4 angles
  * properties CON, DIS, HOMO, ENER, COR, ASM exactly as skimage.feature.graycoprops
    (incl. correlation = 1 where a standard deviation is < 1e-15)

`verify_against_skimage()` checks the result against the original per-pixel skimage code.
'''
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from skimage.color import rgb2gray

WINDOW_SIZE = 13
MAX_VALUE = 16
TEXTURE_NAMES = ['CON', 'DIS', 'HOMO', 'ENER', 'COR', 'ASM']


def quantized_gray(b2, b3, b4, max_value=MAX_VALUE):
    '''b2, b3, b4: (H, W) reflectance of Sentinel-2 bands 2, 3, 4 (nm490, nm560, nm665).'''
    rgb = np.stack([b4, b3, b2], axis=-1).astype(np.float32)   # = img[:, :, [2, 1, 0]] in the original
    rgb[rgb < 0.0] = 0.0
    rgb[rgb > 0.15] = 0.15
    rgb = rgb / 0.15
    gray = rgb2gray(rgb)
    bins = np.linspace(0.00, 1.00, max_value)
    return np.digitize(gray, bins).astype(np.uint8)


def padded_levels(b2, b3, b4, window_size=WINDOW_SIZE, max_value=MAX_VALUE):
    '''Quantised image padded like the original (np.pad(gray, (w-1)//2, mode="reflect")).
    np.digitize is element-wise, so digitize-then-pad == pad-then-digitize.'''
    assert (window_size - 1) % 2 == 0
    return np.pad(quantized_gray(b2, b3, b4, max_value), (window_size - 1) // 2, mode='reflect')


def _props(P, levels):
    '''P: (N, levels*levels) normalised GLCMs -> (N, 6) float64 [CON, DIS, HOMO, ENER, COR, ASM].'''
    I, J = np.meshgrid(np.arange(levels), np.arange(levels), indexing='ij')
    I = I.ravel().astype(np.float64); J = J.ravel().astype(np.float64)
    d = I - J
    con = P @ (d ** 2)
    dis = P @ np.abs(d)
    homo = P @ (1.0 / (1.0 + d ** 2))
    asm = np.einsum('ij,ij->i', P, P)
    ener = np.sqrt(asm)
    mu_i = P @ I
    mu_j = P @ J
    di = I[None, :] - mu_i[:, None]
    dj = J[None, :] - mu_j[:, None]
    std_i = np.sqrt(np.einsum('ij,ij->i', P, di ** 2))
    std_j = np.sqrt(np.einsum('ij,ij->i', P, dj ** 2))
    cov = np.einsum('ij,ij->i', P, di * dj)
    cor = np.ones_like(cov)
    ok = ~((std_i < 1e-15) | (std_j < 1e-15))
    cor[ok] = cov[ok] / (std_i[ok] * std_j[ok])
    return np.stack([con, dis, homo, ener, cor, asm], axis=1)


def glcm_features(qpad, rows, cols, window_size=WINDOW_SIZE, max_value=MAX_VALUE, chunk=8192):
    '''GLCM features for the pixels (rows[k], cols[k]) of the un-padded image.
    qpad: output of padded_levels(). Returns (N, 6) float32 in TEXTURE_NAMES order.'''
    levels = max_value + 1
    L2 = levels * levels
    win = sliding_window_view(qpad, (window_size, window_size))
    rows = np.asarray(rows); cols = np.asarray(cols)
    out = np.empty((len(rows), 6), dtype=np.float32)
    for s in range(0, len(rows), chunk):
        W = win[rows[s:s + chunk], cols[s:s + chunk]].astype(np.int64)        # (n, w, w)
        n = W.shape[0]
        base = (np.arange(n, dtype=np.int64) * L2)[:, None, None]
        P = np.zeros((n, L2), dtype=np.float64)
        # distance 1 at 0, 45, 90, 135 degrees (sign of the offset is irrelevant: symmetric=True)
        for a, b in ((W[:, :, :-1], W[:, :, 1:]),
                     (W[:, :-1, :-1], W[:, 1:, 1:]),
                     (W[:, :-1, :], W[:, 1:, :]),
                     (W[:, :-1, 1:], W[:, 1:, :-1])):
            codes = np.concatenate([(a * levels + b + base).ravel(), (b * levels + a + base).ravel()])
            cnt = np.bincount(codes, minlength=n * L2).reshape(n, L2).astype(np.float64)
            P += cnt / cnt.sum(axis=1, keepdims=True)                          # normed per angle
        P /= 4.0                                                                # mean over angles
        P /= P.sum(axis=1, keepdims=True)                                       # graycoprops re-normalises
        out[s:s + n] = _props(P, levels)
    return out


def glcm_image(b2, b3, b4, window_size=WINDOW_SIZE, max_value=MAX_VALUE):
    '''Full (H, W, 6) texture image, as written by engineering_patches.py --type texture.'''
    qpad = padded_levels(b2, b3, b4, window_size, max_value)
    H, W = b2.shape
    r, c = np.indices((H, W))
    return glcm_features(qpad, r.ravel(), c.ravel(), window_size, max_value).reshape(H, W, 6)


def verify_against_skimage(b2, b3, b4, n_pixels=300, seed=0, window_size=WINDOW_SIZE, max_value=MAX_VALUE):
    '''Max abs difference vs. the original per-pixel loop (skimage graycomatrix/graycoprops).'''
    try:
        from skimage.feature import graycomatrix, graycoprops
    except ImportError:
        from skimage.feature import greycomatrix as graycomatrix, greycoprops as graycoprops
    rng = np.random.default_rng(seed)
    H, W = b2.shape
    rows = rng.integers(0, H, n_pixels); cols = rng.integers(0, W, n_pixels)
    # border pixels too (reflect padding)
    rows[:4] = [0, 0, H - 1, H - 1]; cols[:4] = [0, W - 1, 0, W - 1]
    qpad = padded_levels(b2, b3, b4, window_size, max_value)
    fast = glcm_features(qpad, rows, cols, window_size, max_value)
    h = (window_size - 1) // 2
    ref = np.zeros_like(fast)
    for k, (r, c) in enumerate(zip(rows, cols)):
        win = qpad[r:r + window_size, c:c + window_size]       # == temp_gray[row-h:row+h+1, col-h:col+h+1]
        m = graycomatrix(win, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=max_value + 1,
                         normed=True, symmetric=True)
        m = m.mean(3)[:, :, :, np.newaxis]
        ref[k] = [graycoprops(m, p).item() for p in ('contrast', 'dissimilarity', 'homogeneity',
                                                    'energy', 'correlation', 'ASM')]
    return float(np.nanmax(np.abs(fast - ref))), int(n_pixels)
