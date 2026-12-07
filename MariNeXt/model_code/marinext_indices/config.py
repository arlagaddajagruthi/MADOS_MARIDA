"""
Configuration of the 19-channel MariNeXt pipeline (11 Sentinel-2 bands + 8 spectral indices).

All defaults reproduce the original MariNeXt training recipe in ../marinext/train.py
(80 epochs, batch 5, Adam lr 2e-4, MultiStepLR [45, 65], weighted CE with c = 1.03,
VSCP augmentation, EMA decay 0.999, random flips / 90-degree rotations) and the original
evaluation protocol in ../marinext/evaluation.py (8x test-time augmentation, majority vote).
"""
import numpy as np

# ---------------------------------------------------------------- bands (wavelength order)
BANDS = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']
WAVELENGTHS_NM = [442, 492, 559, 665, 704, 739, 780, 833, 864, 1610, 2186]
NATIVE_RES_M = [60, 10, 10, 10, 20, 20, 20, 10, 20, 20, 20]
B = {b: i for i, b in enumerate(BANDS)}

# band statistics from ../utils/dataset.py (original MariNeXt normalisation, reflectance units)
BANDS_MEAN = np.array([0.0582676, 0.05223386, 0.04381474, 0.0357083, 0.03412902, 0.03680401,
                       0.03999107, 0.03566642, 0.03965081, 0.0267993, 0.01978944], np.float32)
BANDS_STD = np.array([0.03240627, 0.03432253, 0.0354812, 0.0375769, 0.03785412, 0.04992323,
                      0.05884482, 0.05545856, 0.06423746, 0.04211187, 0.03019115], np.float32)

# ---------------------------------------------------------------- spectral indices (MARIDA set)
INDICES = ['NDVI', 'FAI', 'FDI', 'SI', 'NDWI', 'NRD', 'NDMI', 'BSI']
INDEX_FORMULAS = {
    'NDVI': ('Normalized Difference Vegetation Index', '(B8 - B4) / (B8 + B4)', 'Tucker (1979)'),
    'FAI': ('Floating Algae Index', 'B8 - [B4 + (B11 - B4) * (833 - 665) / (1610 - 665)]', 'Hu (2009)'),
    'FDI': ('Floating Debris Index', 'B8 - [B6 + (B11 - B6) * (833 - 665) / (1610 - 665) * 10]', 'Biermann et al. (2020)'),
    'SI': ('Shadow Index', '((1 - B2) * (1 - B3) * (1 - B4)) ^ (1/3)', 'Rikimaru et al. (2002)'),
    'NDWI': ('Normalized Difference Water Index', '(B3 - B8) / (B3 + B8)', 'McFeeters (1996)'),
    'NRD': ('Normalized Difference Red-Edge (NDRE)', '(B8 - B5) / (B8 + B5)', 'Barnes et al. (2000)'),
    'NDMI': ('Normalized Difference Moisture Index', '(B8 - B11) / (B8 + B11)', 'Gao (1996)'),
    'BSI': ('Bare Soil Index', '((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))', 'Rikimaru et al. (2002)'),
}
NORMALIZED_DIFFERENCE = ['NDVI', 'NDWI', 'NRD', 'NDMI', 'BSI']   # clipped to [-1, 1]
Z_CLIP = 10.0                                                     # standardised features clipped to +-10

FEATURE_SETS = {
    'bands11': BANDS,
    'bands11_indices8': BANDS + INDICES,
}

# ---------------------------------------------------------------- classes
CLASSES = ['Marine Debris', 'Dense Sargassum', 'Sparse Floating Algae', 'Natural Organic Material',
           'Ship', 'Oil Spill', 'Marine Water', 'Sediment-Laden Water', 'Foam', 'Turbid Water',
           'Shallow Water', 'Waves & Wakes', 'Oil Platform', 'Jellyfish', 'Sea snot']
CLASS_ABBR = ['MD', 'DenS', 'SpFA', 'NatM', 'Ship', 'Oil', 'MWater', 'SLWater', 'Foam', 'TWater',
              'SWater', 'Waves', 'OilPlat', 'Jellyfish', 'Sea snot']
NUM_CLASSES = 15
# pixel-level class distribution used for the loss weights (../utils/dataset.py)
CLASS_DISTR = np.array([0.00336, 0.00241, 0.00336, 0.00142, 0.00775, 0.18452, 0.34775, 0.20638,
                        0.00062, 0.1169, 0.09188, 0.01309, 0.00917, 0.00176, 0.00963], np.float32)

# ---------------------------------------------------------------- training recipe (original defaults)
TRAIN = dict(epochs=80, batch=5, lr=2e-4, weight_decay=0.0, lr_steps=[45, 65], lr_gamma=0.1,
             weight_param=1.03, label_smoothing=0.0, vscp=True, ema=True, ema_decay=0.999,
             clip_grad=None, eval_every=1, selection_metric='macro_f1')
RUN_SEEDS = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}        # run k uses seed k-1 (run 1 = original seed 0)
PATCH = 240
