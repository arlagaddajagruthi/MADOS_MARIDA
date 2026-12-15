"""
Configuration of the 19-channel MariNeXt on MARIDA, 5 consolidated classes (the mapping of Random Forest/MARIDA/consolidated_classes/configuration/config.py; Clouds are ignored).
Input: 19 features = the 11 Sentinel-2 bands + 8 spectral indices, the same features, formulas and normalisation rule
as the MADOS 19-channel model in ../marinext_indices (bands: (x - mean) / std; indices: (x - mean) / std, clipped to
+-10; mean / std of the MARIDA training split).
Everything experiment-specific is in this file; the other class scheme is the folder ../marinext_marida_19ch (11 classes), the 11-band versions
are ../marinext_marida and ../marinext_marida_consolidated.

Self-contained: nothing is imported from other folders.
"""
import os
import numpy as np

EXPERIMENT = 'MariNeXt 19ch on MARIDA, 5 consolidated classes'
DATASET = 'MARIDA'
_HERE = os.path.dirname(os.path.abspath(__file__))
_MARINEXT = os.path.dirname(os.path.dirname(_HERE))                      # .../MariNeXt
_REPO = os.path.dirname(_MARINEXT)

DATA_ROOT = 'C:/PROJECT/marine_pollution_detection/MARIDA'               # patches/ + splits/ (read only)
RESULTS = os.path.join(_MARINEXT, 'results_marida_19ch_consolidated_5class')  # default output folder
# Random Forest reference (test confusion matrix, read only; rows = ground truth, columns = prediction)
RF_TEST_CM = os.path.join(_REPO, 'Random Forest', 'MARIDA', 'consolidated_classes', 'results_consolidated',
                          'confusion_matrices', 'test_confusion_matrix_counts.csv')
RF_LABEL = 'Random Forest (MARIDA, 5 consolidated classes)'

PATCH = 256

# other MariNeXt results on the same classes, compared in 99_comparison (read only; skipped if missing)
MARINEXT_REFERENCES = [('MariNeXt 11-band (same classes)', os.path.join(_MARINEXT, 'results_marida_consolidated_5class'))]

# ---------------------------------------------------------------- input: the 11 bands (wavelength order, as stored)
BANDS = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']
WAVELENGTHS_NM = [440, 490, 560, 665, 705, 740, 783, 842, 865, 1600, 2200]   # MARIDA utils/assets.py s2_mapping
FEATURES_BANDS = list(BANDS)
N_BANDS = len(BANDS)
B = {b: i for i, b in enumerate(BANDS)}

# ---------------------------------------------------------------- input: + 8 spectral indices (MARIDA set, as ../marinext_indices)
# formulas: spectral_indices.py (copy of ../marinext_indices/spectral_indices.py, the MADOS 19-channel model)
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
Z_CLIP = 10.0                                                     # standardised indices clipped to +-10 (bands are not)
# Index mean / std of the MARIDA training split (694 patches, all pixels, after NaN imputation; as stage 2 of
# ../marinext_indices/data_prep.py; verified by the labels stage)
INDEX_MEAN = np.array([-0.13732436, 0.00416057, 0.01933338, 0.95993922, 0.30634196, -0.06287222,
                       0.25033268, -0.29511271], np.float32)
INDEX_STD = np.array([0.21133094, 0.04649993, 0.04665114, 0.04773890, 0.26498998, 0.15571235,
                      0.18254481, 0.16101437], np.float32)

FEATURES = BANDS + INDICES
IN_CHANS = len(FEATURES)                                          # 19

# Band mean / std of the MARIDA training split (694 patches, all non-NaN pixels; verified by the labels stage).
# The mean equals the MARIDA bands_mean used by the Random Forest code.
BANDS_MEAN = np.array([0.0519758, 0.04783983, 0.04056802, 0.03163571, 0.02972607, 0.03457442,
                       0.0387505, 0.03436438, 0.03921132, 0.02358124, 0.01588815], np.float32)
BANDS_STD = np.array([0.04725894, 0.0474381, 0.0469904, 0.04967379, 0.04946785, 0.06458355,
                      0.07594911, 0.07120246, 0.08251054, 0.0511147, 0.03524418], np.float32)

FEATURE_MEAN = np.concatenate([BANDS_MEAN, INDEX_MEAN]).astype(np.float32)
FEATURE_STD = np.concatenate([BANDS_STD, INDEX_STD]).astype(np.float32)

# ---------------------------------------------------------------- original MARIDA classes (_cl.tif: 1..15, 0 = unlabelled)
ORIGINAL_CLASSES = {1: 'Marine Debris', 2: 'Dense Sargassum', 3: 'Sparse Sargassum', 4: 'Natural Organic Material',
                    5: 'Ship', 6: 'Clouds', 7: 'Marine Water', 8: 'Sediment-Laden Water', 9: 'Foam', 10: 'Turbid Water',
                    11: 'Shallow Water', 12: 'Waves', 13: 'Cloud Shadows', 14: 'Wakes', 15: 'Mixed Water'}
# labelled pixels per original class in the training split (ids 1..15; checked by the labels stage)
TRAIN_PIXELS_ORIGINAL = np.array([1943, 870, 1091, 723, 3289, 65295, 86877, 154335, 469, 86820,
                                  13852, 2975, 5675, 4974, 224], np.int64)

IGNORE_ID = 0             # target id 0 = not used for training / evaluation (besides the unlabelled pixels)
IGNORE_NAME = 'Ignored'

# ---------------------------------------------------------------- classes of this experiment (as the Random Forest)
TARGET_CLASSES = {1: 'Marine Debris', 2: 'Algae', 3: 'Water', 4: 'Sediment-Laden Water', 5: 'Non-Pollutants'}
# original id -> target id (0 = ignored)
MAPPING = {1: 1,                                                   # Marine Debris
           2: 2, 3: 2,                                             # Dense / Sparse Sargassum -> Algae
           7: 3, 10: 3, 11: 3, 15: 3, 9: 3, 12: 3, 14: 3, 13: 3,   # water family -> Water
           8: 4,                                                   # Sediment-Laden Water
           4: 5, 5: 5,                                             # Natural Organic Material, Ship -> Non-Pollutants
           6: 0}                                                   # Clouds -> Ignored

CLASSES = [TARGET_CLASSES[i] for i in sorted(TARGET_CLASSES)]
CLASS_ABBR = ['MD', 'Algae', 'Water', 'SLWater', 'NonPoll']
NUM_CLASSES = len(CLASSES)
# class colours (index 0 = unannotated / ignored)
CLASS_COLORS = ['#ffffff', '#ff0000', '#2e8b57', '#000080', '#ffd700', '#ffa500']

# ---------------------------------------------------------------- derived (do not edit)
# pixel distribution of the target classes in the training split -> loss weights 1 / ln(1.03 + p) (MariNeXt rule)
_cnt = np.array([sum(TRAIN_PIXELS_ORIGINAL[o - 1] for o, t in MAPPING.items() if t == c) for c in sorted(TARGET_CLASSES)], np.float64)
CLASS_DISTR = (_cnt / _cnt.sum()).astype(np.float32)
# lookup: original id 0..15 -> model index 0..K-1, or -1 (unlabelled / ignored)
LUT = np.full(len(ORIGINAL_CLASSES) + 1, -1, np.int8)
for _o, _t in MAPPING.items():
    LUT[_o] = _t - 1 if _t != IGNORE_ID else -1

# ---------------------------------------------------------------- training recipe (original ../marinext/train.py defaults)
TRAIN = dict(epochs=80, batch=5, lr=2e-4, weight_decay=0.0, lr_steps=[45, 65], lr_gamma=0.1,
             weight_param=1.03, label_smoothing=0.0, vscp=True, ema=True, ema_decay=0.999,
             clip_grad=None, eval_every=1, selection_metric='macro_f1', snapshot_epochs=[45])
RUN_SEEDS = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}        # run k uses seed k-1
NUM_WORKERS = 0           # data are in memory; Windows DataLoader workers would each copy them
