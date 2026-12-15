"""
Configuration of MariNeXt on MARIDA, 5 consolidated classes (the same mapping as the Random Forest experiment in
Random Forest/MARIDA/consolidated_classes/configuration/config.py; Clouds are ignored). Input: the 11 Sentinel-2 bands.
Everything experiment-specific is in this file; the 11-class variant is the folder ../marinext_marida (same code, its
own config.py).

Self-contained: nothing is imported from other folders.
"""
import os
import numpy as np

EXPERIMENT = 'MariNeXt on MARIDA, 5 consolidated classes'
DATASET = 'MARIDA'
_HERE = os.path.dirname(os.path.abspath(__file__))
_MARINEXT = os.path.dirname(os.path.dirname(_HERE))                      # .../MariNeXt
_REPO = os.path.dirname(_MARINEXT)

DATA_ROOT = 'C:/PROJECT/marine_pollution_detection/MARIDA'               # patches/ + splits/ (read only)
RESULTS = os.path.join(_MARINEXT, 'results_marida_consolidated_5class')  # default output folder
# Random Forest reference (test confusion matrix, read only; rows = ground truth, columns = prediction)
RF_TEST_CM = os.path.join(_REPO, 'Random Forest', 'MARIDA', 'consolidated_classes', 'results_consolidated',
                          'confusion_matrices', 'test_confusion_matrix_counts.csv')
RF_LABEL = 'Random Forest (MARIDA, 5 consolidated classes)'

PATCH = 256

# ---------------------------------------------------------------- input: the 11 bands (wavelength order, as stored)
BANDS = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']
WAVELENGTHS_NM = [440, 490, 560, 665, 705, 740, 783, 842, 865, 1600, 2200]   # MARIDA utils/assets.py s2_mapping
FEATURES = list(BANDS)
IN_CHANS = len(FEATURES)

# Band mean / std of the MARIDA training split (694 patches, all non-NaN pixels; verified by the labels stage).
# The mean equals the MARIDA bands_mean used by the Random Forest code.
BANDS_MEAN = np.array([0.0519758, 0.04783983, 0.04056802, 0.03163571, 0.02972607, 0.03457442,
                       0.0387505, 0.03436438, 0.03921132, 0.02358124, 0.01588815], np.float32)
BANDS_STD = np.array([0.04725894, 0.0474381, 0.0469904, 0.04967379, 0.04946785, 0.06458355,
                      0.07594911, 0.07120246, 0.08251054, 0.0511147, 0.03524418], np.float32)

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
