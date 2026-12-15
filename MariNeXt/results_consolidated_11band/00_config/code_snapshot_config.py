"""
Configuration of the consolidated-class MariNeXt on MADOS with the 11 Sentinel-2 bands as the only input (no
spectral indices) - i.e. the original MariNeXt input, trained and evaluated on the 6 consolidated classes.

Self-contained: the values are copied from
  ../marinext_indices/config.py       bands, band mean/std (= ../utils/dataset.py), training recipe, run seeds
  ../marinext_consolidated/config.py  6 consolidated classes and the 15 -> 6 mapping
                                      (= Random Forest/MADOS/consolidated_classes/configuration/config.py)
Nothing is imported from those folders.
"""
import numpy as np

DATASET = 'MADOS'
PATCH = 240

# ---------------------------------------------------------------- input: the 11 bands (wavelength order)
BANDS = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']
WAVELENGTHS_NM = [442, 492, 559, 665, 704, 739, 780, 833, 864, 1610, 2186]
NATIVE_RES_M = [60, 10, 10, 10, 20, 20, 20, 10, 20, 20, 20]
FEATURES = list(BANDS)
IN_CHANS = len(FEATURES)

# original MariNeXt normalisation (../utils/dataset.py): (reflectance - mean) / std, NaN -> band mean
BANDS_MEAN = np.array([0.0582676, 0.05223386, 0.04381474, 0.0357083, 0.03412902, 0.03680401,
                       0.03999107, 0.03566642, 0.03965081, 0.0267993, 0.01978944], np.float32)
BANDS_STD = np.array([0.03240627, 0.03432253, 0.0354812, 0.0375769, 0.03785412, 0.04992323,
                      0.05884482, 0.05545856, 0.06423746, 0.04211187, 0.03019115], np.float32)

# ---------------------------------------------------------------- original MADOS classes (label files: 1..15, 0 = unannotated)
ORIGINAL_CLASSES = {1: 'Marine Debris', 2: 'Dense Sargassum', 3: 'Sparse Floating Algae', 4: 'Natural Organic Material',
                    5: 'Ship', 6: 'Oil Spill', 7: 'Marine Water', 8: 'Sediment-Laden Water', 9: 'Foam', 10: 'Turbid Water',
                    11: 'Shallow Water', 12: 'Waves & Wakes', 13: 'Oil Platform', 14: 'Jellyfish', 15: 'Sea snot'}
# original MariNeXt pixel distribution (../utils/dataset.py class_distr), in the order above
ORIGINAL_CLASS_DISTR = np.array([0.00336, 0.00241, 0.00336, 0.00142, 0.00775, 0.18452, 0.34775, 0.20638,
                                 0.00062, 0.1169, 0.09188, 0.01309, 0.00917, 0.00176, 0.00963], np.float32)

IGNORE_ID = 0             # only unlabelled pixels; no MADOS class is ignored
IGNORE_NAME = 'Ignored'

# ---------------------------------------------------------------- consolidated classes (as the Random Forest experiment)
CONSOLIDATED_CLASSES = {1: 'Marine Debris', 2: 'Oil Spill', 3: 'Algae', 4: 'Water',
                        5: 'Sediment-Laden Water', 6: 'Non-Pollutants'}

# original id -> consolidated id
MAPPING = {1: 1,                              # Marine Debris
           6: 2,                              # Oil Spill
           2: 3, 3: 3,                        # Dense Sargassum, Sparse Floating Algae -> Algae
           7: 4, 10: 4, 11: 4, 9: 4, 12: 4,   # Marine/Turbid/Shallow Water, Foam, Waves & Wakes -> Water
           8: 5,                              # Sediment-Laden Water
           4: 6, 5: 6, 13: 6, 14: 6, 15: 6}   # NatM, Ship, Oil Platform, Jellyfish, Sea snot -> Non-Pollutants

# ---------------------------------------------------------------- what the model uses (output index 0..5, -1 = unannotated)
CLASSES = [CONSOLIDATED_CLASSES[i] for i in sorted(CONSOLIDATED_CLASSES)]
CLASS_ABBR = ['MD', 'Oil', 'Algae', 'Water', 'SLWater', 'NonPoll']
NUM_CLASSES = len(CLASSES)

# loss weights 1 / ln(1.03 + p): the original distribution summed over the members of each consolidated class
CLASS_DISTR = np.array([sum(ORIGINAL_CLASS_DISTR[o - 1] for o, t in MAPPING.items() if t == c)
                        for c in sorted(CONSOLIDATED_CLASSES)], np.float32)

# 15 -> 6 lookup on 0-based indices
INDEX_MAP_15_TO_6 = np.array([MAPPING[o + 1] - 1 for o in range(len(ORIGINAL_CLASSES))], np.int64)


def collapse_cm(cm15):
    """15 x 15 confusion matrix (rows = GT, columns = prediction) -> 6 x 6, by summing the merged classes."""
    M = np.zeros((len(ORIGINAL_CLASSES), NUM_CLASSES), np.int64)
    M[np.arange(len(ORIGINAL_CLASSES)), INDEX_MAP_15_TO_6] = 1
    return M.T @ np.asarray(cm15, np.int64) @ M


# class colours (index 0 = unannotated)
CLASS_COLORS = ['#ffffff', '#7f7f7f', '#000000', '#2e8b57', '#1e90ff', '#ff8c00', '#8b4513']

# ---------------------------------------------------------------- training recipe (original ../marinext/train.py defaults)
TRAIN = dict(epochs=80, batch=5, lr=2e-4, weight_decay=0.0, lr_steps=[45, 65], lr_gamma=0.1,
             weight_param=1.03, label_smoothing=0.0, vscp=True, ema=True, ema_decay=0.999,
             clip_grad=None, eval_every=1, selection_metric='macro_f1')
RUN_SEEDS = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}        # run k uses seed k-1 (run 1 = original seed 0)
