"""
Configuration of the consolidated-class MariNeXt experiment on MADOS (6 classes).

Everything of the 19-channel pipeline (../marinext_indices/config.py: bands, spectral indices, normalisation,
training recipe, run seeds) is re-exported unchanged; only the class definition is replaced:

  15 original MADOS classes  ->  6 consolidated classes
  (same mapping as Random Forest/MADOS/consolidated_classes/configuration/config.py)

The scripts of ../marinext_indices (engine, metrics, model) do `from config import ...`; because this folder is first
on sys.path when marinext_consolidated/run_pipeline.py runs, they read the 6-class definition below.
"""
import os
import importlib.util
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
INDICES_DIR = os.path.join(os.path.dirname(_HERE), 'marinext_indices')     # 19-channel pipeline (only read)

_spec = importlib.util.spec_from_file_location('marinext_indices_config', os.path.join(INDICES_DIR, 'config.py'))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
globals().update({k: v for k, v in vars(_base).items() if not k.startswith('_')})

DATASET = 'MADOS'

# ---------------------------------------------------------------- original classes (ids 1..15 = label files)
ORIGINAL_CLASSES = {i + 1: n for i, n in enumerate(_base.CLASSES)}
ORIGINAL_CLASS_ABBR = list(_base.CLASS_ABBR)
ORIGINAL_CLASS_DISTR = np.asarray(_base.CLASS_DISTR, np.float32)
# the same ids/names as the Random Forest consolidated experiment (utils/assets.py mados_cat_mapping)
assert ORIGINAL_CLASSES == {1: 'Marine Debris', 2: 'Dense Sargassum', 3: 'Sparse Floating Algae',
                            4: 'Natural Organic Material', 5: 'Ship', 6: 'Oil Spill', 7: 'Marine Water',
                            8: 'Sediment-Laden Water', 9: 'Foam', 10: 'Turbid Water', 11: 'Shallow Water',
                            12: 'Waves & Wakes', 13: 'Oil Platform', 14: 'Jellyfish', 15: 'Sea snot'}

IGNORE_ID = 0             # only unlabelled pixels; no MADOS class is ignored
IGNORE_NAME = 'Ignored'

# ---------------------------------------------------------------- consolidated classes (copied from the RF experiment)
CONSOLIDATED_CLASSES = {1: 'Marine Debris', 2: 'Oil Spill', 3: 'Algae', 4: 'Water',
                        5: 'Sediment-Laden Water', 6: 'Non-Pollutants'}

# original id -> consolidated id
MAPPING = {1: 1,                              # Marine Debris
           6: 2,                              # Oil Spill
           2: 3, 3: 3,                        # Dense Sargassum, Sparse Floating Algae -> Algae
           7: 4, 10: 4, 11: 4, 9: 4, 12: 4,   # Marine/Turbid/Shallow Water, Foam, Waves & Wakes -> Water
           8: 5,                              # Sediment-Laden Water
           4: 6, 5: 6, 13: 6, 14: 6, 15: 6}   # NatM, Ship, Oil Platform, Jellyfish, Sea snot -> Non-Pollutants

# ---------------------------------------------------------------- what the engine uses (model output index 0..5)
CLASSES = [CONSOLIDATED_CLASSES[i] for i in sorted(CONSOLIDATED_CLASSES)]
CLASS_ABBR = ['MD', 'Oil', 'Algae', 'Water', 'SLWater', 'NonPoll']
NUM_CLASSES = len(CLASSES)

# Pixel-level class distribution for the loss weights 1 / ln(1.03 + p): the original MariNeXt distribution
# (../utils/dataset.py) summed over the members of each consolidated class, so the weighting rule is unchanged.
CLASS_DISTR = np.array([sum(ORIGINAL_CLASS_DISTR[o - 1] for o, t in MAPPING.items() if t == c)
                        for c in sorted(CONSOLIDATED_CLASSES)], np.float32)

# 15 -> 6 lookup on 0-based model indices (-1 = unannotated stays -1)
INDEX_MAP_15_TO_6 = np.array([MAPPING[o + 1] - 1 for o in range(len(ORIGINAL_CLASSES))], np.int64)


def collapse_cm(cm15):
    """15 x 15 confusion matrix (rows = GT, columns = prediction) -> 6 x 6, by summing the merged classes."""
    M = np.zeros((len(ORIGINAL_CLASSES), NUM_CLASSES), np.int64)
    M[np.arange(len(ORIGINAL_CLASSES)), INDEX_MAP_15_TO_6] = 1
    return M.T @ np.asarray(cm15, np.int64) @ M


# class colours (index 0 = unannotated), taken from the MADOS colours of a representative member class
CLASS_COLORS = ['#ffffff', '#7f7f7f', '#000000', '#2e8b57', '#1e90ff', '#ff8c00', '#8b4513']
