# -*- coding: utf-8 -*-
'''
classes.py - the team's consolidated MARIDA classes. Values copied from
Random Forest/MARIDA/consolidated_classes/configuration/config.py (identical in MariNeXt's config.py);
prepare_data.py checks them against both files and against the pixel counts of both experiments.
'''
import numpy as np

ORIGINAL_CLASSES = {1: 'Marine Debris', 2: 'Dense Sargassum', 3: 'Sparse Sargassum',
                    4: 'Natural Organic Material', 5: 'Ship', 6: 'Clouds', 7: 'Marine Water',
                    8: 'Sediment-Laden Water', 9: 'Foam', 10: 'Turbid Water', 11: 'Shallow Water',
                    12: 'Waves', 13: 'Cloud Shadows', 14: 'Wakes', 15: 'Mixed Water'}

IGNORE_ID = 0                        # unlabelled pixels and Clouds
IGNORE_NAME = 'Ignored'
CONSOLIDATED_CLASSES = {1: 'Marine Debris', 2: 'Algae', 3: 'Water',
                        4: 'Sediment-Laden Water', 5: 'Non-Pollutants'}
CLASS_IDS = sorted(CONSOLIDATED_CLASSES)
CLASS_NAMES = [CONSOLIDATED_CLASSES[i] for i in CLASS_IDS]
NUM_CLASSES = len(CLASS_IDS)

# original id -> consolidated id
MAPPING = {1: 1,                     # Marine Debris
           2: 2, 3: 2,               # Dense / Sparse Sargassum -> Algae
           7: 3, 10: 3, 11: 3, 15: 3, 9: 3, 12: 3, 14: 3, 13: 3,   # water family -> Water
           8: 4,                     # Sediment-Laden Water
           4: 5, 5: 5,               # Natural Organic Material, Ship -> Non-Pollutants
           6: 0}                     # Clouds -> Ignored

# lookup table: original label 0..15 -> consolidated id (0 = unlabelled stays 0 = ignored)
LUT = np.zeros(len(ORIGINAL_CLASSES) + 1, dtype=np.int64)
for _o, _c in MAPPING.items():
    LUT[_o] = _c


def map_labels(cl):
    '''Original _cl raster (0..15) -> consolidated ids (0..5). Unknown ids raise.'''
    cl = np.asarray(cl).astype(np.int64)
    if cl.min() < 0 or cl.max() > len(ORIGINAL_CLASSES):
        raise ValueError(f'unknown original label ids: {np.unique(cl)}')
    return LUT[cl]
