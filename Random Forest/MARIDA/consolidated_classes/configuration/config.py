# -*- coding: utf-8 -*-
'''
Configuration of the consolidated-class Random Forest experiment on MARIDA (5 classes).
Everything dataset-specific is here; the scripts in consolidated_classes/ read it.
'''
import os
from os.path import dirname as up

CC_ROOT = up(up(os.path.abspath(__file__)))          # Random Forest/MARIDA/consolidated_classes
RF_ROOT = up(CC_ROOT)                                 # Random Forest/MARIDA (existing implementation, read only)
REPO_ROOT = up(up(RF_ROOT))                           # MADOS_MARIDA

DATASET = 'MARIDA'
# Dataset folder (only read). Override with the environment variable MARIDA_PATH.
DATA_PATH = os.environ.get('MARIDA_PATH', os.path.join(REPO_ROOT, 'MARIDA'))
RESULTS = os.path.join(CC_ROOT, 'results_consolidated')

# Original MARIDA classes (utils/assets.py cat_mapping of the existing implementation)
ORIGINAL_CLASSES = {1: 'Marine Debris', 2: 'Dense Sargassum', 3: 'Sparse Sargassum',
                    4: 'Natural Organic Material', 5: 'Ship', 6: 'Clouds', 7: 'Marine Water',
                    8: 'Sediment-Laden Water', 9: 'Foam', 10: 'Turbid Water', 11: 'Shallow Water',
                    12: 'Waves', 13: 'Cloud Shadows', 14: 'Wakes', 15: 'Mixed Water'}

IGNORE_ID = 0
IGNORE_NAME = 'Ignored'

# Consolidated classes that are trained and evaluated (label 0 = ignored)
CONSOLIDATED_CLASSES = {1: 'Marine Debris', 2: 'Algae', 3: 'Water',
                        4: 'Sediment-Laden Water', 5: 'Non-Pollutants'}

# original id -> consolidated id
MAPPING = {1: 1,                     # Marine Debris
           2: 2, 3: 2,               # Dense / Sparse Sargassum -> Algae
           7: 3, 10: 3, 11: 3, 15: 3, 9: 3, 12: 3, 14: 3, 13: 3,   # water family -> Water
           8: 4,                     # Sediment-Laden Water
           4: 5, 5: 5,               # Natural Organic Material, Ship -> Non-Pollutants
           6: 0}                     # Clouds -> Ignored

# Band means used to fill NaN band values (existing MARIDA random_forest.py, bands_mean)
BANDS_MEAN = [0.05197577, 0.04783991, 0.04056812, 0.03163572, 0.02972606, 0.03457443,
              0.03875053, 0.03436435, 0.0392113, 0.02358126, 0.01588816]

# The existing 25-feature order (utils/assets.py rf_features)
FEATURES = ['nm440', 'nm490', 'nm560', 'nm665', 'nm705', 'nm740', 'nm783', 'nm842',
            'nm865', 'nm1600', 'nm2200', 'NDVI', 'FAI', 'FDI', 'SI', 'NDWI', 'NRD',
            'NDMI', 'BSI', 'CON', 'DIS', 'HOMO', 'ENER', 'COR', 'ASM']

SEED = 0                  # numpy / sampling seed (the RF itself keeps random_state=5 of the existing code)
K_LIST = [5, 10, 15, 20]  # Top-K configurations (+ the full 25-feature baseline)
PERM_PER_CLASS = 2000     # validation pixels per class for permutation importance
PERM_REPEATS = 5
N_PREVIEW_MAPS = 12       # PNG previews (GeoTIFF maps are written for every test patch)
