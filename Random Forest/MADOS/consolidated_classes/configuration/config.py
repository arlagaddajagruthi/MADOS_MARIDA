# -*- coding: utf-8 -*-
'''
Configuration of the consolidated-class Random Forest experiment on MADOS (6 classes).
Everything dataset-specific is here; the scripts in consolidated_classes/ read it.
'''
import os
from os.path import dirname as up

CC_ROOT = up(up(os.path.abspath(__file__)))          # Random Forest/MADOS/consolidated_classes
RF_ROOT = up(CC_ROOT)                                 # Random Forest/MADOS (existing implementation, read only)
REPO_ROOT = up(up(RF_ROOT))                           # MADOS_MARIDA

DATASET = 'MADOS'
# Dataset folder (only read). Override with the environment variable MADOS_PATH.
DATA_PATH = os.environ.get('MADOS_PATH', os.path.join(REPO_ROOT, 'MADOS'))
RESULTS = os.path.join(CC_ROOT, 'results_consolidated')

# Original MADOS classes (utils/assets.py mados_cat_mapping of the existing implementation)
ORIGINAL_CLASSES = {1: 'Marine Debris', 2: 'Dense Sargassum', 3: 'Sparse Floating Algae',
                    4: 'Natural Organic Material', 5: 'Ship', 6: 'Oil Spill', 7: 'Marine Water',
                    8: 'Sediment-Laden Water', 9: 'Foam', 10: 'Turbid Water', 11: 'Shallow Water',
                    12: 'Waves & Wakes', 13: 'Oil Platform', 14: 'Jellyfish', 15: 'Sea snot'}

IGNORE_ID = 0             # only unlabelled pixels; no MADOS class is ignored
IGNORE_NAME = 'Ignored'

CONSOLIDATED_CLASSES = {1: 'Marine Debris', 2: 'Oil Spill', 3: 'Algae', 4: 'Water',
                        5: 'Sediment-Laden Water', 6: 'Non-Pollutants'}

# original id -> consolidated id
MAPPING = {1: 1,                              # Marine Debris
           6: 2,                              # Oil Spill
           2: 3, 3: 3,                        # Dense Sargassum, Sparse Floating Algae -> Algae
           7: 4, 10: 4, 11: 4, 9: 4, 12: 4,   # Marine/Turbid/Shallow Water, Foam, Waves & Wakes -> Water
           8: 5,                              # Sediment-Laden Water
           4: 6, 5: 6, 13: 6, 14: 6, 15: 6}   # NatM, Ship, Oil Platform, Jellyfish, Sea snot -> Non-Pollutants

# MADOS band means used to fill NaN band values (existing MADOS random_forest.py, bands_mean)
BANDS_MEAN = [0.0582676, 0.05223386, 0.04381474, 0.0357083, 0.03412902, 0.03680401,
              0.03999107, 0.03566642, 0.03965081, 0.0267993, 0.01978944]

FEATURES = ['nm440', 'nm490', 'nm560', 'nm665', 'nm705', 'nm740', 'nm783', 'nm842',
            'nm865', 'nm1600', 'nm2200', 'NDVI', 'FAI', 'FDI', 'SI', 'NDWI', 'NRD',
            'NDMI', 'BSI', 'CON', 'DIS', 'HOMO', 'ENER', 'COR', 'ASM']

SEED = 0
K_LIST = [5, 10, 15, 20]
PERM_PER_CLASS = 2000
PERM_REPEATS = 5
N_PREVIEW_MAPS = 12
