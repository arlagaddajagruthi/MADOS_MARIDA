# -*- coding: utf-8 -*-
'''
LightGBM settings for the consolidated-class experiment of one dataset.

Folder layout (this file: LightGBM/<DATASET>/consolidated_classes/configuration/config_lightgbm.py):
  LightGBM/<DATASET>/consolidated_classes/                 LightGBM code + results_consolidated/
  Random Forest/<DATASET>/consolidated_classes/            read only: class mapping, 25-feature table,
                                                           shared helpers and the RF results it is compared with
The dataset name is taken from the folder name, so the MARIDA and MADOS copies of this file are identical.
'''
import os
from os.path import dirname as up

LGBM_CC = up(up(os.path.abspath(__file__)))                 # LightGBM/<DATASET>/consolidated_classes
DATASET = os.path.basename(up(LGBM_CC))                      # MARIDA or MADOS
REPO_ROOT = up(up(up(LGBM_CC)))                              # MADOS_MARIDA
RF_CC = os.path.join(REPO_ROOT, 'Random Forest', DATASET, 'consolidated_classes')
RESULTS = os.path.join(LGBM_CC, 'results_consolidated')
SUBDIRS = ['models', 'metrics', 'confusion_matrices', 'feature_importance', 'top_k_results',
           'comparison_with_rf', 'predictions', 'logs']

# Model
PARAMS = dict(objective='multiclass', learning_rate=0.05, num_leaves=63, min_data_in_leaf=40,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255,
              seed=0, deterministic=True, force_row_wise=True, verbose=-1)
MAX_ROUNDS = 1500
EARLY_STOP = 100                       # rounds without a gain in validation macro F1
WEIGHTINGS = ['balanced', 'sqrt']      # class-weighting rules compared on validation
