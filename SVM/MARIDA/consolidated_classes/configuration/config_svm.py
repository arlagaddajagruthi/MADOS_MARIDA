# -*- coding: utf-8 -*-
'''
SVM settings for the consolidated-class experiment of one dataset.

Folder layout (this file: SVM/<DATASET>/consolidated_classes/configuration/config_svm.py):
  SVM/<DATASET>/consolidated_classes/              SVM code + results_consolidated/
  Random Forest/<DATASET>/consolidated_classes/    read only: class mapping, 25-feature table, shared helpers,
                                                   RF results and maps (for the comparison)
  LightGBM/<DATASET>/consolidated_classes/         read only: LightGBM results and maps (for the comparison)
The dataset name is taken from the folder name, so the MARIDA and MADOS copies of this file are identical.
'''
import os
from os.path import dirname as up

SVM_CC = up(up(os.path.abspath(__file__)))                  # SVM/<DATASET>/consolidated_classes
DATASET = os.path.basename(up(SVM_CC))                        # MARIDA or MADOS
REPO_ROOT = up(up(up(SVM_CC)))                                # MADOS_MARIDA
RF_CC = os.path.join(REPO_ROOT, 'Random Forest', DATASET, 'consolidated_classes')
LGBM_CC = os.path.join(REPO_ROOT, 'LightGBM', DATASET, 'consolidated_classes')
RESULTS = os.path.join(SVM_CC, 'results_consolidated')
SUBDIRS = ['models', 'metrics', 'confusion_matrices', 'feature_importance', 'top_k_results',
           'comparison', 'predictions', 'logs']

SEED = 0
KERNEL = 'rbf'
TRAIN_PER_CLASS = 3000        # class-stratified training sample (all pixels of smaller classes)
TUNE_VAL_PER_CLASS = 3000     # class-stratified validation sample used to choose C and gamma
GRID_C = [1, 10, 100]
GRID_GAMMA = [0.01, 0.04, 0.16]   # 0.04 = sklearn 'scale' for 25 standardised features
PERM_REPEATS = 3
PREDICT_CHUNK = 20000
