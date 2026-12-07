# -*- coding: utf-8 -*-
"""
Created on Mon Jun  7 14:44:24 2021

@author: gkako
"""
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Useful only for producing predicted masks (fill nan values) - MADOS band means (official utils/dataset.py)
bands_mean = np.array([0.0582676,  0.05223386, 0.04381474, 0.0357083,  0.03412902, 0.03680401,
 0.03999107, 0.03566642, 0.03965081, 0.0267993,  0.01978944]).astype('float32')

# Random Forest Initialization
random_forest=RandomForestClassifier(n_estimators = 125, 
                                     criterion='gini', 
                                     max_depth=20,
                                     min_samples_leaf=1, 
                                     min_impurity_decrease=0,
                                     oob_score=True, 
                                     class_weight='balanced_subsample',
                                     random_state=5,
                                     n_jobs=-1)

rf_classifier = Pipeline(steps=[('scaler', StandardScaler()), ('rf', random_forest)], verbose = True)