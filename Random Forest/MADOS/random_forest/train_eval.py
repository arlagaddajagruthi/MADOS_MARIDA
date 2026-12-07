# -*- coding: utf-8 -*-
'''
Author: Ioannis Kakogeorgiou
Email: gkakogeorgiou@gmail.com
Python Version: 3.7.10
Description: train_eval.py includes the training and evaluation process for the
             pixel-level semantic segmentation with random forest.

MADOS version: same model, sample weighting and evaluation as the MARIDA RF. Differences:
  - pixels are matched across the feature tables by Scene, Crop, XCoords, YCoords
  - all 15 MADOS classes are kept (no aggregation into Marine Water), as in MariNeXt
  - predicted masks are written per crop as outputs/predicted_rf/Scene_<s>_L2R_rf_<crop>.tif
'''

import os
import ast
import sys
import time
import json
import random
import logging
import rasterio
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from joblib import dump
from os.path import dirname as up

sys.path.append(up(os.path.abspath(__file__)))
from random_forest import rf_classifier, bands_mean
from rf_metrics import run_evaluation

sys.path.append(os.path.join(up(up(os.path.abspath(__file__))), 'utils'))
from metrics import confusion_matrix
from assets import conf_mapping, rf_features, cat_mapping_vec, product_name

random.seed(0)
np.random.seed(0)

root_path = up(up(os.path.abspath(__file__)))
mados_path = 'C:/PROJECT/marine_pollution_detection/MADOS'
out_path = os.path.join(root_path, 'outputs')   # all generated files go here; dataset folder is read-only
KEYS = ['Scene', 'Crop', 'XCoords', 'YCoords']

os.makedirs(os.path.join(root_path, 'logs'), exist_ok=True)

logging.basicConfig(filename=os.path.join(root_path, 'logs','evaluation_rf.log'), filemode='a',level=logging.INFO, format='%(name)s - %(levelname)s - %(message)s')
logging.info('*'*10)


def load_tables(split):
    # Join spectral signatures, spectral indices and GLCM texture features of one split
    df = pd.read_hdf(os.path.join(out_path, 'dataset.h5'), split)
    df = df.merge(pd.read_hdf(os.path.join(out_path, 'dataset_si.h5'), split), on=KEYS, suffixes=('', '_si'))
    df = df.merge(pd.read_hdf(os.path.join(out_path, 'dataset_glcm.h5'), split), on=KEYS, suffixes=('', '_glcm'))
    return df


def main(options):

    # Load Spectral Signatures, Spectral Indices and GLCM texture features
    df_train = load_tables('train')
    df_val = load_tables('val')
    df_test = load_tables('test')

    # Calculate weights for each sample on Train/ Val splits based on Confidence Level
    df_train['Weight'] = 1/df_train['Confidence'].apply(lambda x: conf_mapping[x])

    # Optional aggregation of classes to Water Super class (empty by default for MADOS)
    for agg_class in options['agg_to_water']:
        df_train.loc[df_train['Class'] == agg_class, 'Class'] = 'Marine Water'
        df_val.loc[df_val['Class'] == agg_class, 'Class'] = 'Marine Water'
        df_test.loc[df_test['Class'] == agg_class, 'Class'] = 'Marine Water'

    # Keep selected features and transform to numpy array
    X_train = df_train[rf_features].values
    y_train = df_train['Class'].values
    weight_train = df_train['Weight'].values

    if options['eval_set'] == 'test':
        X_test = df_test[rf_features].values
        y_test = df_test['Class'].values

    elif options['eval_set'] == 'val':
        X_test = df_val[rf_features].values
        y_test = df_val['Class'].values

    else:
        raise AssertionError("eval_set must be 'val' or 'test'")

    print('Number of Input features: ', X_train.shape[1])
    print('Train: ',X_train.shape[0])
    print('Test: ',X_test.shape[0])

    logging.info('Number of Input features: ' + str(X_train.shape[1]))
    logging.info('Train: ' + str(X_train.shape[0]))
    logging.info('Test: ' + str(X_test.shape[0]))

    # Training
    print('Started training')
    logging.info('Started training')

    start_time = time.time()
    rf_classifier.fit(X_train, y_train, **dict(rf__sample_weight=weight_train))

    print("Training finished after %s seconds" % (time.time() - start_time))
    logging.info("Training finished after %s seconds" % (time.time() - start_time))

    cl_path = os.path.join(up(os.path.abspath(__file__)), 'rf_classifier.joblib')
    dump(rf_classifier, cl_path)
    print("Classifier is saved at: " +str(cl_path))
    logging.info("Classifier is saved at: " +str(cl_path))

    print('\t\t Random Forest Results on '+options['eval_set']+' Set')
    conf_mat = confusion_matrix(y_test, rf_classifier.predict(X_test), rf_classifier.classes_)
    logging.info("Confusion Matrix:  \n" + str(conf_mat.to_string()))
    print("Confusion Matrix:  \n" + str(conf_mat.to_string()))

    # Detailed metrics + plots -> metrics/ (same code as running random_forest/rf_metrics.py)
    if options['save_metrics']:
        split_data = {'val': (df_val[rf_features].values, df_val['Class'].values)}
        split_data[options['eval_set']] = (X_test, y_test)
        run_evaluation(rf_classifier, split_data, perm_split=options['eval_set'])
        logging.info("Metrics and plots saved in: " + os.path.join(root_path, 'metrics'))

    if options['predict_masks']:

        ROIs = np.genfromtxt(os.path.join(options['path'], 'splits', 'test_X.txt'),dtype='str')
        os.makedirs(options['gen_masks_path'], exist_ok=True)

        for roi in tqdm(ROIs):

            _, scene, crop = roi.split('_')                                  # Scene_<scene>_<crop>
            roi_file = os.path.join(out_path, 'patches', 'Scene_'+scene, product_name(scene, crop, 'rhorc'))
            output_image = os.path.join(options['gen_masks_path'], product_name(scene, crop, 'rf'))

            # Load the image patch and metadata
            with rasterio.open(roi_file, mode ='r') as src:
                tags = src.tags().copy()
                meta = src.meta
                image = src.read()
                image = np.moveaxis(image, (0, 1, 2), (2, 0, 1))

            # Masks hold class ids 1-15 (0 = never, every pixel gets a class)
            meta.update(count = 1, dtype = 'uint8', nodata = None)

            # Preprocessing
            # Fill image nan with mean
            sz1 = image.shape[0]
            sz2 = image.shape[1]
            impute_nan = np.tile(bands_mean, (sz1,sz2,1))
            nan_mask = np.isnan(image)
            image[nan_mask] = impute_nan[nan_mask]

            image_features = np.reshape(image, (sz1*sz2, -1))

            # Load Indices
            si_filename = os.path.join(out_path, 'indices', 'Scene_'+scene, product_name(scene, crop, 'si'))
            with rasterio.open(si_filename, mode ='r') as src:
                image_si = np.moveaxis(src.read(), (0, 1, 2), (2, 0, 1))
                si_image_features = np.nan_to_num(np.reshape(image_si, (sz1*sz2, -1)))

            # Load Texture
            glcm_filename = os.path.join(out_path, 'texture', 'Scene_'+scene, product_name(scene, crop, 'glcm'))
            with rasterio.open(glcm_filename, mode ='r') as src:
                image_glcm = np.moveaxis(src.read(), (0, 1, 2), (2, 0, 1))
                glcm_image_features = np.nan_to_num(np.reshape(image_glcm, (sz1*sz2, -1)))

            # Concatenate all features
            image_features = np.concatenate([image_features, si_image_features, glcm_image_features], axis=1)

            # Write it
            with rasterio.open(output_image, 'w', **meta) as dst:

                # use classifier to predict labels for the whole image
                predictions = rf_classifier.predict(image_features)

                predicted_labels = np.reshape(predictions, (sz1,sz2))

                class_ind = cat_mapping_vec(predicted_labels).astype('uint8').copy()
                dst.write(class_ind, 1)

                dst.update_tags(**tags)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    # Options

    # Evaluation/Checkpointing
    parser.add_argument('--path', default=mados_path, help='Path to dataset (only the splits are read from it)')

    # Produce Predicted Masks
    parser.add_argument('--eval_set', default='test', type=str, help="Set for the evaluation 'val' or 'test' for final testing")
    parser.add_argument('--predict_masks', default=True, type=lambda s: str(s).strip().lower() in ('true', '1', 'yes', 'y'), help='Generate test set prediction masks?')
    parser.add_argument('--save_metrics', default=True, type=lambda s: str(s).strip().lower() in ('true', '1', 'yes', 'y'), help='Save detailed metrics + plots to metrics/?')
    parser.add_argument('--gen_masks_path', default=os.path.join(out_path, 'predicted_rf'), help='Path to where to produce store predictions')

    parser.add_argument('--agg_to_water', default='[]', type=str, help='Classes to merge into Marine Water (MADOS default: none, all 15 classes kept)')

    args = parser.parse_args()
    options = vars(args)  # convert to ordinary dict

    # agg_to_water list fix
    agg_to_water = ast.literal_eval(options['agg_to_water'])
    if type(agg_to_water) is list:
        pass
    elif type(agg_to_water) is str:
        agg_to_water = [agg_to_water]
    else:
        raise AssertionError('agg_to_water must be a list or a string')

    options['agg_to_water'] = agg_to_water

    logging.info('parsed input parameters:')
    logging.info(json.dumps(options, indent = 2))
    main(options)
