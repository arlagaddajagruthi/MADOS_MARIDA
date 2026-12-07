# -*- coding: utf-8 -*-
'''
Author: Ioannis Kakogeorgiou
Email: gkakogeorgiou@gmail.com
Python Version: 3.7.10
Description: spectral_extraction.py extraction of the spectral signature, indices or texture features
             in a hdf5 table format for analysis and for the pixel-level semantic segmentation with
             random forest classifier.

MADOS version: reads the stacked crops made by utils/stack_patches.py (outputs/patches) and the
index / texture rasters made by random_forest/engineering_patches.py. MADOS crops are not
georeferenced, so every pixel is identified by Scene, Crop and its column / row in the crop
(XCoords / YCoords) instead of map coordinates.
'''

import os
import sys
import argparse
import numpy as np
import pandas as pd
from glob import glob
from tqdm import tqdm
from osgeo import gdal
from os.path import dirname as up

root_path = up(up(os.path.abspath(__file__)))
mados_path = 'C:/PROJECT/marine_pollution_detection/MADOS'
out_path = os.path.join(root_path, 'outputs')   # all generated files go here; dataset folder is read-only

sys.path.append(os.path.join(root_path, 'utils'))
from assets import (s2_mapping, cat_mapping, conf_mapping, indexes_mapping, texture_mapping,
                    parse_name, sibling, split_id)

rev_cat_mapping = {v:k for k,v in cat_mapping.items()}
rev_conf_mapping = {v:k for k,v in conf_mapping.items()}

def ImageToDataframe(RefImage, cols_mapping = {}, keep_annotated = True):
    # This function transforms a crop with the associated class and
    # confidence tif files (_cl_ and _conf_) to a dataframe

    # Read patch
    ds = gdal.Open(RefImage)
    IM = np.copy(ds.ReadAsArray())
    if IM.ndim == 2:
        IM = IM[np.newaxis, :, :]

    # Read associated confidence level and class patches (same folder, same scene / crop)
    IM_conf = np.copy(gdal.Open(sibling(RefImage, 'conf')).ReadAsArray())[np.newaxis, :, :]
    IM_cl = np.copy(gdal.Open(sibling(RefImage, 'cl')).ReadAsArray())[np.newaxis, :, :]

    # Stack all these together
    IM_T = np.moveaxis(np.concatenate([IM, IM_conf, IM_cl], axis = 0), 0, -1)

    # Pixel position inside the crop (MADOS crops carry no geotransform)
    rows, cols = np.indices(IM_T.shape[:2])
    IM_T = np.concatenate((IM_T, cols[..., None], rows[..., None]), axis=2)

    bands = IM_T.shape[-1]
    IM_VECT = IM_T.reshape([-1,bands])

    if keep_annotated:
        IM_VECT = IM_VECT[IM_VECT[:,-3] > 0] # Keep only based on non zero class

    if cols_mapping:
        IM_df = pd.DataFrame({k:IM_VECT[:,v] for k, v in cols_mapping.items()})
    else:
        IM_df = pd.DataFrame(IM_VECT)

    IM_df['XCoords'] = IM_VECT[:,-2].astype(np.int32)
    IM_df['YCoords'] = IM_VECT[:,-1].astype(np.int32)

    ds = None

    IM_df["Class"] = IM_df["Class"].astype(int).apply(lambda x: rev_cat_mapping[x])
    IM_df['Confidence'] = IM_df['Confidence'].astype(int).apply(lambda x: rev_conf_mapping[x])

    return IM_df

def main(options):

    # Which features?
    if options['type']=='s2':
        mapping = s2_mapping
        h5_prefix = 'dataset'
        patches = glob(os.path.join(out_path, 'patches', 'Scene_*', '*_L2R_rhorc_*.tif'))

    elif options['type']=='indices':
        mapping = indexes_mapping
        h5_prefix = 'dataset_si'
        patches = glob(os.path.join(out_path, 'indices', 'Scene_*', '*_L2R_si_*.tif'))

    elif options['type']=='texture':
        mapping = texture_mapping
        h5_prefix = 'dataset_glcm'
        patches = glob(os.path.join(out_path, 'texture', 'Scene_*', '*_L2R_glcm_*.tif'))

    else:
        raise AssertionError("Wrong Type, select between s2, indices or texture")

    if not patches:
        raise AssertionError(f"No input rasters found for --type {options['type']} in {out_path} "
                             "(run utils/stack_patches.py / random_forest/engineering_patches.py first)")

    # Read splits
    X_train = set(np.genfromtxt(os.path.join(options['path'], 'splits','train_X.txt'),dtype='str'))
    X_val = set(np.genfromtxt(os.path.join(options['path'], 'splits','val_X.txt'),dtype='str'))
    X_test = set(np.genfromtxt(os.path.join(options['path'], 'splits','test_X.txt'),dtype='str'))

    os.makedirs(out_path, exist_ok=True)
    dataset_name = os.path.join(out_path, h5_prefix + '_nonindex.h5')
    hdf = pd.HDFStore(dataset_name, mode = 'w')

    # For each patch extract the spectral signatures and store them
    not_in_split = 0
    for im_name in tqdm(patches):

        img_name = split_id(im_name)               # Scene_<scene>_<crop>

        if img_name in X_train:
            split = 'train'
        elif img_name in X_val:
            split = 'val'
        elif img_name in X_test:
            split = 'test'
        else:
            not_in_split += 1
            continue

        # Generate Dataframe from Image
        temp = ImageToDataframe(im_name, mapping)
        if temp.empty:
            continue

        # Update Scene and Crop info
        scene, crop = parse_name(im_name)
        temp['Scene'] = scene
        temp['Crop'] = crop
        # Store data
        hdf.append(split, temp, format='table', data_columns=True, min_itemsize={'Class':27,
                                                                                 'Confidence':8,
                                                                                 'Scene':5,
                                                                                 'Crop':4})

    hdf.close()
    if not_in_split:
        print(f'Warning: {not_in_split} crops are not listed in train/val/test splits and were skipped')

    # Read the stored file and fix an indexing problem (indexes were not incremental and unique)
    hdf_old = pd.HDFStore(dataset_name, mode = 'r')

    df_train = hdf_old['train'].copy(deep=True)
    df_val = hdf_old['val'].copy(deep=True)
    df_test = hdf_old['test'].copy(deep=True)

    df_train.reset_index(drop = True, inplace = True)
    df_val.reset_index(drop = True, inplace = True)
    df_test.reset_index(drop = True, inplace = True)

    hdf_old.close()

    # Store the fixed table to a new dataset file
    dataset_name_fixed = os.path.join(out_path, h5_prefix+'.h5')
    if os.path.exists(dataset_name_fixed):
        os.remove(dataset_name_fixed)

    df_train.to_hdf(dataset_name_fixed, key='train', mode='a', format='table', data_columns=True)
    df_val.to_hdf(dataset_name_fixed, key='val', mode='a', format='table', data_columns=True)
    df_test.to_hdf(dataset_name_fixed, key='test', mode='a', format='table', data_columns=True)

    os.remove(dataset_name)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    # Options
    parser.add_argument('--path', default=mados_path, help='Path to dataset (only the splits are read from it)')
    parser.add_argument('--type', default='s2', type=str, help=' Select between s2, indices or texture for Spectral Signatures, Produced Indices or GLCM Textures, respectively')

    args = parser.parse_args()
    options = vars(args)  # convert to ordinary dict

    main(options)
