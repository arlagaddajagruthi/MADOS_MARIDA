# -*- coding: utf-8 -*-
'''
Author: Ioannis Kakogeorgiou
Email: gkakogeorgiou@gmail.com
Python Version: 3.7.10
Description: assets.py includes the appropriate mappings.

MADOS version for the Random Forest pipeline. Class / colour / confidence mappings and the
band statistics are taken from the official MADOS code (utils/assets.py, utils/dataset.py);
the RF feature lists and the MADOS file-name helpers were added.
'''
import os
import numpy as np

mados_cat_mapping =  {'Marine Debris': 1,
                      'Dense Sargassum': 2,
                      'Sparse Floating Algae': 3,
                      'Natural Organic Material': 4,
                      'Ship': 5,
                      'Oil Spill': 6,
                      'Marine Water': 7,
                      'Sediment-Laden Water': 8,
                      'Foam': 9,
                      'Turbid Water': 10,
                      'Shallow Water': 11,
                      'Waves & Wakes': 12,
                      'Oil Platform': 13,
                      'Jellyfish': 14,
                      'Sea snot': 15}

mados_color_mapping =  { 'Marine Debris': 'red',
                         'Dense Sargassum': 'green',
                         'Sparse Floating Algae': 'limegreen',
                         'Natural Organic Material': 'brown',
                         'Ship': 'orange',
                         'Oil Spill': 'thistle',
                         'Marine Water': 'navy',
                         'Sediment-Laden Water': 'gold',
                         'Foam': 'purple',
                         'Turbid Water': 'darkkhaki',
                         'Shallow Water': 'darkturquoise',
                         'Waves & Wakes': 'bisque',
                         'Oil Platform': 'dimgrey',
                         'Jellyfish': 'hotpink',
                         'Sea snot': 'yellow'}

labels = ['Marine Debris', 'Dense Sargassum', 'Sparse Floating Algae', 'Natural Organic Material',
'Ship', 'Oil Spill', 'Marine Water', 'Sediment-Laden Water', 'Foam',
'Turbid Water', 'Shallow Water', 'Waves & Wakes', 'Oil Platform', 'Jellyfish', 'Sea snot']

# names used by the shared RF code (same meaning as in the MARIDA version)
cat_mapping = mados_cat_mapping
color_mapping = mados_color_mapping

# Band statistics of MADOS (from the official utils/dataset.py); bands_mean fills NaN pixels
# when whole patches are classified (predicted masks), exactly like the MariNeXt data loader.
bands_mean = np.array([0.0582676,  0.05223386, 0.04381474, 0.0357083,  0.03412902, 0.03680401,
 0.03999107, 0.03566642, 0.03965081, 0.0267993,  0.01978944]).astype('float32')

bands_std = np.array([0.03240627, 0.03432253, 0.0354812,  0.0375769,  0.03785412, 0.04992323,
 0.05884482, 0.05545856, 0.06423746, 0.04211187, 0.03019115]).astype('float32')

# Column layout produced by utils/spectral_extraction.py: the 11 bands, then confidence, then class.
# (The official MADOS s2_mapping puts Class before Confidence and adds Report; the RF extraction
#  stacks [bands, conf, cl] like the MARIDA RF code, hence this order.)
# MADOS band centres are ~442, 492, 560, 665, 704, 740, 783, 833, 865, 1610, 2190 nm (they differ by a few
# nm between Sentinel-2A and 2B scenes); the feature
# names are kept identical to the MARIDA RF so both models / SHAP results line up.
s2_mapping = {'nm440': 0,
              'nm490': 1,
              'nm560': 2,
              'nm665': 3,
              'nm705': 4,
              'nm740': 5,
              'nm783': 6,
              'nm842': 7,
              'nm865': 8,
              'nm1600': 9,
              'nm2200': 10,
              'Confidence': 11,
              'Class': 12}

indexes_mapping = {'NDVI': 0,
                   'FAI': 1,
                   'FDI': 2,
                   'SI': 3,
                   'NDWI': 4,
                   'NRD': 5,
                   'NDMI': 6,
                   'BSI': 7,
                   'Confidence': 8,
                   'Class': 9}

texture_mapping = {'CON': 0,
                   'DIS': 1,
                   'HOMO': 2,
                   'ENER': 3,
                   'COR': 4,
                   'ASM': 5,
                   'Confidence': 6,
                   'Class': 7}

conf_mapping = {'High': 1,
                'Moderate': 2,
                'Low': 3}

report_mapping = {'Very close': 1,
                  'Away': 2,
                  'No': 3}

rf_features = ['nm440','nm490','nm560','nm665','nm705','nm740','nm783','nm842',
              'nm865','nm1600','nm2200','NDVI','FAI','FDI','SI','NDWI','NRD',
              'NDMI','BSI','CON','DIS','HOMO','ENER','COR','ASM']

def cat_map(x):
    return mados_cat_mapping[x]

cat_mapping_vec = np.vectorize(cat_map)


# ---------------------------------------------------------------- MADOS file names
# Every product of one crop lives in one folder per scene and is named
#   Scene_<scene>_L2R_<kind>_<crop>.tif
# kind: rhorc (stacked 11 bands), cl (class), conf (confidence), rep (report),
#       si (spectral indices), glcm (texture), rf (predicted mask)

def parse_name(path):
    '''Scene_12_L2R_rhorc_3.tif -> ('12', '3')'''
    parts = os.path.basename(path).split('.tif')[0].split('_')
    return parts[1], parts[-1]

def product_name(scene, crop, kind):
    return f'Scene_{scene}_L2R_{kind}_{crop}.tif'

def sibling(path, kind):
    '''Same scene and crop, other product, same folder (e.g. the _cl_ file of a patch).'''
    scene, crop = parse_name(path)
    return os.path.join(os.path.dirname(path), product_name(scene, crop, kind))

def split_id(path):
    '''Name used in MADOS splits/*.txt: Scene_<scene>_<crop>'''
    scene, crop = parse_name(path)
    return f'Scene_{scene}_{crop}'
