# -*- coding: utf-8 -*-
'''
Author: Ioannis Kakogeorgiou
Email: gkakogeorgiou@gmail.com
Python Version: 3.7.10
Description: dataloader.py includes the appropriate data loader for 
             pixel-level semantic segmentation.

Adapted to the consolidated MARIDA classes (changes are marked with "CC:"):
labels 0 = ignored, 1..5 = classes; class distribution of the consolidated training masks;
original 15-class labels taken from results/labels_15class (see rebuild_labels.py: the _cl.tif files in
MARIDA_5Class hold another, older grouping); patches read with rasterio (as the Random Forest code) instead of osgeo.gdal.
'''

import os
import torch
import random
import numpy as np
from tqdm import tqdm
import rasterio                       # CC: instead of osgeo.gdal
from os.path import dirname as up
from torch.utils.data import Dataset
import torchvision.transforms.functional as F
from classes import map_labels   # CC

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

# CC: labelled pixels per consolidated class (ids 1..5) in the TRAINING masks, ignored pixels excluded.
#     prepare_data.py recounts them from the masks and train.py asserts that they match the loaded data.
class_pixels = torch.Tensor([1943, 1961, 201866, 154335, 4012])
# Pixel-Level class distribution (total sum equals 1.0)
class_distr = class_pixels / class_pixels.sum()

bands_mean = np.array([0.05197577, 0.04783991, 0.04056812, 0.03163572, 0.02972606, 0.03457443,
 0.03875053, 0.03436435, 0.0392113,  0.02358126, 0.01588816]).astype('float32')

bands_std = np.array([0.04725893, 0.04743808, 0.04699043, 0.04967381, 0.04946782, 0.06458357,
 0.07594915, 0.07120246, 0.08251058, 0.05111466, 0.03524419]).astype('float32')

###############################################################
# Pixel-level Semantic Segmentation Data Loader               #
###############################################################
# CC: MADOS_MARIDA/MARIDA_5Class, or the folder in the environment variable MARIDA_PATH
dataset_path = os.environ.get('MARIDA_PATH', os.path.join(up(up(up(up(os.path.abspath(__file__))))), 'MARIDA_5Class'))
# CC: original labels (ids 0..15) rebuilt from the MARIDA annotation polygons, verified against RF and MariNeXt
labels_file = os.path.join(up(up(os.path.abspath(__file__))), 'results', 'labels_15class', 'original_labels_15class.npz')

class GenDEBRIS(Dataset): # Extend PyTorch's Dataset class
    def __init__(self, mode = 'train', transform=None, standardization=None, path = dataset_path):
        
        if mode=='train':
            self.ROIs = np.genfromtxt(os.path.join(path, 'splits', 'train_X.txt'),dtype='str')
                
        elif mode=='test':
            self.ROIs = np.genfromtxt(os.path.join(path, 'splits', 'test_X.txt'),dtype='str')
                
        elif mode=='val':
            self.ROIs = np.genfromtxt(os.path.join(path, 'splits', 'val_X.txt'),dtype='str')
            
        else:
            raise
            
        self.X = []           # Loaded Images
        self.y = []           # Loaded Output masks
        original = np.load(labels_file)                                    # CC
        row = {str(n): k for k, n in enumerate(original['names'])}
        original = original['labels']
            
        for roi in tqdm(self.ROIs, desc = 'Load '+mode+' set to memory'):
            
            # Construct file and folder name from roi
            roi_folder = '_'.join(['S2'] + roi.split('_')[:-1])               # Get Folder Name
            roi_name = '_'.join(['S2'] + roi.split('_'))                      # Get File Name
            roi_file = os.path.join(path, 'patches', roi_folder,roi_name + '.tif')       # Get File path
            
            # Load Classsification Mask
            temp = original[row[str(roi)]].astype(np.int64)      # CC: instead of the _cl.tif file

            # CC: original ids 0..15 -> consolidated ids 0..5 (0 = ignored: unlabelled and Clouds).
            # Replaces the "aggregate to water" step and the "categories from 1 to 0" shift.
            temp = map_labels(temp)
            
            self.y.append(temp)
            
            # Load Patch
            with rasterio.open(roi_file) as ds:
                temp = ds.read()
            self.X.append(temp)          

        self.impute_nan = np.tile(bands_mean, (temp.shape[1],temp.shape[2],1))
        self.mode = mode
        self.transform = transform
        self.standardization = standardization
        self.length = len(self.y)
        self.path = path
        
    def __len__(self):

        return self.length
    
    def getnames(self):
        return self.ROIs
    
    def __getitem__(self, index):
        
        img = self.X[index]
        target = self.y[index]

        img = np.moveaxis(img, [0, 1, 2], [2, 0, 1]).astype('float32')       # CxWxH to WxHxC
        
        nan_mask = np.isnan(img)
        img[nan_mask] = self.impute_nan[nan_mask]
        
        if self.transform is not None:
            target = target[:,:,np.newaxis]
            stack = np.concatenate([img, target], axis=-1).astype('float32') # In order to rotate-transform both mask and image
        
            stack = self.transform(stack)

            img = stack[:-1,:,:]
            target = stack[-1,:,:].long()                                    # Recast target values back to int64 or torch long dtype
        
        if self.standardization is not None:
            img = self.standardization(img)
            
        return img, target
    
###############################################################
# Transformations                                             #
###############################################################
class RandomRotationTransform:
    """Rotate by one of the given angles."""

    def __init__(self, angles):
        self.angles = angles

    def __call__(self, x):
        angle = random.choice(self.angles)
        return F.rotate(x, angle)
    
###############################################################
# Weighting Function for Semantic Segmentation                #
###############################################################
def gen_weights(class_distribution, c = 1.02):
    return 1/torch.log(c + class_distribution)