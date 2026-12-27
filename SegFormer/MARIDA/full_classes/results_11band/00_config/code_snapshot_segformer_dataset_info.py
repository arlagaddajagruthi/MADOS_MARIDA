"""
Fixed facts about the two datasets: bands, normalisation statistics, original classes and the class statistics
used for the loss weights. Every value is copied from the MariNeXt configurations, so SegFormer sees exactly the
same inputs as MariNeXt:

  MADOS   MariNeXt/model_code/marinext_indices/config.py (bands, band mean / std = original ../utils/dataset.py,
          class distribution) and the 19-channel cache's feature_stats_bands11_indices8.json (index mean / std)
  MARIDA  MariNeXt/model_code/marinext_marida_19ch/config.py (MARIDA training-split statistics)

The experiment's config.py picks one of these with DATASET_INFO = dataset_info.MADOS / dataset_info.MARIDA.
"""
from types import SimpleNamespace
import numpy as np

INDICES = ['NDVI', 'FAI', 'FDI', 'SI', 'NDWI', 'NRD', 'NDMI', 'BSI']
INDEX_FORMULAS = {
    'NDVI': ('Normalized Difference Vegetation Index', '(B8 - B4) / (B8 + B4)', 'Tucker (1979)'),
    'FAI': ('Floating Algae Index', 'B8 - [B4 + (B11 - B4) * (833 - 665) / (1610 - 665)]', 'Hu (2009)'),
    'FDI': ('Floating Debris Index', 'B8 - [B6 + (B11 - B6) * (833 - 665) / (1610 - 665) * 10]', 'Biermann et al. (2020)'),
    'SI': ('Shadow Index', '((1 - B2) * (1 - B3) * (1 - B4)) ^ (1/3)', 'Rikimaru et al. (2002)'),
    'NDWI': ('Normalized Difference Water Index', '(B3 - B8) / (B3 + B8)', 'McFeeters (1996)'),
    'NRD': ('Normalized Difference Red-Edge (NDRE)', '(B8 - B5) / (B8 + B5)', 'Barnes et al. (2000)'),
    'NDMI': ('Normalized Difference Moisture Index', '(B8 - B11) / (B8 + B11)', 'Gao (1996)'),
    'BSI': ('Bare Soil Index', '((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))', 'Rikimaru et al. (2002)'),
}
NORMALIZED_DIFFERENCE = ['NDVI', 'NDWI', 'NRD', 'NDMI', 'BSI']   # clipped to [-1, 1]
Z_CLIP = 10.0                                                     # standardised indices clipped to +-10 (bands are not)
BANDS = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']

MADOS = SimpleNamespace(
    NAME='MADOS',
    PATCH=240,
    DATA_ROOT='C:/PROJECT/marine_pollution_detection/MADOS',     # GeoTIFFs (not read: the cache below is used)
    # 19-channel cache written by MariNeXt/model_code/marinext_indices (stages "prepare features"), read only:
    #   features_bands11_indices8_<split>.npy (N, 19, 240, 240) float32, already standardised (bands first, then indices)
    #   labels_<split>.npy (N, 240, 240) int8, original class 0..14, -1 = unannotated; raw_bands_<split>.npy; names_<split>.txt
    CACHE='C:/PROJECT/cache_19ch',
    WAVELENGTHS_NM=[442, 492, 559, 665, 704, 739, 780, 833, 864, 1610, 2186],
    BANDS_MEAN=np.array([0.0582676, 0.05223386, 0.04381474, 0.0357083, 0.03412902, 0.03680401,
                         0.03999107, 0.03566642, 0.03965081, 0.0267993, 0.01978944], np.float32),
    BANDS_STD=np.array([0.03240627, 0.03432253, 0.0354812, 0.0375769, 0.03785412, 0.04992323,
                        0.05884482, 0.05545856, 0.06423746, 0.04211187, 0.03019115], np.float32),
    INDEX_MEAN=np.array([-0.1078623998960078, 0.0015418618168745724, 0.01664863584915628, 0.9560386147674688,
                         0.24784974363650833, -0.06249146771870277, 0.2124723190716154, -0.2544852731383645], np.float32),
    INDEX_STD=np.array([0.16748218524123556, 0.03683750430234832, 0.037464056430893275, 0.03538324927186136,
                        0.2232259899300976, 0.12452876685583217, 0.17596179873102236, 0.1616591717171123], np.float32),
    ORIGINAL_CLASSES={1: 'Marine Debris', 2: 'Dense Sargassum', 3: 'Sparse Floating Algae', 4: 'Natural Organic Material',
                      5: 'Ship', 6: 'Oil Spill', 7: 'Marine Water', 8: 'Sediment-Laden Water', 9: 'Foam',
                      10: 'Turbid Water', 11: 'Shallow Water', 12: 'Waves & Wakes', 13: 'Oil Platform',
                      14: 'Jellyfish', 15: 'Sea snot'},
    # loss weights: original MariNeXt pixel distribution (../utils/dataset.py class_distr), used as is (not
    # re-normalised), summed over the members of a merged class - exactly as the MariNeXt MADOS runs
    WEIGHT_BASIS=np.array([0.00336, 0.00241, 0.00336, 0.00142, 0.00775, 0.18452, 0.34775, 0.20638,
                           0.00062, 0.1169, 0.09188, 0.01309, 0.00917, 0.00176, 0.00963], np.float64),
    WEIGHT_BASIS_IS_DISTRIBUTION=True,
    TRAIN_PIXELS_ORIGINAL=None,
)

MARIDA = SimpleNamespace(
    NAME='MARIDA',
    PATCH=256,
    DATA_ROOT='C:/PROJECT/marine_pollution_detection/MARIDA',    # patches/ + splits/, read straight into memory
    CACHE=None,
    WAVELENGTHS_NM=[440, 490, 560, 665, 705, 740, 783, 842, 865, 1600, 2200],
    BANDS_MEAN=np.array([0.0519758, 0.04783983, 0.04056802, 0.03163571, 0.02972607, 0.03457442,
                         0.0387505, 0.03436438, 0.03921132, 0.02358124, 0.01588815], np.float32),
    BANDS_STD=np.array([0.04725894, 0.0474381, 0.0469904, 0.04967379, 0.04946785, 0.06458355,
                        0.07594911, 0.07120246, 0.08251054, 0.0511147, 0.03524418], np.float32),
    INDEX_MEAN=np.array([-0.13732436, 0.00416057, 0.01933338, 0.95993922, 0.30634196, -0.06287222,
                         0.25033268, -0.29511271], np.float32),
    INDEX_STD=np.array([0.21133094, 0.04649993, 0.04665114, 0.04773890, 0.26498998, 0.15571235,
                        0.18254481, 0.16101437], np.float32),
    ORIGINAL_CLASSES={1: 'Marine Debris', 2: 'Dense Sargassum', 3: 'Sparse Sargassum', 4: 'Natural Organic Material',
                      5: 'Ship', 6: 'Clouds', 7: 'Marine Water', 8: 'Sediment-Laden Water', 9: 'Foam', 10: 'Turbid Water',
                      11: 'Shallow Water', 12: 'Waves', 13: 'Cloud Shadows', 14: 'Wakes', 15: 'Mixed Water'},
    # loss weights: labelled training pixels per original class (checked against the data by the labels stage),
    # summed over the members of each class and normalised over the classes used - as the MariNeXt MARIDA runs
    WEIGHT_BASIS=np.array([1943, 870, 1091, 723, 3289, 65295, 86877, 154335, 469, 86820,
                           13852, 2975, 5675, 4974, 224], np.float64),
    WEIGHT_BASIS_IS_DISTRIBUTION=False,
    TRAIN_PIXELS_ORIGINAL=np.array([1943, 870, 1091, 723, 3289, 65295, 86877, 154335, 469, 86820,
                                    13852, 2975, 5675, 4974, 224], np.int64),
)
