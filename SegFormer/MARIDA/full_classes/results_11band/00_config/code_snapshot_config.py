"""
SegFormer-B0 on MARIDA, 11 classes (the original MARIDA semantic-segmentation setup: Waves, Cloud Shadows, Wakes and
Mixed Water merged into Marine Water; as the MARIDA paper and the MariNeXt MARIDA runs). Only what is specific to this
experiment is here; the rest is derived by ../../segformer/config_tools.py (dataset facts: ../../segformer/dataset_info.py).
"""
import os
import dataset_info
import config_tools

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
MARINEXT = os.path.join(REPO, 'MariNeXt')

EXPERIMENT = 'SegFormer-B0 on MARIDA, 11 classes'
DATASET_INFO = dataset_info.MARIDA

TARGET_CLASSES = {1: 'Marine Debris', 2: 'Dense Sargassum', 3: 'Sparse Sargassum', 4: 'Natural Organic Material',
                  5: 'Ship', 6: 'Clouds', 7: 'Marine Water', 8: 'Sediment-Laden Water', 9: 'Foam',
                  10: 'Turbid Water', 11: 'Shallow Water'}
MAPPING = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, 11: 11,
           12: 7, 13: 7, 14: 7, 15: 7}        # Waves, Cloud Shadows, Wakes, Mixed Water -> Marine Water
CLASS_ABBR = ['MD', 'DenS', 'SpS', 'NatM', 'Ship', 'Clouds', 'MWater', 'SLWater', 'Foam', 'TWater', 'SWater']
CLASS_COLORS = ['#ffffff', '#ff0000', '#008000', '#32cd32', '#a52a2a', '#ffa500', '#c0c0c0', '#000080', '#ffd700',
                '#800080', '#bdb76b', '#00ced1']                      # MARIDA utils/assets.py color_mapping

# results compared in 99_comparison (read only; a missing one is skipped)
REFERENCES = [
    dict(label='MariNeXt 19ch, 11 classes', kind='runs', path=os.path.join(MARINEXT, 'results_marida_19ch_11class')),
    dict(label='MariNeXt 11-band, 11 classes', kind='runs', path=os.path.join(MARINEXT, 'results_marida_11class')),
    dict(label='Random Forest 25 features, 11 classes', kind='csv',
         path=os.path.join(REPO, 'Random Forest', 'MARIDA', 'metrics', 'test', 'confusion_matrix.csv')),
]

# training recipe: identical to every MariNeXt run (../marinext/train.py defaults)
TRAIN = dict(epochs=80, batch=5, lr=2e-4, weight_decay=0.0, lr_steps=[45, 65], lr_gamma=0.1,
             weight_param=1.03, label_smoothing=0.0, vscp=True, ema=True, ema_decay=0.999,
             clip_grad=None, eval_every=1, selection_metric='macro_f1', snapshot_epochs=[45])
RUN_SEEDS = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}        # run k uses seed k-1
NUM_WORKERS = 0           # data are in memory; Windows DataLoader workers would each copy them

config_tools.derive(globals())
