# U-Net on MARIDA, 5 consolidated classes

Official MARIDA U-Net (`unet.py`, unmodified) trained from scratch on the 11 Sentinel-2 bands with the consolidated
classes of the Random Forest and MariNeXt experiments. Label 0 (unlabelled, Clouds) is excluded from loss and metrics.

## Labels: read this first
`MARIDA_5Class/patches/*_cl.tif` do **not** hold the original MARIDA labels. They hold an older grouping (1 Water incl.
Sediment-Laden Water, 2 Marine Debris, 3 Algae, 4 Other; Clouds and Cloud Shadows = 0), from which the consolidated
classes cannot be derived. `rebuild_labels.py` rebuilds the original 15-class masks from `MARIDA_5Class/shapefiles`.
The result has the same labelled footprint as `*_conf.tif` on every pixel, the same classes per patch as
`labels_mapping.txt`, and exactly the 15 x 3 pixel counts reported by the RF and MariNeXt experiments.
The dataset is only read. Output: `results/labels_15class/`.

## Run (from `code/`)
```
pip install -r requirements.txt
python rebuild_labels.py     # original 15-class masks (once)
python prepare_data.py       # mapping, split, band and class checks
python train.py              # 45 epochs; train.py --resume 1 continues an interrupted run
python evaluate.py           # best-validation checkpoint -> val + test metrics, matrices, maps
tensorboard --logdir ../logs/tsboard_segm
```
Data: `MADOS_MARIDA/MARIDA_5Class`, or the folder in the environment variable `MARIDA_PATH`.

## Configuration
694 / 328 / 359 patches of 256 x 256 x 11; 16 base channels, 840,997 parameters; batch 5 (139 batches per epoch);
Adam 2e-4; lr x0.1 after epoch 40; 45 epochs; random rotation (-90, 0, 90, 180) and horizontal flip; weighted
cross-entropy, weights 1/ln(1.03 + p) = 28.80, 28.76, 2.17, 2.67, 24.88; seed 0. NaN -> band mean, then (x - mean) / std.
Run on a 2-core CPU, 72 min. Exact values: `logs/config_train.json`.

## Changes to the official code (marked `CC:`)
- 5 outputs; output channel k is class id k+1. The loss uses target-1 with ignore_index -1, so id 0 never contributes.
- Class weights from the consolidated training masks.
- Best checkpoint by validation macro F1. The official script leaves the choice of epoch open.
- A batch without any usable label would give a NaN loss and is not used for an update. This never occurred (0 batches).
- rasterio instead of GDAL; calls removed from recent PyTorch replaced; data loading in the main process
  (`num_workers` 0) so that an interrupted run resumes exactly; per-epoch history.

## Test result (epoch 45, single forward pass, 162,020 pixels)
OA 0.9919, macro P / R / F1 0.8413 / 0.9142 / 0.8541, weighted F1 0.9928, mIoU 0.7907, kappa 0.9840.

| ID | Class | Precision | Recall | F1 | IoU | Pixels |
|---|---|---|---|---|---|---|
| 1 | Marine Debris | 0.3276 | 0.8425 | 0.4717 | 0.3087 | 381 |
| 2 | Algae | 0.9808 | 0.9640 | 0.9723 | 0.9462 | 1,641 |
| 3 | Water | 0.9933 | 0.9895 | 0.9914 | 0.9829 | 65,738 |
| 4 | Sediment-Laden Water | 0.9991 | 0.9975 | 0.9983 | 0.9966 | 93,037 |
| 5 | Non-Pollutants | 0.9057 | 0.7776 | 0.8368 | 0.7194 | 1,223 |

Marine Debris: 659 false positives, mostly Waves (227), Foam (167) and Ship (135).
One seed only; with 381 Marine Debris test pixels, that class (and macro F1) can move noticeably between seeds.

## Folders
`checkpoints/` best_model.pth, one folder per epoch, resume_state.pth; `results/` class_distribution, metrics,
confusion_matrices (CSV + 300 dpi PNG), prediction_maps (GeoTIFF), pixel predictions, validation_checks.json;
`visualizations/` curves, class scores, prediction maps; `logs/` text logs, training_history.csv, TensorBoard.
