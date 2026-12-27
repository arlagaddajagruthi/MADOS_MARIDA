# -*- coding: utf-8 -*-
'''
evaluate.py - run AFTER training. Loads checkpoints/best_model.pth (best validation macro F1) and evaluates
the validation and test splits: metrics, 5 x 5 confusion matrices (counts, row %, column %), heatmaps,
classification report, prediction maps, training curves and the final checks.
Metric / heatmap code: eval_utils.py, the unchanged Random Forest file. Single forward pass, no test-time augmentation.
'''
import os, json
import numpy as np
import pandas as pd
import rasterio
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from classes import *
from unet import UNet
from dataloader import GenDEBRIS, bands_mean, bands_std, dataset_path, class_distr, gen_weights
from eval_utils import save_evaluation, plot_per_class

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK, RES, VIS = (os.path.join(ROOT, d) for d in ('checkpoints', 'results', 'visualizations'))
MAPS = os.path.join(RES, 'prediction_maps'); PREV = os.path.join(VIS, 'prediction_maps')
CMD = os.path.join(RES, 'confusion_matrices'); MET = os.path.join(RES, 'metrics')
for d in (MAPS, PREV, CMD, MET): os.makedirs(d, exist_ok=True)
PALETTE = {'Marine Debris': '#e41a1c', 'Algae': '#2ca02c', 'Water': '#1f3b8c', 'Sediment-Laden Water': '#e6c229', 'Non-Pollutants': '#8c564b'}
PER_CLASS = 3                                  # sample prediction maps per class
checks = {}

best = json.load(open(os.path.join(CK, 'best_model.json')))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = UNet(input_bands=11, output_classes=NUM_CLASSES, hidden_channels=16).to(device)
model.load_state_dict(torch.load(os.path.join(CK, 'best_model.pth'), map_location=device, weights_only=True), strict=True)
model.eval()
same = torch.load(os.path.join(CK, str(best['epoch']), 'model.pth'), map_location=device, weights_only=True)
checks['checkpoint_loads_and_equals_selected_epoch'] = all(torch.equal(v, same[k]) for k, v in model.state_dict().items())
ce = torch.nn.CrossEntropyLoss(ignore_index=-1, weight=gen_weights(class_distr, c=1.03).to(device))
# label 0 must not influence the loss: change logits at ignored pixels only
lg = torch.randn(1, 5, 8, 8); tg = torch.randint(0, 6, (1, 8, 8)); lg2 = lg.clone(); lg2[:, :, tg[0] == 0] += 100
checks['ignored_pixels_do_not_change_loss'] = bool(torch.isclose(ce(lg, tg - 1), ce(lg2, tg - 1)))


def predict(split):
    ds = GenDEBRIS(split, transform=transforms.Compose([transforms.ToTensor()]), standardization=transforms.Normalize(bands_mean, bands_std))
    P, finite, ls, n = [], True, 0.0, 0
    with torch.no_grad():
        for image, target in DataLoader(ds, batch_size=5, shuffle=False):
            assert image.shape[1:] == (11, 256, 256) and target.shape[1:] == (256, 256)
            finite &= bool(torch.isfinite(image).all())
            image, target = image.to(device), target.to(device)
            logits = model(image)
            assert logits.shape == (image.shape[0], NUM_CLASSES, 256, 256)
            k = int((target != IGNORE_ID).sum())
            if k: ls += float(ce(logits, target - 1)) * k; n += k
            P.append((logits.argmax(1) + 1).cpu().numpy().astype(np.uint8))
    return ds, np.concatenate(P), np.stack(ds.y), finite, ls / n


out = {}
for split in ('val', 'test'):
    ds, P, Y, finite, loss = predict(split)
    m = Y != IGNORE_ID
    yt, yp = Y[m], P[m]
    ov, pc, cm = save_evaluation(yt, yp, CLASS_IDS, CLASS_NAMES, split, CMD, MET, f'MARIDA U-Net ({split})')
    plot_per_class(pc, f'MARIDA U-Net, {split}: per-class scores', os.path.join(VIS, f'{split}_per_class_scores.png'))
    checks[f'{split}_inputs_finite'] = finite
    checks[f'{split}_predictions_only_ids_1_to_5'] = bool(np.isin(P, CLASS_IDS).all())
    checks[f'{split}_confusion_matrix_5x5_and_sums_to_labelled_pixels'] = cm.shape == (5, 5) and int(cm.sum()) == int(m.sum())
    i, r, c = np.nonzero(m)
    np.savez_compressed(os.path.join(RES, f'{split}_pixel_predictions.npz'), patch_names=ds.ROIs, patch_index=i.astype(np.int16),
                        row=r.astype(np.int16), col=c.astype(np.int16), true=yt.astype(np.uint8), pred=yp)
    out[split] = ov
    print(split, 'loss', loss, json.dumps(ov, indent=1)); print(pc.to_string(index=False)); print(cm)
    if split == 'val':
        h = pd.read_csv(os.path.join(ROOT, 'logs', 'training_history.csv'))
        logged = float(h.loc[h.epoch == best['epoch'], 'val_macroF1'].iloc[0])
        checks['val_macro_f1_reproduces_training_log'] = abs(logged - ov['macro_f1']) < 1e-4
checks['test_pixels_equal_RF_and_MariNeXt (162,020)'] = out['test']['n_pixels'] == 162020

# ------------------------------------------------ sample prediction maps: the test patches with most pixels of each class
used = []
for c in CLASS_IDS:
    order = np.argsort(-(Y == c).sum((1, 2)), kind='stable')
    k = 0
    for i in order:
        if k == PER_CLASS or not (Y[i] == c).any(): break
        if i in used: continue
        used.append(int(i)); k += 1
        pid = str(ds.ROIs[i])
        with rasterio.open(os.path.join(dataset_path, 'patches', 'S2_' + pid.rsplit('_', 1)[0], f'S2_{pid}.tif')) as src:
            meta = src.meta.copy()
        meta.update(count=1, dtype='uint8', nodata=None, driver='GTiff', compress='deflate')
        with rasterio.open(os.path.join(MAPS, f'{pid}_unet.tif'), 'w', **meta) as dst:
            dst.write(P[i], 1); dst.update_tags(classes=str(CONSOLIDATED_CLASSES))
        rgb = np.clip(np.nan_to_num(np.moveaxis(ds.X[i][[3, 2, 1]], 0, -1)), 0, .15) / .15
        err = np.ones((256, 256, 3)); ok = Y[i] > 0
        err[ok & (P[i] == Y[i])] = (0, .6, .5); err[ok & (P[i] != Y[i])] = (.85, .2, .2)
        cmap = ListedColormap(['white'] + [PALETTE[n] for n in CLASS_NAMES])
        fig, ax = plt.subplots(1, 4, figsize=(17, 4.9))
        ax[0].imshow(rgb); ax[0].set_title('RGB (B4, B3, B2)')
        ax[1].imshow(Y[i], cmap=cmap, vmin=0, vmax=5, interpolation='nearest'); ax[1].set_title('Ground truth (sparse labels)')
        ax[2].imshow(P[i], cmap=cmap, vmin=0, vmax=5, interpolation='nearest'); ax[2].set_title('U-Net prediction')
        ax[3].imshow(err, interpolation='nearest'); ax[3].set_title(f'Labelled pixels correct: {100 * (P[i][ok] == Y[i][ok]).mean():.1f}%')
        for a in ax: a.set_xticks([]); a.set_yticks([])
        fig.legend(handles=[Patch(fc='white', ec='k', label='Ignored / unlabelled')] + [Patch(color=PALETTE[n], label=f'{j} {n}') for j, n in zip(CLASS_IDS, CLASS_NAMES)]
                   + [Patch(color=(0, .6, .5), label='correct'), Patch(color=(.85, .2, .2), label='wrong')], loc='lower center', ncol=8, frameon=False, fontsize=9)
        fig.suptitle(f'Test patch {pid} (sample for {CONSOLIDATED_CLASSES[c]})'); fig.tight_layout(rect=(0, .06, 1, 1))
        fig.savefig(os.path.join(PREV, f'{c}_{CONSOLIDATED_CLASSES[c].replace(" ", "_")}_{pid}.png'), dpi=150); plt.close(fig)

# ------------------------------------------------ training curves
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
ax[0].plot(h.epoch, h.train_loss, label='training'); ax[0].plot(h.epoch, h.val_loss, label='validation')
ax[0].set_title('Weighted cross-entropy loss'); ax[0].set_ylabel('loss')
ax[1].plot(h.epoch, h.val_macroF1, label='macro F1'); ax[1].plot(h.epoch, h.val_IoU, label='mean IoU'); ax[1].set_title('Validation scores')
for n in CLASS_NAMES: ax[2].plot(h.epoch, h['val_F1 ' + n], label=n, color=PALETTE[n])
ax[2].set_title('Validation F1 per class')
for a in ax:
    a.axvline(best['epoch'], color='k', ls=':', lw=1, label=f'selected epoch {best["epoch"]}'); a.set_xlabel('epoch'); a.grid(alpha=.3); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(VIS, 'training_curves.png'), dpi=300)

checks['epochs_completed'] = int(h.epoch.max())
checks['every_epoch_used_694_patches_139_batches'] = bool((h.train_patches == 694).all() and (h.batches == 139).all() and len(h) == 45)
checks['every_epoch_validated_on_193840_pixels'] = bool((h.val_pixels == 193840).all())
checks['batches_without_usable_label_total'] = int(h.batches_without_label.sum())
json.dump({'selected_checkpoint': best, 'checks': checks}, open(os.path.join(RES, 'validation_checks.json'), 'w'), indent=2)
print(json.dumps(checks, indent=2))
assert all(v for k, v in checks.items() if isinstance(v, bool)), 'a check failed'
print('ALL CHECKS PASSED')
