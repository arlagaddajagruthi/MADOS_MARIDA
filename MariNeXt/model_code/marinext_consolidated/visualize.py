"""
Figures of the consolidated-class pipeline: the 19-channel ../marinext_indices/visualize.py (read with the 6-class
config of this folder), with the class colours replaced and the two label-map figures sized for 6 classes.
"""
import os
import importlib.util
import numpy as np
from matplotlib.colors import ListedColormap

import config as _C

_spec = importlib.util.spec_from_file_location('marinext_indices_visualize', os.path.join(_C.INDICES_DIR, 'visualize.py'))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
_base.CLASS_COLORS = list(_C.CLASS_COLORS)
_base.CLASS_CMAP = ListedColormap(_C.CLASS_COLORS)
globals().update({k: v for k, v in vars(_base).items() if not k.startswith('_')})

plt = _base.plt
_save = _base._save
_VMAX = _C.NUM_CLASSES


def sample_predictions(items, path, title):
    """items: list of (name, raw, label, prediction) - as the 19-channel version, colour scale for 6 classes."""
    fig, axes = plt.subplots(len(items), 5, figsize=(17, 3.4 * len(items)),
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 0.55])); axes = np.atleast_2d(axes)
    for r, (n, raw, lab, pred) in enumerate(items):
        axes[r, 0].imshow(rgb(raw)); axes[r, 0].set_ylabel(n, fontsize=9)
        axes[r, 1].imshow(label_img(lab), cmap=CLASS_CMAP, vmin=0, vmax=_VMAX, interpolation='nearest')
        axes[r, 2].imshow(pred + 1, cmap=CLASS_CMAP, vmin=0, vmax=_VMAX, interpolation='nearest')
        m = lab >= 0
        err = np.zeros(lab.shape + (3,)); err[m & (pred == lab)] = [0.0, 0.72, 0.58]; err[m & (pred != lab)] = [0.83, 0.24, 0.24]
        err[~m] = [1, 1, 1]
        axes[r, 3].imshow(err)
        acc = (pred[m] == lab[m]).mean() if m.any() else np.nan
        axes[r, 3].set_title(f'annotated px correct: {100 * acc:.1f}%' if m.any() else 'no annotated pixels', fontsize=9)
        for ax in axes[r, :4]:
            ax.set_xticks([]); ax.set_yticks([])
        class_legend(axes[r, 4], sorted(set(np.unique(lab[m]).tolist()) | set(np.unique(pred).tolist())))
    for c, t in enumerate(['RGB (B4,B3,B2)', 'ground truth (sparse)', 'prediction (8x TTA)', 'green = correct, red = wrong']):
        axes[0, c].set_title(t + ('\n' + axes[0, c].get_title() if c == 3 else ''), fontsize=10)
    fig.suptitle(title, x=0.01, ha='left', fontweight='bold'); fig.tight_layout(); _save(fig, path)
