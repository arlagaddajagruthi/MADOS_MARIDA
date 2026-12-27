"""Figures for every pipeline stage (300-dpi PNG).

Copied unchanged from MariNeXt/model_code/marinext_marida_19ch/visualize.py (itself a copy of
../marinext_indices/visualize.py with class colours from config.py and colour scale vmax = NUM_CLASSES).
The experiment's config.py provides the classes and colours."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm

from config import CLASSES, CLASS_ABBR, NUM_CLASSES, BANDS, CLASS_COLORS as _CLASS_COLORS

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 12,
                     'axes.titleweight': 'bold', 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight', 'axes.edgecolor': '#666666'})
SER = ['#257de0', '#f47230', '#00b894', '#8e5cd9', '#e0447c']
SEQ = LinearSegmentedColormap.from_list('seq', ['#f4f8fd', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
DIV = LinearSegmentedColormap.from_list('div', ['#0e3d7e', '#257de0', '#9dc8f7', '#efefef', '#f5a3a3', '#d43d3e', '#8a1c1d'])
GRID = '#e6e6e6'
# MADOS-style class colours (index 0 = unannotated)
CLASS_COLORS = list(_CLASS_COLORS)
CLASS_CMAP = ListedColormap(CLASS_COLORS)


def _save(fig, path):
    fig.savefig(path); plt.close(fig)


def rgb(raw):
    r = raw[[3, 2, 1]].transpose(1, 2, 0).astype(np.float32)
    lo = np.percentile(r, 2, axis=(0, 1)); hi = np.percentile(r, 98, axis=(0, 1))
    return np.clip((r - lo) / (hi - lo + 1e-9), 0, 1)


def label_img(lab):
    return np.where(lab >= 0, lab + 1, 0)


def class_legend(ax, present):
    for k, c in enumerate(present):
        ax.add_patch(plt.Rectangle((0.02, 0.94 - k * 0.062), 0.08, 0.045, color=CLASS_COLORS[c + 1], ec='#666666',
                                   transform=ax.transAxes))
        ax.text(0.13, 0.962 - k * 0.062, CLASSES[c], transform=ax.transAxes, va='center', fontsize=8.5)
    ax.axis('off')


# ------------------------------------------------------------------ stage 1 / 2
def class_distribution(cdf, path):
    piv = cdf.pivot(index='class_name', columns='split', values='pixels').loc[CLASSES]
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(NUM_CLASSES); w = 0.27
    for k, s in enumerate(['train', 'val', 'test']):
        ax.bar(x + (k - 1) * w, piv[s].values, w, color=SER[k], label=s, zorder=3)
    ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(CLASS_ABBR, rotation=45, ha='right')
    ax.set_ylabel('annotated pixels (log scale)'); ax.yaxis.grid(True, color=GRID); ax.legend(frameon=False)
    ax.set_title('Annotated pixels per class and split', loc='left')
    _save(fig, path)


def correlation_heatmap(corr, names, path):
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr, cmap=DIV, norm=TwoSlopeNorm(0, -1, 1))
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90); ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f'{corr[i, j]:.2f}', ha='center', va='center', fontsize=6,
                    color='white' if abs(corr[i, j]) > 0.6 else '#191919')
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04).set_label('Pearson r')
    ax.set_title('Correlation of bands and spectral indices (annotated training pixels)', loc='left')
    _save(fig, path)


def index_boxplots(vals, labs, names, path):
    fig, axes = plt.subplots(2, 4, figsize=(20, 9)); axes = axes.ravel()
    for j, n in enumerate(names):
        data = [vals[labs == c, j] for c in range(NUM_CLASSES)]
        ax = axes[j]
        bp = ax.boxplot([d if len(d) else [np.nan] for d in data], showfliers=False, patch_artist=True, widths=0.6,
                        medianprops=dict(color='#191919'))
        for b_, c in zip(bp['boxes'], range(NUM_CLASSES)):
            b_.set_facecolor(CLASS_COLORS[c + 1]); b_.set_alpha(0.75)
        ax.set_xticks(range(1, NUM_CLASSES + 1)); ax.set_xticklabels(CLASS_ABBR, rotation=90, fontsize=8)
        ax.set_title(n, loc='left'); ax.yaxis.grid(True, color=GRID)
    fig.suptitle('Spectral index distributions per class (annotated training pixels; whiskers 1.5 IQR, no outliers)',
                 x=0.01, ha='left', fontweight='bold')
    fig.tight_layout(); _save(fig, path)


def class_mean_heatmap(cls_df, names, path):
    piv = cls_df.pivot(index='class_name', columns='feature', values='mean').loc[CLASSES][names]
    z = (piv - piv.mean()) / (piv.std() + 1e-12)
    fig, ax = plt.subplots(figsize=(13, 7))
    im = ax.imshow(z.values, cmap=DIV, norm=TwoSlopeNorm(0, -2.5, 2.5), aspect='auto')
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90)
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(CLASSES)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.03).set_label('class mean, z-score across classes')
    ax.set_title('Class spectral signature: mean of each band / index per class (standardised across classes)', loc='left')
    _save(fig, path)


def feature_panel(raw, feats, lab, names, title, path):
    n = len(names) + 2; cols = 7; rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.7 * rows)); axes = axes.ravel()
    axes[0].imshow(rgb(raw)); axes[0].set_title('RGB (B4,B3,B2)', fontsize=9)
    axes[1].imshow(label_img(lab), cmap=CLASS_CMAP, vmin=0, vmax=NUM_CLASSES, interpolation='nearest'); axes[1].set_title('labels', fontsize=9)
    for j, nm in enumerate(names):
        ax = axes[j + 2]; lim = np.percentile(np.abs(feats[j]), 99) + 1e-6
        ax.imshow(feats[j], cmap=DIV, vmin=-lim, vmax=lim); ax.set_title(f'{nm} (z)', fontsize=9)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[n:]:
        ax.axis('off')
    fig.suptitle(f'Processed input of {title}: {len(names)} standardised feature channels', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout(); _save(fig, path)


# ------------------------------------------------------------------ model internals
def feature_maps(maps, title, path):
    """maps: dict name -> array (C,H,W). Shows channel-mean |activation| and the first 6 channels."""
    names = list(maps)
    fig, axes = plt.subplots(len(names), 7, figsize=(17, 2.5 * len(names)))
    axes = np.atleast_2d(axes)
    for r, n in enumerate(names):
        a = maps[n]
        axes[r, 0].imshow(np.abs(a).mean(0), cmap='magma'); axes[r, 0].set_ylabel(f'{n}\n{a.shape[0]}x{a.shape[1]}x{a.shape[2]}', fontsize=8)
        axes[r, 0].set_title('mean |activation|' if r == 0 else '', fontsize=8)
        for c in range(6):
            if c < a.shape[0]:
                axes[r, c + 1].imshow(a[c], cmap='viridis')
                if r == 0:
                    axes[r, c + 1].set_title(f'channel {c}', fontsize=8)
        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title, x=0.01, ha='left', fontweight='bold'); fig.tight_layout(rect=(0, 0, 1, 0.985)); _save(fig, path)


# ------------------------------------------------------------------ training
def training_curves(df, path, title):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    ax = axes[0]
    ax.plot(df.epoch, df.train_loss, color=SER[0], lw=2, label='train loss')
    ax.plot(df.epoch, df.val_loss, color=SER[1], lw=2, label='val loss (model)')
    if 'val_loss_ema' in df:
        ax.plot(df.epoch, df.val_loss_ema, color=SER[2], lw=2, label='val loss (EMA)')
    ax.set_xlabel('epoch'); ax.set_ylabel('weighted cross-entropy'); ax.legend(frameon=False); ax.yaxis.grid(True, color=GRID)
    ax.set_title('Loss', loc='left')
    ax = axes[1]
    for k, (col, lab) in enumerate([('val_macro_f1', 'macro F1 (model)'), ('val_miou', 'mIoU (model)'),
                                    ('val_macro_f1_ema', 'macro F1 (EMA)'), ('val_miou_ema', 'mIoU (EMA)')]):
        if col in df:
            ax.plot(df.epoch, 100 * df[col], color=SER[k % 2], lw=2, ls='-' if 'ema' in col else ':', label=lab)
    ax.set_xlabel('epoch'); ax.set_ylabel('%'); ax.legend(frameon=False); ax.yaxis.grid(True, color=GRID)
    ax.set_title('Validation macro F1 and mIoU', loc='left')
    ax = axes[2]
    ax.plot(df.epoch, df.lr, color=SER[3], lw=2); ax.set_yscale('log'); ax.set_xlabel('epoch'); ax.set_ylabel('learning rate')
    ax.yaxis.grid(True, color=GRID); ax.set_title('Learning rate', loc='left')
    fig.suptitle(title, x=0.01, ha='left', fontweight='bold'); fig.tight_layout(); _save(fig, path)


# ------------------------------------------------------------------ evaluation
def confusion_heatmaps(cm, path_counts, path_norm, title):
    rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    for mat, path, fmt, lab in [(cm, path_counts, 'count', 'pixels'), (100 * rown, path_norm, 'pct', '% of ground-truth row')]:
        fig, ax = plt.subplots(figsize=(12, 10))
        if fmt == 'count':
            im = ax.imshow(np.log10(mat + 1), cmap=SEQ)
            cb = fig.colorbar(im, ax=ax, fraction=0.04); cb.set_label('log10(pixels + 1)')
        else:
            im = ax.imshow(mat, cmap=SEQ, vmin=0, vmax=100)
            cb = fig.colorbar(im, ax=ax, fraction=0.04); cb.set_label(lab)
        vmax = np.log10(mat.max() + 1) if fmt == 'count' else 100
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                v = mat[i, j]
                if fmt == 'count' and v == 0:
                    continue
                if fmt == 'pct' and v < 0.05:
                    continue
                val = np.log10(v + 1) if fmt == 'count' else v
                txt = f'{int(v):,}' if fmt == 'count' else f'{v:.1f}'
                ax.text(j, i, txt, ha='center', va='center', fontsize=6.5 if fmt == 'count' else 7.5,
                        color='white' if val > 0.6 * vmax else '#191919', fontweight='bold' if i == j else 'normal')
        ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(CLASS_ABBR, rotation=45, ha='right')
        ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(CLASS_ABBR)
        ax.set_xlabel('Predicted'); ax.set_ylabel('Ground truth')
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f'{title} ({"pixel counts" if fmt == "count" else "row-normalised %"})', loc='left')
        _save(fig, path)


def classwise_bars(df, path, title):
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(NUM_CLASSES); w = 0.2
    for k, m in enumerate(['precision', 'recall', 'f1', 'iou']):
        ax.bar(x + (k - 1.5) * w, 100 * df[m].values, w, color=SER[k], label=m.upper() if m == 'iou' else m.capitalize(), zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(CLASS_ABBR, rotation=45, ha='right'); ax.set_ylabel('%'); ax.set_ylim(0, 105)
    ax.yaxis.grid(True, color=GRID); ax.legend(frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.12))
    ax.set_title(title, loc='left', pad=28); _save(fig, path)


def sample_predictions(items, path, title):
    """items: list of (name, raw, label, prediction)."""
    fig, axes = plt.subplots(len(items), 4, figsize=(14, 3.4 * len(items))); axes = np.atleast_2d(axes)
    for r, (n, raw, lab, pred) in enumerate(items):
        axes[r, 0].imshow(rgb(raw)); axes[r, 0].set_ylabel(n, fontsize=9)
        axes[r, 1].imshow(label_img(lab), cmap=CLASS_CMAP, vmin=0, vmax=NUM_CLASSES, interpolation='nearest')
        axes[r, 2].imshow(pred + 1, cmap=CLASS_CMAP, vmin=0, vmax=NUM_CLASSES, interpolation='nearest')
        m = lab >= 0
        err = np.zeros(lab.shape + (3,)); err[m & (pred == lab)] = [0.0, 0.72, 0.58]; err[m & (pred != lab)] = [0.83, 0.24, 0.24]
        err[~m] = [1, 1, 1]
        axes[r, 3].imshow(err)
        acc = (pred[m] == lab[m]).mean() if m.any() else np.nan
        axes[r, 3].set_title(f'annotated px correct: {100 * acc:.1f}%' if m.any() else 'no annotated pixels', fontsize=9)
        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])
    for c, t in enumerate(['RGB (B4,B3,B2)', 'ground truth (sparse)', 'prediction (8x TTA)', 'green = correct, red = wrong']):
        axes[0, c].set_title(t + ('\n' + axes[0, c].get_title() if c == 3 else ''), fontsize=10)
    fig.suptitle(title, x=0.01, ha='left', fontweight='bold'); fig.tight_layout(); _save(fig, path)


# ------------------------------------------------------------------ comparison
def runs_overall_bars(df, path, title, baseline=None):
    metrics = ['oa', 'macro_precision', 'macro_recall', 'macro_f1', 'miou']
    labels = ['OA', 'Macro precision', 'Macro recall', 'Macro F1', 'mIoU']
    fig, ax = plt.subplots(figsize=(12, 5))
    runs = list(df.index); x = np.arange(len(metrics)); w = 0.8 / (len(runs) + 1)
    for k, r in enumerate(runs):
        ax.bar(x + k * w, [100 * df.loc[r, m] for m in metrics], w, color=SER[k % 5], alpha=0.8, label=r, zorder=3)
    mean = [100 * df[m].mean() for m in metrics]; sd = [100 * df[m].std(ddof=1) for m in metrics]
    ax.bar(x + len(runs) * w, mean, w, color='#191919', yerr=sd, capsize=3, label='mean ± std', zorder=3)
    if baseline is not None:
        for j, m in enumerate(metrics):
            if m in baseline:
                ax.plot([x[j] - w / 2, x[j] + (len(runs) + 0.5) * w], [100 * baseline[m]] * 2, color='#d43d3e', ls='--', lw=1.5,
                        label='11-band baseline (mean)' if j == 0 else None)
    ax.set_xticks(x + len(runs) * w / 2); ax.set_xticklabels(labels); ax.set_ylabel('%')
    lo = min(min(100 * df[m].min() for m in metrics), min(mean)) - 10
    ax.set_ylim(max(0, lo), 100); ax.yaxis.grid(True, color=GRID)
    ax.legend(frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.15)); ax.set_title(title, loc='left', pad=30)
    _save(fig, path)


def classwise_runs(per_class, metric, path, title, baseline=None):
    """per_class: array (runs, NUM_CLASSES)."""
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(NUM_CLASSES)
    mean = 100 * per_class.mean(0); sd = 100 * per_class.std(0, ddof=1) if per_class.shape[0] > 1 else np.zeros(NUM_CLASSES)
    ax.bar(x, mean, 0.6, yerr=sd, capsize=3, color=SER[0], zorder=3, label='mean ± std over runs')
    for r in range(per_class.shape[0]):
        ax.scatter(x + (r - 2) * 0.06, 100 * per_class[r], s=12, color='#191919', zorder=4, label='individual runs' if r == 0 else None)
    if baseline is not None:
        ax.scatter(x, 100 * baseline, marker='_', s=400, color='#d43d3e', zorder=5, label='11-band baseline (mean)')
    ax.set_xticks(x); ax.set_xticklabels(CLASS_ABBR, rotation=45, ha='right'); ax.set_ylabel(f'{metric} (%)'); ax.set_ylim(0, 105)
    ax.yaxis.grid(True, color=GRID); ax.legend(frameon=False, ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0))
    ax.set_title(title, loc='left', pad=34); _save(fig, path)


def val_curves_all_runs(dfs, path, col='val_macro_f1_ema', ylabel='validation macro F1 (EMA, %)'):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for k, (r, d) in enumerate(dfs.items()):
        ax.plot(d.epoch, 100 * d[col], color=SER[k % 5], lw=1.8, label=r)
    ax.set_xlabel('epoch'); ax.set_ylabel(ylabel); ax.yaxis.grid(True, color=GRID); ax.legend(frameon=False)
    ax.set_title('Validation curves of all runs', loc='left'); _save(fig, path)
