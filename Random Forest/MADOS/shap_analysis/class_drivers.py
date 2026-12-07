# -*- coding: utf-8 -*-
'''
Author: Sumithra S
Description: class_drivers.py builds the "which features support / oppose each class"
             table from the RF SHAP values (mean SIGNED SHAP per class).

For every class c: take the explained pixels (SHAP_SPLIT, default val) whose true class is c, and average the SHAP
values of the model's class-c output. A positive mean means the feature pushes those
pixels TOWARDS c (supports it); a negative mean means it pushes them AWAY from c (opposes it).

RF SHAP values (TreeExplainer) are in probability units (share of tree votes); the table
shows them in percentage points (pp), e.g. +5.0 pp = the feature raises P(class) by 5 points
on average.

Runs automatically at the end of shap_analysis.py, or on the saved SHAP values:
    python shap_analysis/class_drivers.py

Reads : shap_analysis/Results_and_Reports/shap_values.npz
Writes: shap_analysis/Class_Wise_Analysis/
          class_drivers_table.md / .csv        support / oppose table per class
          classwise_mean_signed_shap.csv        mean signed SHAP (pp), features x classes
          classwise_mean_signed_shap_heatmap.png
'''
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from os.path import dirname as up

shap_root = up(os.path.abspath(__file__))
npz_path = os.path.join(shap_root, 'Results_and_Reports', 'shap_values.npz')
out_dir = os.path.join(shap_root, 'Class_Wise_Analysis')

MAX_SUPPORT = 4          # at most this many supporting features per class
MAX_OPPOSE = 3           # at most this many opposing features per class
MIN_SHARE = 0.25         # supporting: list only if mean >= 25% of the class's largest |mean|
MIN_OPPOSE_PP = 0.5      # opposing: list only if mean <= -0.5 pp (negatives are small for an accurate RF)

# Sentinel-2 band names for the 11 reflectance features (indices / textures keep their names)
BAND_NAMES = {'nm440': 'B1', 'nm490': 'B2', 'nm560': 'B3', 'nm665': 'B4', 'nm705': 'B5',
              'nm740': 'B6', 'nm783': 'B7', 'nm842': 'B8', 'nm865': 'B8A',
              'nm1600': 'B11', 'nm2200': 'B12'}

INK, INK2 = '#191919', '#666666'
DIVERGING = LinearSegmentedColormap.from_list('div', ['#f47230', '#efefef', '#257de0'])  # oppose / 0 / support


def display_name(f):
    return BAND_NAMES.get(f, f)


def mean_signed_shap(sv, y_true, classes, features):
    '''(features x classes) mean signed SHAP of output c over pixels whose true class is c, in pp.'''
    cols = {}
    for k, c in enumerate(classes):
        m = y_true == c
        cols[c] = sv[m, :, k].mean(axis=0) * 100 if m.any() else np.full(len(features), np.nan)
    return pd.DataFrame(cols, index=[display_name(f) for f in features])


def pick(series, sign, max_n):
    s = series.dropna()
    ref = s.abs().max()
    s = s[s > 0].sort_values(ascending=False) if sign > 0 else s[s < 0].sort_values()
    s = s[s.abs() >= (MIN_SHARE * ref if sign > 0 else MIN_OPPOSE_PP)].head(max_n)
    return ', '.join(f'{f} ({v:+.2f})' for f, v in s.items()) or 'none'


def build_table(signed, counts):
    return pd.DataFrame({
        'Class': signed.columns,
        'Pixels': [int(counts.get(c, 0)) for c in signed.columns],
        'Features that most support the class': [pick(signed[c], +1, MAX_SUPPORT) for c in signed.columns],
        'Features that oppose it': [pick(signed[c], -1, MAX_OPPOSE) for c in signed.columns],
    })


def plot_heatmap(signed, path, split):
    vals = signed.values
    lim = max(np.nanmax(np.abs(vals)), 1e-6)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    n_r, n_c = vals.shape
    fig, ax = plt.subplots(figsize=(0.95 * n_c + 3.5, 0.36 * n_r + 2.2))
    im = ax.imshow(vals, cmap=DIVERGING, norm=norm, aspect='auto')
    for i in range(n_r):
        for j in range(n_c):
            v = vals[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f'{v:+.1f}', ha='center', va='center', fontsize=6.5,
                    color='white' if abs(norm(v) - 0.5) > 0.35 else INK)
    ax.set_xticks(range(n_c), signed.columns, rotation=40, ha='right')
    ax.set_yticks(range(n_r), signed.index)
    ax.set_xticks(np.arange(n_c + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_r + 1) - 0.5, minor=True)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='both', length=0, colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f'Random Forest (MADOS {split}): mean signed SHAP per class\n'
                 'blue = pushes pixels of that class towards it, orange = away from it',
                 loc='left', fontsize=10, fontweight='bold', color=INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.set_label('Mean SHAP (percentage points of class probability)', color=INK2)
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close('all')


def write_markdown(table, path, split):
    lines = [
        '# Random Forest (MADOS): features that support / oppose each class',
        '',
        f'Mean **signed** SHAP value of the class output over the {split} pixels of that class, in percentage',
        'points (pp) of predicted class probability. Positive = pushes the pixel towards the class,',
        f'negative = away from it. Up to {MAX_SUPPORT} supporting features (each at least {int(MIN_SHARE * 100)}% of the '
        "class's largest value)",
        f'and up to {MAX_OPPOSE} opposing features (mean below -{MIN_OPPOSE_PP} pp) are listed. "none" = no feature, on average,',
        'pushes pixels of that class away from it. Bands: B1 = 440 nm, B2 = 490, B3 = 560, B4 = 665, B5 = 705, B6 = 740,',
        'B7 = 783, B8 = 842, B8A = 865, B11 = 1600, B12 = 2200 nm (MADOS band centres differ by a few nm; feature names kept',
        'identical to the MARIDA RF). Other names are spectral indices or GLCM textures.',
        '',
        '| ' + ' | '.join(table.columns) + ' |',
        '|' + '---|' * len(table.columns),
    ]
    for _, r in table.iterrows():
        lines.append('| ' + ' | '.join(str(v) for v in r.values) + ' |')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def run(sv, y_true, classes, features, out=out_dir, split='val'):
    '''sv: (pixels, features, classes) SHAP values; y_true: true class per pixel.'''
    os.makedirs(out, exist_ok=True)
    classes, features, y_true = list(classes), list(features), np.asarray(y_true)
    signed = mean_signed_shap(sv, y_true, classes, features)
    signed.round(4).to_csv(os.path.join(out, 'classwise_mean_signed_shap.csv'))
    table = build_table(signed, pd.Series(y_true).value_counts())
    table.to_csv(os.path.join(out, 'class_drivers_table.csv'), index=False)
    write_markdown(table, os.path.join(out, 'class_drivers_table.md'), split)
    plot_heatmap(signed, os.path.join(out, 'classwise_mean_signed_shap_heatmap.png'), split)
    return table


if __name__ == '__main__':
    z = np.load(npz_path, allow_pickle=True)
    split = str(z['split']) if 'split' in z.files else 'val'
    t = run(z['shap_values'], z['y_true'], z['classes'], z['features'], split=split)
    pd.set_option('display.max_colwidth', None)
    pd.set_option('display.width', 250)
    print(t.to_string(index=False))
    print(f'\nSaved in {out_dir}')
