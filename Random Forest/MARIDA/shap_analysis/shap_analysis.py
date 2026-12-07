# -*- coding: utf-8 -*-
'''
Author: Sumithra S
Email: cb.sc.u4cse23749@cb.students.amrita.edu
SHAP analysis of the MARIDA Random Forest (random_forest/rf_classifier.joblib).

Run from the "Random Forest/MARIDA" folder, after random_forest/train_eval.py has finished:
    python shap_analysis/shap_analysis.py

Reads : outputs/dataset.h5, dataset_si.h5, dataset_glcm.h5  (test split)
        random_forest/rf_classifier.joblib
Writes: shap_analysis/<sub-folders>  (plots, CSVs, report)
'''
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                      # save figures to file, no windows
import matplotlib.pyplot as plt
import shap
from joblib import load
from os.path import dirname as up

# ---------------------------------------------------------------- settings
SAMPLES_PER_CLASS = 1000      # test pixels explained per class (all if a class has fewer)
INTERACTION_PER_CLASS = 100   # pixels per class for interaction values (slow); 0 = skip
TOP_DEPENDENCE = 3            # dependence plots: top-N features per class
TOP_K = [5, 10, 15]           # top-k feature lists saved in Results_and_Reports
SEED = 0
AGG_TO_WATER = ["Mixed Water", "Wakes", "Cloud Shadows", "Waves"]

# ---------------------------------------------------------------- paths
root_path = up(up(os.path.abspath(__file__)))          # repo root
out_path = os.path.join(root_path, 'outputs')
shap_root = up(os.path.abspath(__file__))              # shap_analysis/ (results go in its sub-folders)
model_path = os.path.join(root_path, 'random_forest', 'rf_classifier.joblib')

DIRS = {k: os.path.join(shap_root, k) for k in [
    'Global_Feature_Importance', 'Class_Wise_Analysis', 'Summary_Plots', 'Dependence_Plots',
    'Individual_Predictions', 'Feature_Interactions', 'Results_and_Reports']}
for d in DIRS.values():
    os.makedirs(d, exist_ok=True)

sys.path.append(os.path.join(root_path, 'utils'))
from assets import rf_features


def safe(name):
    return name.replace(' ', '_').replace('/', '-')


def save(fig_dir, name):
    plt.savefig(os.path.join(DIRS[fig_dir], name), dpi=200, bbox_inches='tight')
    plt.close('all')


# load test data (same merge as train_eval.py)
keys = ['Date', 'Tile', 'Image', 'XCoords', 'YCoords']
df = pd.read_hdf(os.path.join(out_path, 'dataset.h5'), 'test')
df = df.merge(pd.read_hdf(os.path.join(out_path, 'dataset_si.h5'), 'test'), on=keys, suffixes=('', '_si'))
df = df.merge(pd.read_hdf(os.path.join(out_path, 'dataset_glcm.h5'), 'test'), on=keys, suffixes=('', '_glcm'))
for c in AGG_TO_WATER:
    df.loc[df['Class'] == c, 'Class'] = 'Marine Water'

# stratified sample: up to SAMPLES_PER_CLASS pixels of each class
df = (df.groupby('Class', group_keys=False)
        .apply(lambda g: g.sample(min(len(g), SAMPLES_PER_CLASS), random_state=SEED))
        .reset_index(drop=True))

X = df[rf_features].values                  # original feature values (used for plot axes/colours)
y = df['Class'].values
print('Pixels explained per class:\n', df['Class'].value_counts().to_string())

# model + SHAP values
pipe = load(model_path)
scaler, rf = pipe.named_steps['scaler'], pipe.named_steps['rf']
classes = list(rf.classes_)
X_scaled = scaler.transform(X)              # what the RF actually sees
y_pred = pipe.predict(X)

explainer = shap.TreeExplainer(rf)
print('Computing SHAP values ...')
sv = explainer.shap_values(X_scaled)
sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv     # -> (pixels, features, classes)
base = np.array(explainer.expected_value).reshape(-1)

np.savez_compressed(os.path.join(DIRS['Results_and_Reports'], 'shap_values.npz'),
                    shap_values=sv, base_values=base, X=X, y_true=y, y_pred=y_pred,
                    classes=np.array(classes), features=np.array(rf_features))
df[keys + ['Class']].assign(Predicted=y_pred).to_csv(
    os.path.join(DIRS['Results_and_Reports'], 'explained_pixels.csv'), index=False)

# global feature importance
abs_mean = np.abs(sv).mean(axis=0)                          # (features, classes)
glob_imp = pd.Series(abs_mean.mean(axis=1), index=rf_features).sort_values(ascending=False)
glob_imp.rename('mean_abs_shap').to_csv(os.path.join(DIRS['Global_Feature_Importance'], 'global_importance.csv'))

plt.figure(figsize=(7, 8))
glob_imp[::-1].plot.barh(color='steelblue')
plt.xlabel('mean |SHAP value| (averaged over classes)')
plt.title('Global feature importance')
save('Global_Feature_Importance', 'global_importance_bar.png')

shap.summary_plot([sv[:, :, k] for k in range(len(classes))], X, feature_names=rf_features,
                  class_names=classes, plot_type='bar', max_display=len(rf_features), show=False)
save('Global_Feature_Importance', 'global_importance_stacked_by_class.png')

# top-k features (global ranking): one CSV + one bar chart per k
for k in TOP_K:
    top = glob_imp.head(k)
    pd.DataFrame({'rank': range(1, len(top) + 1), 'feature': top.index, 'mean_abs_shap': top.values}).to_csv(
        os.path.join(DIRS['Results_and_Reports'], f'top_{k}_features.csv'), index=False)
    plt.figure(figsize=(7, 0.35 * k + 1.5))
    top[::-1].plot.barh(color='steelblue')
    plt.xlabel('mean |SHAP value| (averaged over classes)')
    plt.title(f'Top {k} features')
    save('Results_and_Reports', f'top_{k}_features.png')

# class-wise analysis
cls_imp = pd.DataFrame(abs_mean, index=rf_features, columns=classes)
cls_imp.to_csv(os.path.join(DIRS['Class_Wise_Analysis'], 'classwise_importance.csv'))

plt.figure(figsize=(12, 9))
plt.imshow(cls_imp.values, aspect='auto', cmap='viridis')
plt.colorbar(label='mean |SHAP value|')
plt.xticks(range(len(classes)), classes, rotation=45, ha='right')
plt.yticks(range(len(rf_features)), rf_features)
plt.title('Class-wise feature importance')
save('Class_Wise_Analysis', 'classwise_importance_heatmap.png')

for k, c in enumerate(classes):
    s = cls_imp[c].sort_values()
    plt.figure(figsize=(7, 8))
    s.plot.barh(color='darkorange')
    plt.xlabel('mean |SHAP value|')
    plt.title(f'Feature importance: {c}')
    save('Class_Wise_Analysis', f'importance_{safe(c)}.png')

for k, c in enumerate(classes):
    shap.summary_plot(sv[:, :, k], X, feature_names=rf_features, max_display=len(rf_features), show=False)
    plt.title(f'SHAP summary: {c}')
    save('Summary_Plots', f'summary_{safe(c)}.png')

for k, c in enumerate(classes):
    for f in cls_imp[c].sort_values(ascending=False).index[:TOP_DEPENDENCE]:
        shap.dependence_plot(f, sv[:, :, k], X, feature_names=rf_features, show=False)
        plt.title(f'{c}: {f}')
        save('Dependence_Plots', f'dependence_{safe(c)}_{f}.png')

rows = []
for k, c in enumerate(classes):
    idx = np.where((y == c) & (y_pred == c))[0]             # prefer a correctly classified pixel
    if len(idx) == 0:
        idx = np.where(y == c)[0]
    if len(idx) == 0:
        continue
    i = idx[0]
    p = classes.index(y_pred[i])
    expl = shap.Explanation(values=sv[i, :, p], base_values=base[p], data=X[i], feature_names=rf_features)
    shap.plots.waterfall(expl, max_display=15, show=False)
    plt.title(f'True: {c} | Predicted: {y_pred[i]}')
    save('Individual_Predictions', f'waterfall_{safe(c)}.png')
    rows.append({**df.loc[i, keys].to_dict(), 'True': c, 'Predicted': y_pred[i]})
pd.DataFrame(rows).to_csv(os.path.join(DIRS['Individual_Predictions'], 'selected_pixels.csv'), index=False)

top_pairs = None
if INTERACTION_PER_CLASS > 0:
    sub = df.groupby('Class', group_keys=False).apply(
        lambda g: g.sample(min(len(g), INTERACTION_PER_CLASS), random_state=SEED)).index.values
    print(f'Computing SHAP interaction values on {len(sub)} pixels (slow) ...')
    iv = explainer.shap_interaction_values(X_scaled[sub])
    iv = np.stack(iv, axis=-1) if isinstance(iv, list) else iv  # -> (pixels, f, f, classes)
    inter = np.abs(iv).mean(axis=(0, 3))                        # (f, f)
    inter_df = pd.DataFrame(inter, index=rf_features, columns=rf_features)
    inter_df.to_csv(os.path.join(DIRS['Feature_Interactions'], 'interaction_matrix.csv'))

    off = inter_df.where(~np.eye(len(rf_features), dtype=bool))  # off-diagonal = interactions
    top_pairs = (off.where(np.triu(np.ones(off.shape, dtype=bool), 1)).stack()
                    .sort_values(ascending=False).head(15).rename('mean_abs_interaction'))
    top_pairs.to_csv(os.path.join(DIRS['Feature_Interactions'], 'top_interaction_pairs.csv'))

    plt.figure(figsize=(11, 9))
    plt.imshow(off.fillna(0).values, cmap='magma')
    plt.colorbar(label='mean |SHAP interaction value|')
    plt.xticks(range(len(rf_features)), rf_features, rotation=90)
    plt.yticks(range(len(rf_features)), rf_features)
    plt.title('Feature interactions (off-diagonal, averaged over classes)')
    save('Feature_Interactions', 'interaction_heatmap.png')

# which features support / oppose each class (mean signed SHAP) -> Class_Wise_Analysis/class_drivers_table.*
sys.path.append(shap_root)
from class_drivers import run as class_drivers_run
drivers = class_drivers_run(sv, y, classes, rf_features, out=DIRS['Class_Wise_Analysis'])

with open(os.path.join(DIRS['Results_and_Reports'], 'shap_report.txt'), 'w', encoding='utf-8') as fh:
    fh.write('SHAP analysis - MARIDA Random Forest (test set)\n')
    fh.write('=' * 50 + '\n\n')
    fh.write(f'Pixels explained: {len(df)}  (up to {SAMPLES_PER_CLASS} per class, seed {SEED})\n')
    fh.write(f'Accuracy on these pixels: {(y == y_pred).mean():.3f}\n\n')
    fh.write('Pixels per class:\n' + df['Class'].value_counts().to_string() + '\n\n')
    for k in TOP_K:
        fh.write(f'Top {k} features (global mean |SHAP|):\n' + glob_imp.head(k).to_string() + '\n\n')
    for k in TOP_K:
        fh.write(f'Top {k} features per class:\n')
        for c in classes:
            fh.write(f'  {c}: ' + ', '.join(cls_imp[c].sort_values(ascending=False).index[:k]) + '\n')
        fh.write('\n')
    fh.write('Features that support / oppose each class (mean signed SHAP, percentage points):\n')
    for _, r in drivers.iterrows():
        fh.write(f'  {r["Class"]}\n    supports: {r.iloc[2]}\n    opposes : {r.iloc[3]}\n')
    fh.write('\n')
    if top_pairs is not None:
        fh.write('\nTop 15 feature interactions:\n' + top_pairs.to_string() + '\n')

print('Done. Results in', shap_root)
