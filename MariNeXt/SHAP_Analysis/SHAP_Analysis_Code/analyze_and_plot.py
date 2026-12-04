"""
Aggregate the exact-SHAP results of shap_exact_worker.py and produce every figure / table
of the SHAP_Analysis folder.

Usage: python analyze_and_plot.py RESULTS_DIR OUT_ROOT SELECTED_CSV VALIDATION_CM.npy
"""
import os, sys, glob, itertools, json, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import FancyArrow, Polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from marinext_numpy import BAND_SHORT, BAND_NAMES, WAVELENGTHS, CLASS_NAMES, resize_bilinear
from shap_exact_worker import coalition_matrices, PAIRS

RES, OUT, SEL_CSV, VAL_CM = sys.argv[1:5]
M, K = 11, 15
NATIVE_RES = [60, 10, 10, 10, 20, 20, 20, 10, 20, 20, 20]
DIRS = {k: os.path.join(OUT, k) for k in ['Global_Feature_Importance', 'Class_Wise_Analysis',
        'Summary_Plots', 'Dependence_Plots', 'Individual_Predictions', 'Feature_Interactions',
        'Results_and_Reports']}
for d in DIRS.values():
    os.makedirs(d, exist_ok=True)

# ----------------------------------------------------------------- style / colours
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 12, 'axes.titleweight': 'bold',
    'axes.labelsize': 10.5, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5, 'legend.fontsize': 9,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666',
    'axes.labelcolor': '#191919', 'xtick.color': '#444444', 'ytick.color': '#444444',
    'text.color': '#191919', 'axes.grid': False, 'figure.dpi': 100, 'savefig.dpi': 300,
    'savefig.bbox': 'tight', 'pdf.fonttype': 42})
POS, NEG = '#d43d3e', '#257de0'                    # pushes class score up / down (red / blue)
SER = ['#257de0', '#f47230', '#00b894']            # validated categorical slots 1-3
GRID = '#e6e6e6'
DIV = LinearSegmentedColormap.from_list('div', ['#0e3d7e', '#257de0', '#9dc8f7', '#efefef',
                                                '#f5a3a3', '#d43d3e', '#8a1c1d'])
SEQ = LinearSegmentedColormap.from_list('seq', ['#f4f8fd', '#cce3fd', '#84b9f3', '#338ced',
                                                '#1b64be', '#0e3d7e'])
FVAL = LinearSegmentedColormap.from_list('fval', ['#257de0', '#b9b9c9', '#d43d3e'])  # low -> high
CLASS_CMAP = matplotlib.colors.ListedColormap(
    ['#7f7f7f', '#1f2d86', '#2e8b57', '#9acd32', '#8b4513', '#ffffff', '#000000', '#1e90ff',
     '#ff8c00', '#ffd700', '#40e0d0', '#ee82ee', '#ff1493', '#dc143c', '#a0522d', '#8b0000'])


def save(fig, folder, name):
    for ext in ('png',):
        fig.savefig(os.path.join(DIRS[folder], f'{name}.{ext}'))
    plt.close(fig)


def hgrid(ax):
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)


# ----------------------------------------------------------------- load
files = sorted(glob.glob(os.path.join(RES, '*.npz')))
sel = pd.read_csv(SEL_CSV)
order = {p: i for i, p in enumerate(sel['patch'])}
files = sorted(files, key=lambda f: order.get(os.path.basename(f)[:-4], 999))
P = [dict(np.load(f)) for f in files]
names = [str(p['name']) for p in P]
print('patches:', len(P))

lab = np.concatenate([p['label'] for p in P]).astype(int)
pred = np.concatenate([p['pred'] for p in P]).astype(int)
raw = np.concatenate([p['raw'] for p in P])
phiL = np.concatenate([p['phi_logit'] for p in P])            # (n,15,11)
phiP = np.concatenate([p['phi_prob'] for p in P])
inter = np.concatenate([p['inter_true_logit'] for p in P])     # (n,11,11)
base = np.concatenate([p['base_logit'] for p in P])            # (n,15)
full = np.concatenate([p['full_logit'] for p in P])
pid = np.concatenate([np.full(len(p['label']), i) for i, p in enumerate(P)])
py = np.concatenate([p['pix_y'] for p in P]); px = np.concatenate([p['pix_x'] for p in P])
n = len(lab); ar = np.arange(n)
phi_t = phiL[ar, lab]                                         # true-class logit SHAP (n,11)
phiP_t = phiP[ar, lab]
softmax = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
prob_full = softmax(full); prob_base = softmax(base)
classes = [c for c in range(K) if (lab == c).sum() > 0]
cnt = np.array([(lab == c).sum() for c in range(K)])
rank_pct = np.zeros_like(raw)                                  # feature value colour = percentile within band
for b in range(M):
    rank_pct[:, b] = pd.Series(raw[:, b]).rank(pct=True).values

# ----------------------------------------------------------------- validation numbers
masks, Cm, Dm = coalition_matrices()
val_rows = []
for p in P:
    eff = np.abs(p['phi_logit'].sum(2) - (p['full_logit'] - p['base_logit'])).max()
    sp = softmax(p['full_logit']) - softmax(p['base_logit'])
    effp = np.abs(p['phi_prob'].sum(2) - sp).max()
    m = resize_bilinear(p['phi_map_low'].reshape(M * K, 60, 60).transpose(1, 2, 0)[None], 240, 240)[0]
    mp = m[p['pix_y'], p['pix_x']].reshape(-1, M, K).transpose(0, 2, 1)
    lt = p['label'].astype(int)
    rows = np.abs(p['inter_true_logit'].sum(2) - p['phi_logit'][np.arange(len(lt)), lt]).max()
    lm = p['label_map']; pm = p['pred_map']; a = lm >= 0
    val_rows.append(dict(patch=str(p['name']), sampled_pixels=len(lt), annotated_pixels=int(a.sum()),
                         pixel_accuracy_all_annotated=float((pm[a] == lm[a]).mean()),
                         max_efficiency_error_logit=float(eff), max_efficiency_error_prob=float(effp),
                         max_map_vs_pixel_error=float(np.abs(mp - p['phi_logit']).max()),
                         max_interaction_row_sum_error=float(rows)))
val_df = pd.DataFrame(val_rows)
val_df.to_csv(os.path.join(DIRS['Results_and_Reports'], 'shap_validation_checks.csv'), index=False)

# ----------------------------------------------------------------- core tables
mean_abs_c = np.array([np.abs(phi_t[lab == c]).mean(0) if cnt[c] else np.full(M, np.nan) for c in range(K)])
mean_sig_c = np.array([phi_t[lab == c].mean(0) if cnt[c] else np.full(M, np.nan) for c in range(K)])
se_sig_c = np.array([phi_t[lab == c].std(0) / np.sqrt(max(cnt[c], 1)) if cnt[c] else np.full(M, np.nan) for c in range(K)])
mean_absP_c = np.array([np.abs(phiP_t[lab == c]).mean(0) if cnt[c] else np.full(M, np.nan) for c in range(K)])
glob_imp = np.nanmean(mean_abs_c, 0)                           # macro (class-balanced)
glob_impP = np.nanmean(mean_absP_c, 0)
pooled_imp = np.abs(phi_t).mean(0)

# cluster (patch) bootstrap CI for macro importance
rng = np.random.default_rng(0)
boot = []
for _ in range(1000):
    ps = rng.integers(0, len(P), len(P))
    idx = np.concatenate([np.flatnonzero(pid == q) for q in ps])
    l = lab[idx]; f = np.abs(phi_t[idx])
    boot.append(np.nanmean([f[l == c].mean(0) for c in classes if (l == c).any()], 0))
boot = np.array(boot)
ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5], axis=0)
gorder = np.argsort(-glob_imp)                                  # most important first

gdf = pd.DataFrame({'band': BAND_SHORT, 'wavelength_nm': WAVELENGTHS, 'native_resolution_m': NATIVE_RES,
                    'macro_mean_abs_shap_logit': glob_imp, 'ci95_low': ci_lo, 'ci95_high': ci_hi,
                    'pooled_mean_abs_shap_logit': pooled_imp, 'macro_mean_abs_shap_probability': glob_impP})
gdf['rank_logit'] = gdf['macro_mean_abs_shap_logit'].rank(ascending=False).astype(int)
gdf['rank_probability'] = gdf['macro_mean_abs_shap_probability'].rank(ascending=False).astype(int)
gdf['share_of_total_pct'] = 100 * glob_imp / glob_imp.sum()
gdf.sort_values('rank_logit').to_csv(os.path.join(DIRS['Global_Feature_Importance'], 'global_feature_importance.csv'), index=False)

cn = [CLASS_NAMES[c] for c in range(K)]
pd.DataFrame(mean_sig_c, index=cn, columns=BAND_SHORT).assign(n_pixels=cnt).to_csv(
    os.path.join(DIRS['Class_Wise_Analysis'], 'classwise_mean_signed_shap_logit.csv'))
pd.DataFrame(mean_abs_c, index=cn, columns=BAND_SHORT).assign(n_pixels=cnt).to_csv(
    os.path.join(DIRS['Class_Wise_Analysis'], 'classwise_mean_abs_shap_logit.csv'))
pd.DataFrame(mean_absP_c, index=cn, columns=BAND_SHORT).assign(n_pixels=cnt).to_csv(
    os.path.join(DIRS['Class_Wise_Analysis'], 'classwise_mean_abs_shap_probability.csv'))

# pixel-level table
pix_df = pd.DataFrame({'patch': [names[i] for i in pid], 'row': py, 'col': px,
                       'true_class': [CLASS_NAMES[c] for c in lab], 'predicted_class': [CLASS_NAMES[c] for c in pred],
                       'correct': lab == pred, 'p_true_class': prob_full[ar, lab],
                       'base_logit_true': base[ar, lab], 'output_logit_true': full[ar, lab]})
for b in range(M):
    pix_df[f'refl_{BAND_SHORT[b]}'] = raw[:, b]
for b in range(M):
    pix_df[f'shap_logit_{BAND_SHORT[b]}'] = phi_t[:, b]
for b in range(M):
    pix_df[f'shap_prob_{BAND_SHORT[b]}'] = phiP_t[:, b]
pix_df.to_csv(os.path.join(DIRS['Results_and_Reports'], 'shap_values_pixels_true_class.csv'), index=False, float_format='%.6g')
np.savez_compressed(os.path.join(DIRS['Results_and_Reports'], 'shap_values_all_classes.npz'),
                    patch=np.array(names)[pid], row=py, col=px, label=lab, pred=pred, reflectance=raw,
                    shap_logit=phiL, shap_prob=phiP, shap_interaction_true_logit=inter,
                    base_logit=base, output_logit=full, band_names=np.array(BAND_SHORT),
                    class_names=np.array(CLASS_NAMES))

# ================================================================= GLOBAL
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw=dict(wspace=0.35))
ax = axes[0]
o = gorder[::-1]
ax.barh(range(M), glob_imp[o], color=SER[0], height=0.62, zorder=3)
ax.errorbar(glob_imp[o], range(M), xerr=[glob_imp[o] - ci_lo[o], ci_hi[o] - glob_imp[o]], fmt='none',
            ecolor='#191919', elinewidth=1, capsize=2.5, zorder=4)
ax.set_yticks(range(M)); ax.set_yticklabels([BAND_NAMES[i] for i in o])
ax.set_xlabel('mean |SHAP value| (true-class logit)'); hgrid(ax)
ax.set_title('Global band importance (logit space)', loc='left')
for i, b in enumerate(o):
    ax.text(ci_hi[b] + 0.01 * glob_imp.max(), i, f'{glob_imp[b]:.2f}', va='center', fontsize=8.5, color='#444444')
ax = axes[1]
o2 = np.argsort(glob_impP)
ax.barh(range(M), 100 * glob_impP[o2], color=SER[1], height=0.62, zorder=3)
ax.set_yticks(range(M)); ax.set_yticklabels([BAND_NAMES[i] for i in o2])
ax.set_xlabel('mean |SHAP value| (true-class probability, percentage points)'); hgrid(ax)
ax.set_title('Global band importance (probability space)', loc='left')
for i, b in enumerate(o2):
    ax.text(100 * glob_impP[b] * 1.01, i, f'{100 * glob_impP[b]:.1f}', va='center', fontsize=8.5, color='#444444')
fig.text(0.01, -0.06, f'Class-balanced mean over {len(classes)} classes, {n:,} annotated pixels from {len(P)} validation patches. '
         'Error bars: 95% patch-level bootstrap CI (1000 resamples).', fontsize=8.5, color='#666666')
save(fig, 'Global_Feature_Importance', 'global_feature_importance_bar')

# spectral profile
fig, ax = plt.subplots(figsize=(8.5, 4.2))
wl = np.array(WAVELENGTHS)
ax.fill_between(wl, ci_lo, ci_hi, color=SER[0], alpha=0.15, lw=0, label='95% bootstrap CI')
ax.plot(wl, glob_imp, '-o', color=SER[0], lw=2, ms=7, mec='white', mew=1.5, label='mean |SHAP| (logit)')
for b in range(M):
    ax.annotate(BAND_SHORT[b], (wl[b], glob_imp[b]), textcoords='offset points', xytext=(0, 9), ha='center', fontsize=8.5)
for lo, hi, txt in [(400, 700, 'visible'), (700, 900, 'red-edge / NIR'), (1500, 2300, 'SWIR')]:
    ax.axvspan(lo, hi, color='#f2f2f2', zorder=0)
    ax.text((lo + hi) / 2, ax.get_ylim()[1] * 0.02 if False else 0, '', fontsize=8)
ax.set_xscale('log'); ax.set_xticks([450, 550, 665, 800, 1000, 1610, 2190])
ax.set_xticklabels(['450', '550', '665', '800', '1000', '1610', '2190'])
ax.set_xlabel('Sentinel-2 band centre wavelength (nm, log scale)'); ax.set_ylabel('mean |SHAP value|')
ax.set_ylim(0, ci_hi.max() * 1.2)
for lo, hi, txt in [(400, 700, 'Visible'), (700, 900, 'Red-edge / NIR'), (1500, 2300, 'SWIR')]:
    ax.text(np.sqrt(lo * hi), ci_hi.max() * 1.13, txt, ha='center', fontsize=9, color='#666666')
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper right', bbox_to_anchor=(1, 0.9))
ax.set_title('Spectral profile of MariNeXt band importance', loc='left')
save(fig, 'Global_Feature_Importance', 'spectral_importance_profile')

# importance by native resolution
res_share = gdf.groupby('native_resolution_m')['macro_mean_abs_shap_logit'].agg(['sum', 'count'])
res_share['share_pct'] = 100 * res_share['sum'] / res_share['sum'].sum()
res_share['mean_per_band'] = res_share['sum'] / res_share['count']
res_share.to_csv(os.path.join(DIRS['Global_Feature_Importance'], 'importance_by_native_resolution.csv'))

# rank stability (region-level exact Shapley per patch x class)
reg_rows = []
reg_phi = {}  # (patch, class) -> phi (logit), phi_prob, I_pairs
for i, p in enumerate(P):
    for c in range(K):
        v = p['V_reg_logit'][:, c].astype(np.float64)
        if np.isnan(v).any():
            continue
        vp = p['V_reg_prob'][:, c].astype(np.float64)
        f, fp, I = Cm.T @ v, Cm.T @ vp, Dm.T @ v
        reg_phi[(i, c)] = (f, fp, I, v, vp)
        reg_rows.append(dict(patch=names[i], cls=CLASS_NAMES[c], n_pixels=int((p['label_map'] == c).sum()),
                             base_logit=v[0], full_logit=v[-1], base_prob=vp[0], full_prob=vp[-1],
                             **{f'shap_logit_{BAND_SHORT[b]}': f[b] for b in range(M)},
                             **{f'shap_prob_{BAND_SHORT[b]}': fp[b] for b in range(M)}))
reg_df = pd.DataFrame(reg_rows)
reg_df.to_csv(os.path.join(DIRS['Class_Wise_Analysis'], 'region_level_exact_shap_per_patch_class.csv'), index=False)
ranks = np.array([pd.Series(np.abs(r[0])).rank(ascending=False).values for r in reg_phi.values()])
fig, ax = plt.subplots(figsize=(9, 4.4))
bp = ax.boxplot([ranks[:, b] for b in gorder], positions=range(M), widths=0.55, patch_artist=True,
                medianprops=dict(color='#191919', lw=1.5), whiskerprops=dict(color='#666666'),
                capprops=dict(color='#666666'), flierprops=dict(marker='o', ms=3, mfc='#9c9c9c', mec='none'))
for b_ in bp['boxes']:
    b_.set_facecolor('#b6d5f8'); b_.set_edgecolor('#1b64be')
ax.set_xticks(range(M)); ax.set_xticklabels([BAND_SHORT[b] for b in gorder])
ax.invert_yaxis(); ax.set_yticks([1, 3, 5, 7, 9, 11]); ax.set_ylabel('importance rank (1 = most important)')
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title(f'Stability of band ranking across {len(ranks)} patch × class regions', loc='left')
ax.set_xlabel('band (ordered by global importance)')
save(fig, 'Global_Feature_Importance', 'band_rank_stability_boxplot')

# ================================================================= CLASS-WISE
cls_rows = [c for c in classes]
ylab = [f'{CLASS_NAMES[c]} (n={cnt[c]})' for c in cls_rows]


def heat(mat, title, fname, cmap, norm, fmt, cbar_label, folder='Class_Wise_Analysis', xl=None, yl=None):
    fig, ax = plt.subplots(figsize=(11, 0.42 * mat.shape[0] + 1.8))
    im = ax.imshow(mat, cmap=cmap, norm=norm, aspect='auto')
    ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels(xl or [BAND_SHORT[b] for b in range(M)])
    ax.set_yticks(range(mat.shape[0])); ax.set_yticklabels(yl or ylab)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isnan(val):
                continue
            rgba = cmap(norm(val)); lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(j, i, fmt(val), ha='center', va='center', fontsize=7.8, color='white' if lum < 0.5 else '#191919')
    ax.set_xticks(np.arange(-.5, mat.shape[1]), minor=True); ax.set_yticks(np.arange(-.5, mat.shape[0]), minor=True)
    ax.grid(which='minor', color='white', lw=1.5); ax.tick_params(which='minor', length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label(cbar_label); cb.outline.set_visible(False)
    ax.set_title(title, loc='left')
    save(fig, folder, fname)


lim = np.nanmax(np.abs(mean_sig_c[cls_rows]))
heat(mean_sig_c[cls_rows], 'Mean signed SHAP value of each band for the true-class logit',
     'classwise_signed_shap_heatmap', DIV, TwoSlopeNorm(0, -lim, lim), lambda v: f'{v:+.2f}',
     'mean SHAP (red: supports class, blue: opposes)')
share = mean_abs_c[cls_rows] / mean_abs_c[cls_rows].sum(1, keepdims=True) * 100
heat(share, 'Relative band importance within each class (share of total |SHAP|, %)',
     'classwise_importance_share_heatmap', SEQ, Normalize(0, np.nanmax(share)), lambda v: f'{v:.0f}', '% of class total |SHAP|')

# region-level probability attribution
reg_mat = np.full((K, M), np.nan)
for c in cls_rows:
    fs = [v[1] for (i, cc), v in reg_phi.items() if cc == c]
    if fs:
        reg_mat[c] = np.mean(fs, 0) * 100
lim2 = np.nanmax(np.abs(reg_mat[cls_rows]))
heat(reg_mat[cls_rows], 'Region-level exact SHAP: mean class probability over the annotated region (pp)',
     'region_level_probability_shap_heatmap', DIV, TwoSlopeNorm(0, -lim2, lim2), lambda v: f'{v:+.1f}',
     'SHAP (percentage points of mean probability)',
     yl=[f'{CLASS_NAMES[c]} ({sum(1 for (i, cc) in reg_phi if cc == c)} patches)' for c in cls_rows])

# small multiples
nr = math.ceil(len(cls_rows) / 3)
fig, axes = plt.subplots(nr, 3, figsize=(13, 2.6 * nr), sharex=False)
axes = axes.ravel()
for k, c in enumerate(cls_rows):
    ax = axes[k]; v = mean_sig_c[c]; e = 1.96 * se_sig_c[c]
    o = np.argsort(np.abs(v))
    ax.barh(range(M), v[o], color=[POS if x > 0 else NEG for x in v[o]], height=0.65, zorder=3)
    ax.errorbar(v[o], range(M), xerr=e[o], fmt='none', ecolor='#191919', elinewidth=0.8, capsize=1.5, zorder=4)
    ax.axvline(0, color='#666666', lw=0.8)
    ax.set_yticks(range(M)); ax.set_yticklabels([BAND_SHORT[b] for b in o], fontsize=8)
    ax.set_title(f'{CLASS_NAMES[c]} (n={cnt[c]})', fontsize=10, loc='left'); hgrid(ax)
    ax.tick_params(axis='x', labelsize=8)
for ax in axes[len(cls_rows):]:
    ax.axis('off')
fig.supxlabel('mean SHAP value on true-class logit (±95% CI); red supports, blue opposes the class', fontsize=10)
fig.suptitle('Class-wise band contributions', x=0.01, ha='left', fontweight='bold', fontsize=13)
fig.tight_layout()
save(fig, 'Class_Wise_Analysis', 'classwise_signed_shap_small_multiples')

# contrastive SHAP for the most frequent confusions
conf = pd.crosstab(lab, pred)
pairs = []
for t in conf.index:
    for pcl in conf.columns:
        if t != pcl and conf.loc[t, pcl] > 0:
            pairs.append((conf.loc[t, pcl], t, pcl))
pairs = sorted(pairs, reverse=True)[:6]
crow = []
fig, axes = plt.subplots(2, 3, figsize=(14, 7.5)); axes = axes.ravel()
for k, (num, t, pcl) in enumerate(pairs):
    s = lab == t
    d = phiL[s, t] - phiL[s, pcl]                                  # SHAP of logit margin (true - competitor)
    v = d.mean(0); e = 1.96 * d.std(0) / np.sqrt(s.sum()); o = np.argsort(np.abs(v))
    ax = axes[k]
    ax.barh(range(M), v[o], color=[POS if x > 0 else NEG for x in v[o]], height=0.65, zorder=3)
    ax.errorbar(v[o], range(M), xerr=e[o], fmt='none', ecolor='#191919', elinewidth=0.8, capsize=1.5, zorder=4)
    ax.axvline(0, color='#666666', lw=0.8); hgrid(ax)
    ax.set_yticks(range(M)); ax.set_yticklabels([BAND_SHORT[b] for b in o])
    ax.set_title(f'{CLASS_NAMES[t]} vs {CLASS_NAMES[pcl]}\n{num} of {s.sum()} pixels confused', fontsize=10, loc='left')
    crow.append(dict(true_class=CLASS_NAMES[t], confused_with=CLASS_NAMES[pcl], n_confused=int(num), n_true=int(s.sum()),
                     **{BAND_SHORT[b]: v[b] for b in range(M)}))
fig.supxlabel('mean SHAP of the logit margin  [logit(true) − logit(confused class)];  red favours the true class', fontsize=10)
fig.suptitle('Contrastive SHAP: which bands separate the most frequently confused class pairs', x=0.01, ha='left', fontweight='bold', fontsize=13)
fig.tight_layout()
save(fig, 'Class_Wise_Analysis', 'contrastive_shap_confused_pairs')
pd.DataFrame(crow).to_csv(os.path.join(DIRS['Class_Wise_Analysis'], 'contrastive_shap_confused_pairs.csv'), index=False)

# ================================================================= SUMMARY (beeswarm)
def beeswarm(ax, S, F, feat_order, title, xlabel, max_n=None, row_h=0.4):
    rngb = np.random.default_rng(1)
    for r, b in enumerate(feat_order[::-1]):
        s = S[:, b]; f = F[:, b]
        nb = 100
        q = np.round(nb * (s - s.min()) / (s.max() - s.min() + 1e-12))
        idx = np.argsort(s + rngb.random(len(s)) * 1e-6)
        ys = np.zeros(len(s)); last = None; layer = 0
        for ii in idx:
            if q[ii] != last:
                layer = 0
            ys[ii] = math.ceil(layer / 2) * ((layer % 2) * 2 - 1); layer += 1; last = q[ii]
        ys *= 0.9 * row_h / (np.abs(ys).max() + 1)
        ax.scatter(s, r + ys, c=f, cmap=FVAL, vmin=0, vmax=1, s=5, lw=0, alpha=0.85, rasterized=True, zorder=3)
    ax.axvline(0, color='#9c9c9c', lw=0.8, zorder=1)
    ax.set_yticks(range(len(feat_order))); ax.set_yticklabels([BAND_NAMES[b] for b in feat_order[::-1]])
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
    ax.set_xlabel(xlabel); ax.set_title(title, loc='left')
    for r in range(len(feat_order)):
        ax.axhline(r, color='#f0f0f0', lw=0.6, zorder=0)


def fval_colorbar(fig, ax):
    sm = plt.cm.ScalarMappable(cmap=FVAL, norm=Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02, aspect=40)
    cb.set_ticks([0, 1]); cb.set_ticklabels(['low', 'high']); cb.set_label('band reflectance (percentile)', labelpad=-8)
    cb.outline.set_visible(False)


bal = np.concatenate([rng.permutation(np.flatnonzero(lab == c))[:400] for c in classes])
fig, ax = plt.subplots(figsize=(9.5, 6))
beeswarm(ax, phi_t[bal], rank_pct[bal], gorder, 'SHAP summary (beeswarm): all classes',
         'SHAP value (impact on true-class logit)')
fval_colorbar(fig, ax)
fig.text(0.01, -0.03, f'Class-balanced sample ({len(bal):,} pixels, ≤400 per class). Each dot is one annotated pixel; '
         'colour = that pixel\'s reflectance in the band.', fontsize=8.5, color='#666666')
save(fig, 'Summary_Plots', 'beeswarm_all_classes_logit')

fig, ax = plt.subplots(figsize=(9.5, 6))
beeswarm(ax, 100 * phiP_t[bal], rank_pct[bal], np.argsort(-glob_impP), 'SHAP summary (beeswarm): probability space',
         'SHAP value (impact on true-class probability, percentage points)')
fval_colorbar(fig, ax)
save(fig, 'Summary_Plots', 'beeswarm_all_classes_probability')

for c in cls_rows:
    s = lab == c
    if s.sum() < 20:
        continue
    oc = np.argsort(-mean_abs_c[c])
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    beeswarm(ax, phi_t[s], rank_pct[s], oc, f'SHAP summary: {CLASS_NAMES[c]} (n={s.sum()} pixels)',
             f'SHAP value (impact on "{CLASS_NAMES[c]}" logit)')
    fval_colorbar(fig, ax)
    save(fig, 'Summary_Plots', 'beeswarm_class_' + CLASS_NAMES[c].replace(' ', '_').replace('&', 'and'))

nr = math.ceil(len(cls_rows) / 3)
fig, axes = plt.subplots(nr, 3, figsize=(16, 4.1 * nr)); axes = axes.ravel()
for k, c in enumerate(cls_rows):
    s = lab == c; oc = np.argsort(-mean_abs_c[c])[:6]
    beeswarm(axes[k], phi_t[s], rank_pct[s], oc, f'{CLASS_NAMES[c]} (n={s.sum()})', 'SHAP (class logit)', row_h=0.4)
    axes[k].title.set_fontsize(10.5)
for ax in axes[len(cls_rows):]:
    ax.axis('off')
fig.suptitle('Per-class SHAP beeswarms (top 6 bands per class; red = high reflectance, blue = low)', x=0.01, ha='left',
             fontweight='bold', fontsize=14)
fig.tight_layout()
save(fig, 'Summary_Plots', 'beeswarm_per_class_overview')

# ================================================================= DEPENDENCE
mean_abs_int = np.abs(inter)  # (n,11,11)


def dependence(ax, s, b, title=None, color_by=None):
    if color_by is None:
        mi = mean_abs_int[s][:, b, :].mean(0); mi[b] = -1; color_by = int(np.argmax(mi))
    x = raw[s, b]; y = phi_t[s, b]; cval = rank_pct[s, color_by]
    o = np.argsort(cval)
    sc = ax.scatter(x[o], y[o], c=cval[o], cmap=FVAL, vmin=0, vmax=1, s=9, lw=0, alpha=0.85, rasterized=True)
    ax.axhline(0, color='#9c9c9c', lw=0.8)
    ax.set_xlabel(f'{BAND_NAMES[b]} reflectance'); ax.set_ylabel(f'SHAP of {BAND_SHORT[b]}')
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=10, loc='left')
    ax.text(0.98, 0.04, f'colour: {BAND_SHORT[color_by]}', transform=ax.transAxes, ha='right', fontsize=8, color='#444444')
    return color_by


dep_rows = []
for c in cls_rows:
    s = lab == c
    if s.sum() < 60:
        continue
    top = np.argsort(-mean_abs_c[c])[:4]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for k, b in enumerate(top):
        cb_ = dependence(axes[k], s, b, f'{BAND_SHORT[b]} (rank {k + 1})')
        r = np.corrcoef(raw[s, b], phi_t[s, b])[0, 1]
        dep_rows.append(dict(cls=CLASS_NAMES[c], band=BAND_SHORT[b], rank=k + 1, n=int(s.sum()),
                             pearson_r_value_vs_shap=r, colour_band=BAND_SHORT[cb_]))
    sm = plt.cm.ScalarMappable(cmap=FVAL, norm=Normalize(0, 1))
    cbar = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.01); cbar.set_ticks([0, 1]); cbar.set_ticklabels(['low', 'high'])
    cbar.set_label('interacting band value (percentile)'); cbar.outline.set_visible(False)
    fig.suptitle(f'SHAP dependence: {CLASS_NAMES[c]} (true-class logit; colour = most strongly interacting band)',
                 x=0.01, ha='left', fontweight='bold', fontsize=12, y=1.04)
    save(fig, 'Dependence_Plots', 'dependence_class_' + CLASS_NAMES[c].replace(' ', '_').replace('&', 'and'))
pd.DataFrame(dep_rows).to_csv(os.path.join(DIRS['Dependence_Plots'], 'dependence_summary.csv'), index=False)

fig, axes = plt.subplots(3, 4, figsize=(17, 11)); axes = axes.ravel()
allp = np.ones(n, bool)
for k, b in enumerate(gorder):
    dependence(axes[k], allp[bal] if False else np.isin(ar, bal), b, f'{BAND_NAMES[b]} (global rank {k + 1})')
axes[-1].axis('off')
sm = plt.cm.ScalarMappable(cmap=FVAL, norm=Normalize(0, 1))
cbar = fig.colorbar(sm, ax=axes, fraction=0.012, pad=0.01); cbar.set_ticks([0, 1]); cbar.set_ticklabels(['low', 'high'])
cbar.set_label('interacting band value (percentile)'); cbar.outline.set_visible(False)
fig.suptitle('SHAP dependence for every band (class-balanced pixels; y = contribution to the true-class logit)',
             x=0.01, ha='left', fontweight='bold', fontsize=13)
save(fig, 'Dependence_Plots', 'dependence_all_bands_pooled')

# ================================================================= INTERACTIONS
mi_c = np.array([np.abs(inter[lab == c]).mean(0) if cnt[c] else np.full((M, M), np.nan) for c in range(K)])
mi_macro = np.nanmean(mi_c[cls_rows], 0)
off = mi_macro.copy(); np.fill_diagonal(off, np.nan)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.35))
ax = axes[0]
im = ax.imshow(off, cmap=SEQ, vmin=0, vmax=np.nanmax(off))
ax.set_xticks(range(M)); ax.set_xticklabels(BAND_SHORT, rotation=0); ax.set_yticks(range(M)); ax.set_yticklabels(BAND_SHORT)
for i in range(M):
    for j in range(M):
        if i != j:
            v = off[i, j]; ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7,
                                   color='white' if v > 0.6 * np.nanmax(off) else '#191919')
        else:
            ax.text(j, i, '—', ha='center', va='center', fontsize=8, color='#9c9c9c')
for s_ in ax.spines.values():
    s_.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.045); cb.set_label('mean |SHAP interaction value|'); cb.outline.set_visible(False)
ax.set_title('Pairwise band interactions (off-diagonal)', loc='left')
ax = axes[1]
main = np.diag(mi_macro); inter_tot = np.nansum(off, 1)
o = np.argsort(main + inter_tot)
ax.barh(np.arange(M) - 0.18, main[o], height=0.34, color=SER[0], label='main effect |Φᵢᵢ|', zorder=3)
ax.barh(np.arange(M) + 0.18, inter_tot[o], height=0.34, color=SER[1], label='sum of interactions Σⱼ|Φᵢⱼ|', zorder=3)
ax.set_yticks(range(M)); ax.set_yticklabels([BAND_SHORT[b] for b in o]); hgrid(ax)
ax.legend(frameon=False, loc='lower right'); ax.set_xlabel('mean absolute value (logit)')
ax.set_title('Main effect vs. interaction, per band', loc='left')
save(fig, 'Feature_Interactions', 'global_interaction_heatmap')

ishare = []
for c in cls_rows:
    m_ = mi_c[c]; d_ = np.trace(m_); t_ = m_.sum()
    ishare.append((t_ - d_) / t_ * 100)
fig, ax = plt.subplots(figsize=(8.5, 5.2))
o = np.argsort(ishare)
ax.barh(range(len(cls_rows)), np.array(ishare)[o], color=SER[1], height=0.62, zorder=3)
ax.set_yticks(range(len(cls_rows))); ax.set_yticklabels([CLASS_NAMES[cls_rows[i]] for i in o]); hgrid(ax)
for i, v in enumerate(np.array(ishare)[o]):
    ax.text(v + 0.5, i, f'{v:.0f}%', va='center', fontsize=8.5)
ax.set_xlabel('share of total |SHAP interaction matrix| that is off-diagonal (%)')
ax.set_title('How much of each class decision comes from band interactions', loc='left')
save(fig, 'Feature_Interactions', 'interaction_share_per_class')

int_rows = []
for c in cls_rows:
    m_ = mi_c[c].copy()
    sgn = inter[lab == c].mean(0)
    pr = sorted([(m_[i, j], i, j) for i, j in PAIRS], reverse=True)[:5]
    for r_, (v, i, j) in enumerate(pr):
        int_rows.append(dict(cls=CLASS_NAMES[c], rank=r_ + 1, band_i=BAND_SHORT[i], band_j=BAND_SHORT[j],
                             mean_abs_interaction=2 * v, mean_signed_interaction=2 * sgn[i, j],
                             interaction_share_pct=float(ishare[cls_rows.index(c)])))
pd.DataFrame(int_rows).to_csv(os.path.join(DIRS['Feature_Interactions'], 'top_interactions_per_class.csv'), index=False)
pd.DataFrame(mi_macro, index=BAND_SHORT, columns=BAND_SHORT).to_csv(
    os.path.join(DIRS['Feature_Interactions'], 'global_mean_abs_interaction_matrix.csv'))

big = [c for c in cls_rows if cnt[c] >= 150]
nr = math.ceil(len(big) / 4)
fig, axes = plt.subplots(nr, 4, figsize=(17, 4.3 * nr)); axes = axes.ravel()
for k, c in enumerate(big):
    m_ = inter[lab == c].mean(0) * 2; np.fill_diagonal(m_, np.nan)
    l_ = np.nanmax(np.abs(m_))
    axes[k].imshow(m_, cmap=DIV, norm=TwoSlopeNorm(0, -l_, l_))
    axes[k].set_xticks(range(M)); axes[k].set_xticklabels(BAND_SHORT, fontsize=7, rotation=90)
    axes[k].set_yticks(range(M)); axes[k].set_yticklabels(BAND_SHORT, fontsize=7)
    axes[k].set_title(f'{CLASS_NAMES[c]}  (±{l_:.2f})', fontsize=10, loc='left')
    for s_ in axes[k].spines.values():
        s_.set_visible(False)
for ax in axes[len(big):]:
    ax.axis('off')
sm = plt.cm.ScalarMappable(cmap=DIV, norm=TwoSlopeNorm(0, -1, 1))
cbar = fig.colorbar(sm, ax=axes, fraction=0.012, pad=0.01); cbar.set_ticks([-1, 0, 1])
cbar.set_ticklabels(['negative\n(pair reduces class score)', '0', 'positive\n(pair reinforces)']); cbar.outline.set_visible(False)
fig.suptitle('Signed mean pairwise interaction (Φᵢⱼ+Φⱼᵢ) on the true-class logit; colour scale per panel (± value in title)',
             x=0.01, ha='left', fontweight='bold', fontsize=13)
save(fig, 'Feature_Interactions', 'classwise_signed_interaction_heatmaps')

# interaction dependence for the top 3 global pairs
top_pairs = sorted([(mi_macro[i, j], i, j) for i, j in PAIRS], reverse=True)[:3]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
sb = np.isin(ar, bal)
for k, (v, i, j) in enumerate(top_pairs):
    x = raw[sb, i]; y = 2 * inter[sb, i, j]; cv = rank_pct[sb, j]; o_ = np.argsort(cv)
    axes[k].scatter(x[o_], y[o_], c=cv[o_], cmap=FVAL, vmin=0, vmax=1, s=9, lw=0, alpha=0.85, rasterized=True)
    axes[k].axhline(0, color='#9c9c9c', lw=0.8); axes[k].yaxis.grid(True, color=GRID); axes[k].set_axisbelow(True)
    axes[k].set_xlabel(f'{BAND_NAMES[i]} reflectance'); axes[k].set_ylabel(f'interaction {BAND_SHORT[i]}×{BAND_SHORT[j]}')
    axes[k].set_title(f'{BAND_SHORT[i]} × {BAND_SHORT[j]}  (colour = {BAND_SHORT[j]})', fontsize=10.5, loc='left')
sm = plt.cm.ScalarMappable(cmap=FVAL, norm=Normalize(0, 1))
cbar = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.01); cbar.set_ticks([0, 1]); cbar.set_ticklabels(['low', 'high']); cbar.outline.set_visible(False)
fig.suptitle('Interaction dependence for the three strongest band pairs', x=0.01, ha='left', fontweight='bold', fontsize=12, y=1.03)
save(fig, 'Feature_Interactions', 'interaction_dependence_top_pairs')

# region-level exact Shapley interaction index
ri = np.full((M, M), 0.0); cntr = 0
for (i, c), (f, fp, I, v, vp) in reg_phi.items():
    mat = np.zeros((M, M))
    for p_, (a, b) in enumerate(PAIRS):
        mat[a, b] = mat[b, a] = abs(I[p_])
    ri += mat; cntr += 1
ri /= cntr; np.fill_diagonal(ri, np.nan)
fig, ax = plt.subplots(figsize=(7.2, 6))
im = ax.imshow(ri, cmap=SEQ, vmin=0, vmax=np.nanmax(ri))
ax.set_xticks(range(M)); ax.set_xticklabels(BAND_SHORT); ax.set_yticks(range(M)); ax.set_yticklabels(BAND_SHORT)
for s_ in ax.spines.values():
    s_.set_visible(False)
for a in range(M):
    for b in range(M):
        if a != b:
            ax.text(b, a, f'{ri[a, b]:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if ri[a, b] > 0.6 * np.nanmax(ri) else '#191919')
cb = fig.colorbar(im, ax=ax, fraction=0.045); cb.set_label('mean |Shapley interaction index|'); cb.outline.set_visible(False)
ax.set_title(f'Region-level interactions (mean region logit; {cntr} regions)', loc='left', fontsize=11)
save(fig, 'Feature_Interactions', 'region_level_interaction_index_heatmap')

# ================================================================= INDIVIDUAL PREDICTIONS
def waterfall(ax, phi, basev, outv, feat_vals, title, xlabel, max_show=11):
    o = np.argsort(-np.abs(phi))[:max_show]
    rest = phi.sum() - phi[o].sum()
    o = o[::-1]
    cur = basev + rest
    if abs(rest) > 1e-9:
        pass
    ypos = np.arange(len(o))
    starts = []
    x = basev + rest
    for b in o:
        starts.append(x); x += phi[b]
    for k, b in enumerate(o):
        v = phi[b]; s0 = starts[k]
        col = POS if v > 0 else NEG
        ax.barh(k, v, left=s0, color=col, height=0.6, zorder=3)
        ax.text(s0 + v + (0.012 if v > 0 else -0.012) * (abs(outv - basev) + 1), k, f'{v:+.2f}', va='center',
                ha='left' if v > 0 else 'right', fontsize=8.5, color='#191919')
        if k < len(o) - 1:
            ax.plot([s0 + v, s0 + v], [k + 0.3, k + 0.7], color='#9c9c9c', lw=0.8)
    ends = np.array(starts + [x, basev, outv])
    span_ = ends.max() - ends.min() + 1e-9
    ax.set_xlim(ends.min() - 0.16 * span_, ends.max() + 0.16 * span_)
    ax.set_yticks(ypos); ax.set_yticklabels([f'{BAND_SHORT[b]} = {feat_vals[b]:.4f}' for b in o])
    ax.axvline(basev, color='#666666', ls=':', lw=1); ax.axvline(outv, color='#191919', ls='--', lw=1)
    yl = ax.get_ylim()
    ax.text(basev, len(o) - 0.35, f'reference\n{basev:.2f}', ha='center', va='bottom', fontsize=8, color='#666666')
    ax.text(outv, -0.75, f'f(x) = {outv:.2f}', ha='center', va='center', fontsize=8.5, fontweight='bold',
            bbox=dict(fc='white', ec='none', pad=1))
    ax.set_ylim(-1.3, len(o) + 0.6)
    ax.set_xlabel(xlabel); ax.set_title(title, loc='left', fontsize=10.5); hgrid(ax)


def force(ax, phi, basev, outv, title):
    pos = [(phi[b], b) for b in np.argsort(-phi) if phi[b] > 0]
    neg = [(phi[b], b) for b in np.argsort(phi) if phi[b] < 0]
    x = basev + sum(v for v, _ in neg)  # leftmost point of red chain
    lo = min(basev, outv, basev + sum(v for v, _ in neg)); hi = max(basev, outv, basev + sum(v for v, _ in pos))
    x0 = outv - sum(v for v, _ in pos)
    xx = x0
    for v, b in pos[::-1]:
        ax.add_patch(Polygon([[xx, 0.2], [xx + v - 0.03 * (hi - lo), 0.2], [xx + v, 0.5], [xx + v - 0.03 * (hi - lo), 0.8],
                              [xx, 0.8], [xx + 0.03 * (hi - lo), 0.5]], closed=True, fc=POS, ec='white', lw=1))
        if v > 0.06 * (hi - lo):
            ax.text(xx + v / 2, 0.05, BAND_SHORT[b], ha='center', va='top', fontsize=8.5, color=POS)
        xx += v
    xx = outv
    for v, b in neg:
        ax.add_patch(Polygon([[xx, 0.2], [xx - v, 0.2], [xx - v + 0.03 * (hi - lo), 0.5], [xx - v, 0.8],
                              [xx, 0.8], [xx + 0.03 * (hi - lo), 0.5]], closed=True, fc=NEG, ec='white', lw=1))
        if -v > 0.06 * (hi - lo):
            ax.text(xx - v / 2, 0.05, BAND_SHORT[b], ha='center', va='top', fontsize=8.5, color=NEG)
        xx -= v
    pad = 0.08 * (hi - lo + 1e-9)
    ax.set_xlim(min(x0, outv) - pad, max(outv + sum(-v for v, _ in neg), outv) + pad)
    ax.axvline(outv, color='#191919', lw=1.2); ax.text(outv, 0.92, f'f(x) = {outv:.2f}', ha='center', fontsize=9, fontweight='bold')
    ax.axvline(basev, color='#666666', lw=1, ls=':'); ax.text(basev, 1.05, f'reference {basev:.2f}', ha='center', fontsize=8, color='#666666')
    ax.set_ylim(-0.25, 1.2); ax.set_yticks([]); ax.spines['left'].set_visible(False)
    ax.set_title(title, loc='left', fontsize=10.5); ax.set_xlabel('class logit')


examples = []
for c in cls_rows:
    s = np.flatnonzero((lab == c) & (pred == c))
    if len(s):
        pt = prob_full[s, c]
        examples.append(('correct', s[np.argsort(pt)[len(s) // 2]], c, c))
for num, t, pcl in pairs[:4]:
    s = np.flatnonzero((lab == t) & (pred == pcl))
    if len(s):
        pp = prob_full[s, pcl]
        examples.append(('misclassified', s[np.argsort(pp)[len(s) // 2]], t, pcl))
ex_rows = []
for kind, i, t, pcl in examples:
    tag = f'{kind}_{CLASS_NAMES[t]}' + ('' if kind == 'correct' else f'_as_{CLASS_NAMES[pcl]}')
    tag = tag.replace(' ', '_').replace('&', 'and')
    if kind == 'correct':
        fig, ax = plt.subplots(figsize=(8, 5))
        waterfall(ax, phiL[i, t], base[i, t], full[i, t], raw[i],
                  f'{CLASS_NAMES[t]} pixel, {names[pid[i]]} (r{py[i]}, c{px[i]}); P({CLASS_NAMES[t]}) = {prob_full[i, t]:.2f}',
                  f'"{CLASS_NAMES[t]}" logit')
        save(fig, 'Individual_Predictions', f'waterfall_{tag}')
        fig, ax = plt.subplots(figsize=(10, 2.2))
        force(ax, phiL[i, t], base[i, t], full[i, t], f'Force plot: {CLASS_NAMES[t]} pixel ({names[pid[i]]})')
        save(fig, 'Individual_Predictions', f'force_{tag}')
    else:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw=dict(wspace=0.45))
        waterfall(axes[0], phiL[i, pcl], base[i, pcl], full[i, pcl], raw[i], f'Predicted: {CLASS_NAMES[pcl]} (P = {prob_full[i, pcl]:.2f})',
                  f'"{CLASS_NAMES[pcl]}" logit')
        waterfall(axes[1], phiL[i, t], base[i, t], full[i, t], raw[i], f'True: {CLASS_NAMES[t]} (P = {prob_full[i, t]:.2f})',
                  f'"{CLASS_NAMES[t]}" logit')
        fig.suptitle(f'Why was this {CLASS_NAMES[t]} pixel classified as {CLASS_NAMES[pcl]}?  ({names[pid[i]]}, r{py[i]}, c{px[i]})',
                     x=0.01, ha='left', fontweight='bold', fontsize=12, y=1.02)
        save(fig, 'Individual_Predictions', f'waterfall_{tag}')
        fig, axes = plt.subplots(2, 1, figsize=(10, 4.2), gridspec_kw=dict(hspace=0.9))
        force(axes[0], phiL[i, pcl], base[i, pcl], full[i, pcl], f'Predicted class: {CLASS_NAMES[pcl]}')
        force(axes[1], phiL[i, t], base[i, t], full[i, t], f'True class: {CLASS_NAMES[t]}')
        save(fig, 'Individual_Predictions', f'force_{tag}')
    ex_rows.append(dict(example=tag, patch=names[pid[i]], row=int(py[i]), col=int(px[i]), true_class=CLASS_NAMES[t],
                        predicted_class=CLASS_NAMES[pred[i]], p_true=prob_full[i, t], p_pred=prob_full[i, pred[i]],
                        reference_logit_true=base[i, t], output_logit_true=full[i, t],
                        **{f'shap_true_{BAND_SHORT[b]}': phiL[i, t, b] for b in range(M)},
                        **{f'shap_pred_{BAND_SHORT[b]}': phiL[i, pcl, b] for b in range(M)},
                        **{f'refl_{BAND_SHORT[b]}': raw[i, b] for b in range(M)}))
pd.DataFrame(ex_rows).to_csv(os.path.join(DIRS['Individual_Predictions'], 'selected_examples.csv'), index=False)

# combined waterfall overview for correct examples
corr = [e for e in examples if e[0] == 'correct']
nr = math.ceil(len(corr) / 3)
fig, axes = plt.subplots(nr, 3, figsize=(18, 4.3 * nr), gridspec_kw=dict(wspace=0.55, hspace=0.6)); axes = axes.ravel()
for k, (kind, i, t, pcl) in enumerate(corr):
    waterfall(axes[k], phiL[i, t], base[i, t], full[i, t], raw[i], f'{CLASS_NAMES[t]}  (P = {prob_full[i, t]:.2f})',
              'class logit', max_show=6)
for ax in axes[len(corr):]:
    ax.axis('off')
fig.suptitle('Typical correctly-classified pixel of each class: waterfall of the 6 largest band contributions',
             x=0.01, ha='left', fontweight='bold', fontsize=14, y=1.0)
save(fig, 'Individual_Predictions', 'waterfall_overview_all_classes')

# decision plots
for c in [c for c in cls_rows if cnt[c] >= 100][:15]:
    s = np.flatnonzero(lab == c)
    s = rng.permutation(s)[:60]
    oc = np.argsort(mean_abs_c[c])         # least -> most important, bottom->top
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for i in s:
        path = np.concatenate([[base[i, c]], base[i, c] + np.cumsum(phiL[i, c, oc])])
        ok = pred[i] == c
        ax.plot(path, np.arange(M + 1), color=SER[0] if ok else '#f47230', lw=1, alpha=0.55)
    ax.set_yticks(np.arange(1, M + 1)); ax.set_yticklabels([BAND_SHORT[b] for b in oc])
    ax.set_xlabel(f'"{CLASS_NAMES[c]}" logit (cumulative)'); ax.xaxis.grid(True, color=GRID)
    ax.plot([], [], color=SER[0], label='correctly classified'); ax.plot([], [], color='#f47230', label='misclassified')
    ax.legend(frameon=False, loc='lower right')
    ax.set_title(f'Decision plot: {CLASS_NAMES[c]} ({len(s)} pixels)', loc='left')
    save(fig, 'Individual_Predictions', 'decision_plot_' + CLASS_NAMES[c].replace(' ', '_').replace('&', 'and'))

# spatial SHAP maps for patches containing the key classes
def rgb_img(r):
    r = r.astype(np.float32).transpose(1, 2, 0)
    lo, hi = np.percentile(r, 2, axis=(0, 1)), np.percentile(r, 98, axis=(0, 1))
    return np.clip((r - lo) / (hi - lo + 1e-9), 0, 1)


spatial = []
for c in [0, 5, 1, 13, 14, 4, 7, 9]:
    cand = [(int((p['label_map'] == c).sum()), i) for i, p in enumerate(P)]
    cand = sorted(cand, reverse=True)
    if cand and cand[0][0] > 0 and cand[0][1] not in [s_[1] for s_ in spatial]:
        spatial.append((c, cand[0][1]))
for c, i in spatial:
    p = P[i]
    m = resize_bilinear(p['phi_map_low'][:, c][..., None].transpose(3, 1, 2, 0) if False else
                        p['phi_map_low'][:, c].transpose(1, 2, 0)[None], 240, 240)[0]   # (240,240,11)
    fig, axes = plt.subplots(3, 5, figsize=(17, 10.5)); axes = axes.ravel()
    axes[0].imshow(rgb_img(p['rgb'])); axes[0].set_title('RGB (B4, B3, B2)', fontsize=10)
    lm = p['label_map'].astype(int); pm = p['pred_map'].astype(int)
    axes[1].imshow(np.where(lm >= 0, lm + 1, 0), cmap=CLASS_CMAP, vmin=0, vmax=15, interpolation='nearest')
    axes[1].set_title('Annotation (sparse)', fontsize=10)
    axes[2].imshow(pm + 1, cmap=CLASS_CMAP, vmin=0, vmax=15, interpolation='nearest'); axes[2].set_title('MariNeXt prediction', fontsize=10)
    lim_ = np.percentile(np.abs(m), 99.5)
    for b in range(M):
        ax = axes[3 + b]
        ax.imshow(m[..., b], cmap=DIV, norm=TwoSlopeNorm(0, -lim_, lim_))
        ax.contour(lm == c, levels=[0.5], colors='#191919', linewidths=0.6)
        ax.set_title(f'SHAP of {BAND_SHORT[b]}', fontsize=10)
    axes[14].axis('off')
    present = sorted(set(np.unique(lm[lm >= 0])) | set(np.unique(pm)))
    for k_, cc in enumerate(present):
        axes[14].add_patch(plt.Rectangle((0.02, 0.92 - k_ * 0.08), 0.08, 0.06, color=CLASS_CMAP(cc + 1), ec='#666666', transform=axes[14].transAxes))
        axes[14].text(0.13, 0.95 - k_ * 0.08, CLASS_NAMES[cc], transform=axes[14].transAxes, va='center', fontsize=9)
    for ax in axes[:14]:
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=DIV, norm=TwoSlopeNorm(0, -lim_, lim_))
    cbar = fig.colorbar(sm, ax=axes[3:14], fraction=0.015, pad=0.01); cbar.set_label(f'SHAP on "{CLASS_NAMES[c]}" logit'); cbar.outline.set_visible(False)
    fig.suptitle(f'Spatial SHAP maps for the "{CLASS_NAMES[c]}" logit, patch {names[i]} (black outline = annotated {CLASS_NAMES[c]})',
                 x=0.01, ha='left', fontweight='bold', fontsize=13)
    save(fig, 'Individual_Predictions', f'spatial_shap_maps_{CLASS_NAMES[c].replace(" ", "_").replace("&", "and")}_{names[i]}')

# region-level waterfalls (probability) for the same patches
for c, i in spatial:
    f, fp, I, v, vp = reg_phi[(i, c)]
    fig, ax = plt.subplots(figsize=(8, 5))
    waterfall(ax, fp * 100, vp[0] * 100, vp[-1] * 100, P[i]['raw_full'].astype(np.float32)[:, P[i]['label_map'] == c].mean(1),
              f'Region-level: mean P({CLASS_NAMES[c]}) over annotated region, {names[i]}', 'mean class probability (%)')
    save(fig, 'Individual_Predictions', f'region_waterfall_{CLASS_NAMES[c].replace(" ", "_").replace("&", "and")}_{names[i]}')

# ================================================================= VALIDATION / FAITHFULNESS
del_curves = {'SHAP order (most positive first)': [], 'random order (mean of 100)': [], 'reverse SHAP order': []}
idx_of = {tuple(mk.astype(int)): k for k, mk in enumerate(masks)}
for (i, c), (f, fp, I, v, vp) in reg_phi.items():
    span = v[-1] - v[0]
    if abs(span) < 1e-6:
        continue
    def curve(ordr):
        cur = np.ones(M, int); out = [v[-1]]
        for b in ordr:
            cur[b] = 0; out.append(v[idx_of[tuple(cur)]])
        return (np.array(out) - v[0]) / span
    del_curves['SHAP order (most positive first)'].append(curve(np.argsort(-f)))
    del_curves['reverse SHAP order'].append(curve(np.argsort(f)))
    rr = np.random.default_rng(i * 100 + c)
    del_curves['random order (mean of 100)'].append(np.mean([curve(rr.permutation(M)) for _ in range(100)], 0))
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for k, (lbl, cs) in enumerate(del_curves.items()):
    cs = np.array(cs); mcur = np.median(cs, 0)
    ax.plot(range(M + 1), mcur, '-o', color=SER[k], lw=2, ms=5, mec='white', label=lbl)
    ax.fill_between(range(M + 1), np.percentile(cs, 25, 0), np.percentile(cs, 75, 0), color=SER[k], alpha=0.12, lw=0)
ax.set_xlabel('number of bands removed (set to dataset mean)'); ax.set_ylabel('normalised region class logit\n(1 = all bands, 0 = all removed)')
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False)
ax.set_title(f'Deletion test ({len(cs)} patch×class regions): SHAP ranking is faithful', loc='left', fontsize=11)
save(fig, 'Results_and_Reports', 'faithfulness_deletion_curves')
aucs = {k: float(np.trapezoid(np.median(np.array(v), 0)) / M) for k, v in del_curves.items()}

# model validation (test subset)
cm = np.load(VAL_CM)
tp = np.diag(cm); Pp = cm.sum(0); T = cm.sum(1)
iou = tp / np.maximum(T + Pp - tp, 1); f1 = 2 * tp / np.maximum(T + Pp, 1)
mv = pd.DataFrame({'class': CLASS_NAMES, 'support_pixels': T, 'IoU': iou, 'F1': f1,
                   'precision': tp / np.maximum(Pp, 1), 'recall': tp / np.maximum(T, 1)})
mv.to_csv(os.path.join(DIRS['Results_and_Reports'], 'model_port_validation_test_subset_per_class.csv'), index=False)
pres = T > 0
summary_val = dict(test_patches=120, annotated_pixels=int(cm.sum()), overall_accuracy=float(tp.sum() / cm.sum()),
                   mean_IoU=float(iou[pres].mean()), mean_F1=float(f1[pres].mean()))
fig, ax = plt.subplots(figsize=(9.5, 8))
cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
rowsk = np.flatnonzero(pres)
im = ax.imshow(cmn[rowsk], cmap=SEQ, vmin=0, vmax=1, aspect='auto')
ax.set_yticks(range(len(rowsk))); ax.set_yticklabels([CLASS_NAMES[r] for r in rowsk])
ax.set_xticks(range(K)); ax.set_xticklabels(CLASS_NAMES, rotation=60, ha='right')
for a, r in enumerate(rowsk):
    for b in range(K):
        if cmn[r, b] >= 0.01:
            ax.text(b, a, f'{cmn[r, b]:.2f}', ha='center', va='center', fontsize=7, color='white' if cmn[r, b] > 0.55 else '#191919')
for s_ in ax.spines.values():
    s_.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04); cb.set_label('row-normalised fraction'); cb.outline.set_visible(False)
ax.set_xlabel('predicted'); ax.set_ylabel('true')
ax.set_title(f'NumPy MariNeXt port on 120 test patches: OA {summary_val["overall_accuracy"]:.3f}, mIoU {summary_val["mean_IoU"]:.3f}',
             loc='left', fontsize=11)
save(fig, 'Results_and_Reports', 'model_port_validation_confusion_matrix')

summary = dict(n_patches=len(P), n_pixels=int(n), classes_covered=len(classes),
               pixel_counts={CLASS_NAMES[c]: int(cnt[c]) for c in classes},
               max_efficiency_error_logit=float(val_df.max_efficiency_error_logit.max()),
               max_efficiency_error_prob=float(val_df.max_efficiency_error_prob.max()),
               sampled_pixel_accuracy=float((lab == pred).mean()),
               deletion_auc_median_curve=aucs, model_validation=summary_val,
               global_ranking=[BAND_SHORT[b] for b in gorder],
               global_importance={BAND_SHORT[b]: float(glob_imp[b]) for b in range(M)},
               interaction_share_pct={CLASS_NAMES[c]: float(s_) for c, s_ in zip(cls_rows, ishare)},
               top_global_pairs=[(BAND_SHORT[i], BAND_SHORT[j], float(2 * v)) for v, i, j in top_pairs],
               confused_pairs=[(CLASS_NAMES[t], CLASS_NAMES[p_], int(nm)) for nm, t, p_ in pairs],
               resolution_share=res_share['share_pct'].to_dict())
json.dump(summary, open(os.path.join(DIRS['Results_and_Reports'], 'analysis_summary.json'), 'w'), indent=2)
print(json.dumps(summary, indent=1))
