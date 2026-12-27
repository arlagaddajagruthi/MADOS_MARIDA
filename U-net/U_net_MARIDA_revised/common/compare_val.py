# -*- coding: utf-8 -*-
'''compare_val.py - consolidated VALIDATION comparison of baseline, A, D, C, B (one seed each). The test split is never loaded.'''
import os, sys, json
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_val import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = os.path.join(REV, 'comparison'); os.makedirs(OUT, exist_ok=True)
EXPS = {'D': 'D_hard_negative_mining', 'C': 'C_ce_dice', 'B': 'B_focal'}
NAMES = {'Baseline': 'Baseline', 'A': 'A threshold 0.60', 'D': 'D hard negatives', 'C': 'C CE + Dice', 'B': 'B focal'}
ds = GenDEBRIS('val', transform=transforms.Compose([transforms.ToTensor()]), standardization=transforms.Normalize(bands_mean, bands_std))
Y = np.stack(ds.y); M = Y > 0; y = Y[M]; L = np.load(labels_file); ix = {str(n): k for k, n in enumerate(L['names'])}
O = L['labels'][[ix[str(n)] for n in ds.ROIs]][M]; scene = np.array([str(n).rsplit('_', 1)[0] for n in ds.ROIs])[np.nonzero(M)[0]]; U = np.unique(scene); del L
p = {'Baseline': probs(os.path.join(BASE, 'checkpoints', 'best_model.pth'), ds, M)}
stab = []
for e in range(41, 46):
    P, R, F = prf(cm_of(y, apply(probs(os.path.join(BASE, 'checkpoints', str(e), 'model.pth'), ds, M), None))); stab.append([P[0], R[0], F[0], F.mean(), P[4], F[4]])
late = {'Baseline': np.mean(stab, 0)}
for k, e in EXPS.items():
    p[k] = np.load(os.path.join(REV, e, 'results', 'val_probabilities.npz'))['p'].astype(np.float64)
    h = pd.read_csv(os.path.join(REV, e, 'logs', 'training_history.csv')).tail(5); late[k] = h[['val_P Marine Debris', 'val_R Marine Debris', 'val_F1 Marine Debris', 'val_macroF1', 'val_P Non-Pollutants', 'val_F1 Non-Pollutants']].mean().values
conf = [('Baseline', 'Baseline', None), ('A threshold 0.60', 'Baseline', .6)]
for k in EXPS:
    conf.append((NAMES[k], k, None)); T, _ = select(p[k], y)
    if T: conf.append((f'{NAMES[k]} + T {T:.2f}', k, T))
rows, pcs, fps, cms, S = [], [], {}, {}, {}
for n, k, t in conf:
    q = apply(p[k], t); cm = cm_of(y, q); P, R, F = prf(cm); tp = np.diag(cm); iou = tp / (cm.sum(0) + cm.sum(1) - tp); N = cm.sum(); w = cm.sum(1) / N; po = tp.sum() / N; pe = (cm.sum(0) * cm.sum(1)).sum() / N**2
    cms[n] = cm; fps[n] = fp_table(O, q); S[n] = np.stack([cm_of(y[scene == u], q[scene == u]) for u in U])
    rows.append({'configuration': n, 'MD_precision': P[0], 'MD_recall': R[0], 'MD_f1': F[0], 'macro_precision': P.mean(), 'macro_recall': R.mean(), 'macro_f1': F.mean(), 'weighted_f1': (w * F).sum(), 'mean_iou': iou.mean(), 'overall_accuracy': po, 'kappa': (po - pe) / (1 - pe), 'MD_false_positives': int(cm[1:, 0].sum()), 'MD_missed': int(cm[0, 1:].sum())})
    pcs += [{'configuration': n, 'class': c, 'precision': P[j], 'recall': R[j], 'f1': F[j], 'iou': iou[j], 'support': int(cm[j].sum())} for j, c in enumerate(CLASS_NAMES)]
tab = pd.DataFrame(rows); pc = pd.DataFrame(pcs); fp = pd.DataFrame(fps); fp.insert(0, 'labelled_pixels', [int((O == k).sum()) for k in G if MAPPING[k] != 1]); fp.loc['Total'] = fp.sum()
tab.to_csv(os.path.join(OUT, 'val_overall.csv'), index=False); pc.to_csv(os.path.join(OUT, 'val_per_class.csv'), index=False); fp.to_csv(os.path.join(OUT, 'val_marine_debris_false_positives_by_original_class.csv'))
ids = [f'{i} {n}' for i, n in zip(CLASS_IDS, CLASS_NAMES)]
pd.concat({n: pd.DataFrame(c, index=ids, columns=ids) for n, c in cms.items()}).to_csv(os.path.join(OUT, 'val_confusion_matrices.csv'))
lt = pd.DataFrame(late, index=['MD_precision', 'MD_recall', 'MD_f1', 'macro_f1', 'NonPoll_precision', 'NonPoll_f1']).T; lt.to_csv(os.path.join(OUT, 'val_mean_of_last_5_epochs.csv'))
rk = []
for k in p:
    pr, rc, _ = precision_recall_curve(y == 1, p[k][:, 0]); rk.append({'model': NAMES[k], 'average_precision': average_precision_score(y == 1, p[k][:, 0]), **{f'precision_at_recall_{r}': pr[rc >= r].max() for r in (.75, .80, .82, .85)}})
rk = pd.DataFrame(rk); rk.to_csv(os.path.join(OUT, 'val_marine_debris_ranking.csv'), index=False)
rng = np.random.default_rng(0); ks = []
while len(ks) < 2000:
    k = rng.integers(0, len(U), len(U))
    if (S['Baseline'][k].sum(0).sum(1) > 0).all(): ks.append(k)
bt = []
for ref in ('Baseline', 'A threshold 0.60'):
    for n in S:
        if n in ('Baseline', ref): continue
        D = []
        for k in ks: (a, b, c), (d, e, f) = prf(S[ref][k].sum(0)), prf(S[n][k].sum(0)); D.append([d[0]-a[0], e[0]-b[0], f[0]-c[0], f.mean()-c.mean(), f[4]-c[4]])
        D = np.array(D)
        for j, m in enumerate(['MD precision', 'MD recall', 'MD F1', 'macro F1', 'Non-Pollutants F1']): lo, hi = np.quantile(D[:, j], [.025, .975]); bt.append({'configuration': n, 'against': ref, 'metric': m, 'ci95_low': lo, 'ci95_high': hi, 'share_improved': (D[:, j] > 0).mean()})
bt = pd.DataFrame(bt); bt.to_csv(os.path.join(OUT, 'val_scene_bootstrap.csv'), index=False)
COL = dict(zip(p, ['#444444', '#1b9e77', '#d95f02', '#7570b3']))
fig, ax = plt.subplots(figsize=(7.5, 6))
for k in p: pr, rc, _ = precision_recall_curve(y == 1, p[k][:, 0]); ax.plot(rc, pr, color=COL[k], lw=2, label=f'{NAMES[k]} (AP {average_precision_score(y == 1, p[k][:, 0]):.3f})')
for (n, k, t), r in zip(conf, rows): ax.plot(r['MD_recall'], r['MD_precision'], 'o' if t is None else '^', color=COL[k], ms=9, mec='white')
ax.plot([], [], 'ko', label='arg-max'); ax.plot([], [], 'k^', label='with threshold'); ax.set(xlim=(.4, 1), ylim=(.2, 1.01), xlabel='Marine Debris recall', ylabel='Marine Debris precision', title='Validation precision-recall, Marine Debris'); ax.grid(alpha=.3); ax.legend(loc='lower left'); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'val_precision_recall.png'), dpi=300)
key = ['Foam', 'Ship', 'Natural Organic Material', 'Waves', 'Mixed Water', 'Sparse Sargassum', 'Wakes']; nn = list(fps); fig, ax = plt.subplots(figsize=(14, 5.5)); x = np.arange(len(key)); cl = plt.cm.tab10.colors
for j, n in enumerate(nn): ax.bar_label(ax.bar(x + (j - (len(nn) - 1) / 2) * .85 / len(nn), fp.loc[key, n], .85 / len(nn), label=n, color=cl[j]), fontsize=7)
ax.set_xticks(x, key); ax.set_ylabel('Pixels wrongly called Marine Debris'); ax.set_title('Validation false positives by original class'); ax.legend(); ax.grid(axis='y', alpha=.3); ax.set_axisbelow(True); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'val_false_positives.png'), dpi=300)
nc = 4; nr = -(-len(cms) // nc); fig, axs = plt.subplots(nr, nc, figsize=(4.6 * nc, 4.6 * nr)); ab = ['Debris', 'Algae', 'Water', 'Sediment', 'Non-Poll.']
for a in axs.flat: a.axis('off')
for a, (n, cm) in zip(axs.flat, cms.items()):
    a.axis('on'); r = 100 * cm / cm.sum(1, keepdims=True); a.imshow(r, cmap='Blues', vmin=0, vmax=100); a.set_title(n); a.set_xticks(range(5), ab, rotation=35, ha='right', fontsize=8); a.set_yticks(range(5), ab, fontsize=8)
    for i in range(5):
        for j in range(5): a.text(j, i, f'{cm[i, j]:,}\n{r[i, j]:.1f}%', ha='center', va='center', fontsize=7, color='white' if r[i, j] > 55 else 'black')
fig.suptitle('Validation confusion matrices (rows = true class; count and row %)'); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'val_confusion_matrices.png'), dpi=250)
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 200)
for d in (tab, pc, fp, lt, rk, bt): print(d.round(4).to_string()); print()
for n, c in cms.items(): print(n); print(c)
