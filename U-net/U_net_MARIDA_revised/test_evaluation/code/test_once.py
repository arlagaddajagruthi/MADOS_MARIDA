# -*- coding: utf-8 -*-
'''test_once.py - ONE-TIME test evaluation of the frozen configurations, seeds 0, 1, 2.
Frozen before the test split was loaded (protocol.json): checkpoints chosen by validation macro F1, D threshold 0.50 chosen on
validation, single forward pass. Nothing is tuned here. The script refuses to run again once results exist.'''
import os, sys, json, hashlib, datetime
sys.dont_write_bytecode = True
TE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); REV_ = os.path.dirname(TE); sys.path.insert(0, os.path.join(REV_, 'common'))
from evaluate_val import *
from scipy.stats import t as tdist
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = os.path.join(TE, 'results'); assert not os.path.exists(OUT), 'the test evaluation has already been run'
MS = os.path.join(REV_, 'multi_seed'); sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
CK = {('Baseline', 0): os.path.join(BASE, 'checkpoints', 'best_model.pth'), ('D', 0): os.path.join(REV_, 'D_hard_negative_mining', 'checkpoints', 'best_model.pth')}
for s in (1, 2): CK['Baseline', s] = os.path.join(MS, f'baseline_seed{s}', 'checkpoints', 'best_model.pth'); CK['D', s] = os.path.join(MS, f'D_seed{s}', 'checkpoints', 'best_model.pth')
CONF = [('Baseline', 'Baseline', None), ('D', 'D', None), ('D + T 0.50', 'D', .5)]
json.dump({'written': datetime.datetime.now().isoformat(timespec='seconds'), 'before_loading_the_test_split': True, 'configurations': [c[0] for c in CONF], 'D_threshold': .5, 'threshold_source': 'validation, seed 0', 'seeds': [0, 1, 2],
           'checkpoint_rule': 'best validation macro F1', 'checkpoints_sha256': {f'{k[0]}_seed{k[1]}': sha(v) for k, v in CK.items()},
           'questions': ['debris precision and F1 gain on test', 'Algae F1 vs baseline', 'Algae / Sediment-Laden Water confusion', 'Marine Debris / Algae confusion', 'mean and SD of all class metrics']}, open(os.path.join(TE, 'protocol.json'), 'w'), indent=2)
os.makedirs(OUT)
ds = GenDEBRIS('test', transform=transforms.Compose([transforms.ToTensor()]), standardization=transforms.Normalize(bands_mean, bands_std)); assert len(ds) == 359
Y = np.stack(ds.y); M = Y > 0; y = Y[M]; assert len(y) == 162020
L = np.load(labels_file); ix = {str(n): k for k, n in enumerate(L['names'])}; O = L['labels'][[ix[str(n)] for n in ds.ROIs]][M]; scene = np.array([str(n).rsplit('_', 1)[0] for n in ds.ROIs])[np.nonzero(M)[0]]; U = np.unique(scene); del L
P = {}
for k, c in CK.items(): P[k] = probs(c, ds, M); np.savez_compressed(os.path.join(OUT, f'test_probabilities_{k[0]}_seed{k[1]}.npz'), p=P[k].astype(np.float32))
assert (cm_of(y, apply(P['Baseline', 0], None)) == pd.read_csv(os.path.join(BASE, 'results', 'confusion_matrices', 'test_confusion_matrix_counts.csv'), index_col=0).values).all(), 'seed 0 baseline does not reproduce the saved test matrix'
rows, cms, scm = [], {}, {}; order = [c[0] for c in CONF]
for name, m, T in CONF:
    for s in (0, 1, 2):
        q = apply(P[m, s], T); cm = cm_of(y, q); cms[name, s] = cm; scm[name, s] = np.stack([cm_of(y[scene == u], q[scene == u]) for u in U]); p, r, f = prf(cm); tp = np.diag(cm); N = cm.sum(); po = tp.sum() / N; pe = (cm.sum(0) * cm.sum(1)).sum() / N**2; iou = tp / (cm.sum(0) + cm.sum(1) - tp)
        dd = os.path.join(OUT, 'per_seed', f'{name.replace(" + ", "_").replace(" ", "_")}_seed{s}'); save_evaluation(y, q, CLASS_IDS, CLASS_NAMES, 'test', dd, dd, f'{name}, seed {s}, test')
        ot = pd.DataFrame([[int(((O == k) & (q == c)).sum()) for c in CLASS_IDS] for k in G], index=[ORIGINAL_CLASSES[k] for k in G], columns=CLASS_NAMES); ot.to_csv(os.path.join(dd, 'test_original_class_vs_prediction.csv'))
        row = {'configuration': name, 'seed': s, 'macro_precision': p.mean(), 'macro_recall': r.mean(), 'macro_f1': f.mean(), 'weighted_precision': (cm.sum(1) / N * p).sum(), 'weighted_recall': (cm.sum(1) / N * r).sum(), 'weighted_f1': (cm.sum(1) / N * f).sum(), 'mean_iou': iou.mean(), 'overall_accuracy': po, 'kappa': (po - pe) / (1 - pe)}
        for j, n in enumerate(CLASS_NAMES): row.update({f'{n} precision': p[j], f'{n} recall': r[j], f'{n} f1': f[j], f'{n} iou': iou[j]})
        row.update({'Marine Debris average precision': average_precision_score(y == 1, P[m, s][:, 0]), 'px Debris false alarms': cm[1:, 0].sum(), 'px Debris missed': cm[0, 1:].sum(), 'px Algae as Sediment': cm[1, 3], 'px Sediment as Algae': cm[3, 1], 'px Debris as Algae': cm[0, 1], 'px Algae as Debris': cm[1, 0], 'px Algae as Water': cm[1, 2], 'px Water as Algae': cm[2, 1], 'px Debris as Non-Pollutants': cm[0, 4], 'px Non-Pollutants false alarms': cm[:4, 4].sum()})
        for o in ('Waves', 'Foam', 'Ship', 'Natural Organic Material', 'Wakes', 'Shallow Water'): row[f'px {o} as Debris'] = ot.loc[o, 'Marine Debris']
        row['px Foam correct'] = ot.loc['Foam', 'Water']; row['px Foam as Non-Pollutants'] = ot.loc['Foam', 'Non-Pollutants']; row['px Ship correct'] = ot.loc['Ship', 'Non-Pollutants']; rows.append(row)
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, 'test_all_runs.csv'), index=False); mets = [c for c in D.columns if c not in ('configuration', 'seed')]
g = D.groupby('configuration')[mets]; mean, sd = g.mean().loc[order], g.std(ddof=1).loc[order]
ms = pd.DataFrame({c: [(f'{mean.loc[c, m]:.1f} ± {sd.loc[c, m]:.1f}' if m.startswith('px ') else f'{mean.loc[c, m]:.4f} ± {sd.loc[c, m]:.4f}') for m in mets] for c in order}, index=mets); ms.to_csv(os.path.join(OUT, 'test_mean_sd.csv'), encoding='utf-8-sig')
pr = []
for a in ('D', 'D + T 0.50'):
    for m in mets:
        d = (D[D.configuration == a].set_index('seed')[m] - D[D.configuration == 'Baseline'].set_index('seed')[m]).astype(float); h = tdist.ppf(.975, 2) * d.std(ddof=1) / np.sqrt(3); pr.append({'comparison': f'{a} minus Baseline', 'metric': m, 'seed0': d[0], 'seed1': d[1], 'seed2': d[2], 'mean': d.mean(), 'sd': d.std(ddof=1), 't_ci95_low': d.mean() - h, 't_ci95_high': d.mean() + h, 'same_sign': bool((d > 0).all() or (d < 0).all())})
pr = pd.DataFrame(pr); pr.to_csv(os.path.join(OUT, 'test_paired_differences.csv'), index=False)
where = []
for (n, s), S in scm.items():
    for (a, b), lab in {(0, 1): 'Debris as Algae', (1, 0): 'Algae as Debris', (1, 3): 'Algae as Sediment', (3, 1): 'Sediment as Algae', (2, 0): 'Water as Debris', (4, 0): 'Non-Pollutants as Debris', (2, 1): 'Water as Algae', (1, 2): 'Algae as Water', (0, 2): 'Debris as Water'}.items():
        for j, u in enumerate(U):
            if S[j, a, b]: where.append({'configuration': n, 'seed': s, 'confusion': lab, 'scene': str(u), 'pixels': int(S[j, a, b])})
pd.DataFrame(where).to_csv(os.path.join(OUT, 'test_confusions_by_scene.csv'), index=False)
ids = [f'{i} {n}' for i, n in zip(CLASS_IDS, CLASS_NAMES)]; pd.concat({f'{n}, seed {s}': pd.DataFrame(c, index=ids, columns=ids) for (n, s), c in cms.items()}).to_csv(os.path.join(OUT, 'test_confusion_matrices.csv'))
ab = ['Debris', 'Algae', 'Water', 'Sediment', 'Non-Poll.']; fig, axs = plt.subplots(3, 3, figsize=(14, 13.5))
for i, n in enumerate(order):
    for s in range(3):
        a, cm = axs[i, s], cms[n, s]; r = 100 * cm / cm.sum(1, keepdims=True); a.imshow(r, cmap='Blues', vmin=0, vmax=100); a.set_title(f'{n}, seed {s}'); a.set_xticks(range(5), ab, rotation=30, ha='right', fontsize=8); a.set_yticks(range(5), ab, fontsize=8)
        for u in range(5):
            for v in range(5): a.text(v, u, f'{cm[u, v]:,}\n{r[u, v]:.1f}%', ha='center', va='center', fontsize=7.5, color='white' if r[u, v] > 55 else 'black')
fig.suptitle('TEST confusion matrices (rows = true class; count and row %)', y=.995); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'test_confusion_matrices.png'), dpi=250); plt.close(fig)
show = ['Marine Debris precision', 'Marine Debris recall', 'Marine Debris f1', 'Algae precision', 'Algae recall', 'Algae f1', 'Non-Pollutants f1', 'macro_f1']; col = ['#555555', '#1b9e77', '#66c2a5']; fig, ax = plt.subplots(figsize=(13, 5)); x = np.arange(len(show))
for j, n in enumerate(order):
    xx = x + (j - 1) * .27; ax.bar(xx, mean.loc[n, show], .25, yerr=sd.loc[n, show], color=col[j], label=n, capsize=3, alpha=.85)
    for s in range(3): ax.plot(xx + (s - 1) * .06, D[(D.configuration == n) & (D.seed == s)][show].values[0].astype(float), 'o', ms=3.5, color='black', mfc='white')
ax.set_xticks(x, [k.replace('_', ' ').replace('f1', 'F1').replace('Marine Debris', 'Debris') for k in show], rotation=12); ax.set_ylim(0, 1.12); ax.set_ylabel('Test score'); ax.set_title('Test set, three seeds: mean ± SD, dots = single runs'); ax.legend(ncol=3, loc='upper left'); ax.grid(axis='y', alpha=.3); ax.set_axisbelow(True); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'test_mean_sd.png'), dpi=300)
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 300)
print(D.set_index(['configuration', 'seed']).T.astype(float).round(4).to_string()); print(ms.to_string()); print(pr[['comparison', 'metric', 'seed0', 'seed1', 'seed2', 'mean', 't_ci95_low', 't_ci95_high', 'same_sign']].round(4).to_string())
for k, c in cms.items(): print(k); print(c)
