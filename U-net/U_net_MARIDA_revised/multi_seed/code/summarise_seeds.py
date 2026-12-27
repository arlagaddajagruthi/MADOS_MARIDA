# -*- coding: utf-8 -*-
'''summarise_seeds.py - baseline vs Experiment D over seeds 0, 1, 2. VALIDATION ONLY, the test split is never loaded.
Seed 0 = the existing runs. Thresholds are fixed for all seeds at the values chosen on the seed 0 validation result
(A: 0.60 on the baseline, D: 0.50). SD = sample standard deviation (n - 1); paired = same seed, D minus baseline.'''
import os, sys, json
sys.dont_write_bytecode = True
MS = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); REV_ = os.path.dirname(MS); sys.path.insert(0, os.path.join(REV_, 'common'))
from evaluate_val import *
from eval_utils import save_evaluation
from scipy.stats import t as tdist
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = os.path.join(MS, 'summary'); os.makedirs(OUT, exist_ok=True)
L = np.load(labels_file); ix = {str(n): k for k, n in enumerate(L['names'])}
roi = [l.strip() for l in open(os.path.join(os.environ.get('MARIDA_PATH', os.path.join(os.path.dirname(os.path.dirname(REV_)), 'MARIDA_5Class')), 'splits', 'val_X.txt')) if l.strip()]
OO = L['labels'][[ix[n] for n in roi]]; YY = LUT[OO]; M = YY > 0; y, O = YY[M], OO[M]; del L, OO
assert len(roi) == 328 and len(y) == 193840
hist, P = {}, {}
ds = GenDEBRIS('val', transform=transforms.Compose([transforms.ToTensor()]), standardization=transforms.Normalize(bands_mean, bands_std))
P['Baseline', 0] = probs(os.path.join(BASE, 'checkpoints', 'best_model.pth'), ds, M)
P['D', 0] = np.load(os.path.join(REV_, 'D_hard_negative_mining', 'results', 'val_probabilities.npz'))['p'].astype(np.float64)
late = []
for e in range(41, 46): P_, R_, F_ = prf(cm_of(y, apply(probs(os.path.join(BASE, 'checkpoints', str(e), 'model.pth'), ds, M), None))); late.append([P_[0], R_[0], F_[0], F_.mean(), P_[4], F_[4]])
del ds
HC = ['val_P Marine Debris', 'val_R Marine Debris', 'val_F1 Marine Debris', 'val_macroF1', 'val_P Non-Pollutants', 'val_F1 Non-Pollutants']
lt = {('Baseline', 0): np.mean(late, 0), ('D', 0): pd.read_csv(os.path.join(REV_, 'D_hard_negative_mining', 'logs', 'training_history.csv')).tail(5)[HC].mean().values}
ep = {('Baseline', 0): 45, ('D', 0): 44}
for s in (1, 2):
    for m, f in (('Baseline', 'baseline'), ('D', 'D')):
        d = os.path.join(MS, f'{f}_seed{s}'); c = json.load(open(os.path.join(d, 'logs', 'config_train.json'))); assert c['seed'] == s and c['factor'] == (3 if m == 'D' else 1)
        h = pd.read_csv(os.path.join(d, 'logs', 'training_history.csv')); assert len(h) == 45 and (h.train_patches == 694).all() and (h.val_pixels == 193840).all() and (h.batches_without_label == 0).all()
        P[m, s] = np.load(os.path.join(d, 'results', 'val_probabilities.npz'))['p'].astype(np.float64); lt[m, s] = h.tail(5)[HC].mean().values; ep[m, s] = json.load(open(os.path.join(d, 'checkpoints', 'best_model.json')))['epoch']
CONF = [('Baseline', 'Baseline', None), ('Baseline + T 0.60 (A)', 'Baseline', .6), ('D', 'D', None), ('D + T 0.50', 'D', .5)]
oid = {v: k for k, v in ORIGINAL_CLASSES.items()}; rows, cms, origs = [], {}, {}
for name, m, T in CONF:
    for s in (0, 1, 2):
        q = apply(P[m, s], T); cm = cm_of(y, q); cms[name, s] = cm; p, r, f = prf(cm); tp = np.diag(cm); N = cm.sum(); po = tp.sum() / N; pe = (cm.sum(0) * cm.sum(1)).sum() / N**2
        tag = name.replace(' + ', '_').replace(' ', '_').replace('(', '').replace(')', ''); dd = os.path.join(OUT, 'per_seed', f'{tag}_seed{s}')
        save_evaluation(y, q, CLASS_IDS, CLASS_NAMES, 'val', dd, dd, f'{name}, seed {s}, validation', plots=False)
        ot = pd.DataFrame([[int(((O == k) & (q == c)).sum()) for c in CLASS_IDS] for k in G], index=[ORIGINAL_CLASSES[k] for k in G], columns=CLASS_NAMES); ot.to_csv(os.path.join(dd, 'val_original_class_vs_prediction.csv')); origs[name, s] = ot
        row = {'configuration': name, 'seed': s, 'epoch': ep[m, s], 'macro_f1': f.mean(), 'macro_precision': p.mean(), 'macro_recall': r.mean(), 'weighted_f1': float((cm.sum(1) / N * f).sum()), 'mean_iou': float((tp / (cm.sum(0) + cm.sum(1) - tp)).mean()), 'overall_accuracy': po, 'kappa': (po - pe) / (1 - pe)}
        for j, n in enumerate(CLASS_NAMES): row.update({f'{n} precision': p[j], f'{n} recall': r[j], f'{n} f1': f[j]})
        row['Marine Debris false alarms'] = int(cm[1:, 0].sum()); row['Marine Debris average precision'] = average_precision_score(y == 1, P[m, s][:, 0])
        row['Non-Pollutants false alarms'] = int(cm[:4, 4].sum())
        for o, good in (('Foam', 'Water'), ('Waves', 'Water'), ('Wakes', 'Water'), ('Ship', 'Non-Pollutants'), ('Natural Organic Material', 'Non-Pollutants')):
            row[f'{o}: correct'] = int(ot.loc[o, good]); row[f'{o}: as Marine Debris'] = int(ot.loc[o, 'Marine Debris'])
            if good == 'Water': row[f'{o}: as Non-Pollutants'] = int(ot.loc[o, 'Non-Pollutants'])
        rows.append(row)
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, 'val_all_runs.csv'), index=False); mets = [c for c in D.columns if c not in ('configuration', 'seed', 'epoch')]
order = [c[0] for c in CONF]; g = D.groupby('configuration')[mets]; mean, sd = g.mean().loc[order], g.std(ddof=1).loc[order]
ms = pd.DataFrame({c: [f'{mean.loc[c, m]:.3f} ± {sd.loc[c, m]:.3f}' if mean.loc[c, m] <= 1 and 'correct' not in m and ' as ' not in m else f'{mean.loc[c, m]:.1f} ± {sd.loc[c, m]:.1f}' for m in mets] for c in order}, index=mets); ms.to_csv(os.path.join(OUT, 'val_mean_sd.csv'), encoding='utf-8-sig')
pr = []
for a, b in (('D', 'Baseline'), ('D + T 0.50', 'Baseline'), ('D + T 0.50', 'Baseline + T 0.60 (A)')):
    for m in mets:
        d = D[D.configuration == a].set_index('seed')[m] - D[D.configuration == b].set_index('seed')[m]; h = tdist.ppf(.975, 2) * d.std(ddof=1) / np.sqrt(3)
        pr.append({'comparison': f'{a} minus {b}', 'metric': m, 'seed0': d[0], 'seed1': d[1], 'seed2': d[2], 'mean': d.mean(), 'sd': d.std(ddof=1), 't_ci95_low': d.mean() - h, 't_ci95_high': d.mean() + h, 'same_sign': bool((d > 0).all() or (d < 0).all())})
pr = pd.DataFrame(pr); pr.to_csv(os.path.join(OUT, 'val_paired_differences.csv'), index=False)
ltd = pd.DataFrame([{'model': k[0], 'seed': k[1], **dict(zip(['MD_precision', 'MD_recall', 'MD_f1', 'macro_f1', 'NonPoll_precision', 'NonPoll_f1'], v))} for k, v in lt.items()]).sort_values(['model', 'seed']); ltd.to_csv(os.path.join(OUT, 'val_mean_of_last_5_epochs.csv'), index=False)
ids = [f'{i} {n}' for i, n in zip(CLASS_IDS, CLASS_NAMES)]; pd.concat({f'{n}, seed {s}': pd.DataFrame(c, index=ids, columns=ids) for (n, s), c in cms.items()}).to_csv(os.path.join(OUT, 'val_confusion_matrices.csv'))
ab = ['Debris', 'Algae', 'Water', 'Sediment', 'Non-Poll.']; fig, axs = plt.subplots(len(CONF), 3, figsize=(14, 4.5 * len(CONF)))
for i, (n, _, _) in enumerate(CONF):
    for s in range(3):
        a, cm = axs[i, s], cms[n, s]; r = 100 * cm / cm.sum(1, keepdims=True); a.imshow(r, cmap='Blues', vmin=0, vmax=100); a.set_title(f'{n}, seed {s}'); a.set_xticks(range(5), ab, rotation=30, ha='right', fontsize=8); a.set_yticks(range(5), ab, fontsize=8)
        for u in range(5):
            for v in range(5): a.text(v, u, f'{cm[u, v]:,}\n{r[u, v]:.1f}%', ha='center', va='center', fontsize=7.5, color='white' if r[u, v] > 55 else 'black')
fig.suptitle('Validation confusion matrices (rows = true class; count and row %)', y=.995); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'val_confusion_matrices.png'), dpi=220)
show = ['Marine Debris precision', 'Marine Debris recall', 'Marine Debris f1', 'Non-Pollutants precision', 'Non-Pollutants recall', 'Non-Pollutants f1', 'macro_f1']; col = ['#444444', '#999999', '#1b9e77', '#66c2a5']
fig, ax = plt.subplots(figsize=(13, 5)); x = np.arange(len(show))
for j, n in enumerate(order):
    xx = x + (j - 1.5) * .2; ax.bar(xx, mean.loc[n, show], .19, yerr=sd.loc[n, show], color=col[j], label=n, capsize=3, alpha=.85)
    for s in range(3): ax.plot(xx + (s - 1) * .045, D[(D.configuration == n) & (D.seed == s)][show].values[0], 'o', ms=3.5, color='black', mfc='white')
ax.set_xticks(x, [k.replace('_', ' ').replace('f1', 'F1').replace('Marine Debris', 'Debris') for k in show]); ax.set_ylim(.5, 1); ax.set_ylabel('Validation score (axis starts at 0.5)'); ax.set_title('Three seeds: mean ± SD, dots = single runs'); ax.legend(ncol=4, loc='upper left', fontsize=8); ax.grid(axis='y', alpha=.3); ax.set_axisbelow(True); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'val_mean_sd.png'), dpi=300)
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 300)
print(D.set_index(['configuration', 'seed']).T.round(4).to_string()); print(ms.to_string()); print(pr.round(4).to_string()); print(ltd.round(4).to_string())
for k, c in cms.items(): print(k); print(c)
