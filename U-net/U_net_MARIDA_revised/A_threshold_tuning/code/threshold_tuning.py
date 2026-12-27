# -*- coding: utf-8 -*-
'''
Experiment A: Marine Debris probability threshold on the UNCHANGED baseline U-Net. VALIDATION SPLIT ONLY.

Rule: the baseline label is the arg-max class. A pixel labelled Marine Debris keeps that label only if
p(Marine Debris) >= T; otherwise it gets its second most probable class. Nothing else changes.

Selection rule, fixed before the run: among T = 0.50, 0.55, ..., 0.95 and "no threshold", the highest validation
macro F1 with Marine Debris recall >= 0.77.
Everything is imported from ../../../MARIDA/code (read only; no bytecode is written there). The test split is never loaded.
'''
import os, sys, json, hashlib
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
BASE = os.path.join(os.path.dirname(os.path.dirname(EXP)), 'MARIDA')
sys.path.insert(0, os.path.join(BASE, 'code'))
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from classes import CLASS_IDS, CLASS_NAMES, CONSOLIDATED_CLASSES, ORIGINAL_CLASSES, MAPPING, NUM_CLASSES
from unet import UNet
from dataloader import GenDEBRIS, bands_mean, bands_std, labels_file
from eval_utils import save_evaluation, compute_metrics

RECALL_FLOOR, GRID, CHECK = 0.77, [round(.5 + .05 * k, 2) for k in range(10)], 0.6
RES, VIS = os.path.join(EXP, 'results'), os.path.join(EXP, 'visualizations')
CKPT = os.path.join(BASE, 'checkpoints', 'best_model.pth')
MD = 1
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
h0 = sha(CKPT)

# ---------------------------------------------------------------- baseline probabilities on validation
model = UNet(11, NUM_CLASSES, 16); model.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=True)); model.eval()
ds = GenDEBRIS('val', transform=transforms.Compose([transforms.ToTensor()]), standardization=transforms.Normalize(bands_mean, bands_std))
P = []
with torch.no_grad():
    for x, _ in DataLoader(ds, batch_size=5, shuffle=False): P.append(torch.softmax(model(x), 1).numpy())
P = np.concatenate(P).transpose(0, 2, 3, 1); Y = np.stack(ds.y); M = Y > 0
L = np.load(labels_file); ix = {str(n): k for k, n in enumerate(L['names'])}
O = L['labels'][[ix[str(n)] for n in ds.ROIs]][M]
scene = np.array([str(n).rsplit('_', 1)[0] for n in ds.ROIs])[np.nonzero(M)[0]]
p, y = P[M].astype(np.float64), Y[M]
base = p.argmax(1) + 1
p2 = p.copy(); p2[:, 0] = -1; second = p2.argmax(1) + 1
def apply(T): return base if T is None else np.where((base == MD) & (p[:, 0] < T), second, base)
ref = pd.read_csv(os.path.join(BASE, 'results', 'confusion_matrices', 'val_confusion_matrix_counts.csv'), index_col=0).values
cm_of = lambda a, b: np.bincount((a - 1) * 5 + b - 1, minlength=25).reshape(5, 5)
assert (cm_of(y, base) == ref).all(), 'arg-max does not reproduce the saved baseline validation matrix'
def prf(cm):
    t = np.diag(cm).astype(float); P_ = t / np.maximum(cm.sum(0), 1); R_ = t / np.maximum(cm.sum(1), 1)
    return P_, R_, 2 * P_ * R_ / np.maximum(P_ + R_, 1e-12)

# ---------------------------------------------------------------- sweep
def row(T):
    ov, pc, _ = compute_metrics(y, apply(T), CLASS_IDS, CLASS_NAMES)
    r = {'threshold': 'argmax (baseline)' if T is None else T, **{k: ov[k] for k in ('macro_precision', 'macro_recall', 'macro_f1', 'weighted_f1', 'mean_iou', 'overall_accuracy', 'cohen_kappa')}}
    for _, c in pc.iterrows():
        for m in ('precision', 'recall', 'f1', 'iou'): r[f'{c.class_name} {m}'] = c[m]
    return r
sweep = pd.DataFrame([row(T) for T in [None] + GRID]); sweep.to_csv(os.path.join(RES, 'val_threshold_sweep.csv'), index=False)
ok = sweep[sweep['Marine Debris recall'] >= RECALL_FLOOR]; sel = ok.loc[ok.macro_f1.idxmax(), 'threshold']
sel = None if isinstance(sel, str) else float(sel)
fine = pd.DataFrame([{'T': T, 'r': prf(cm_of(y, apply(T)))} for T in np.arange(.30, .991, .01)])

# ---------------------------------------------------------------- full evaluation: baseline, 0.6, selected
variants = {'baseline_argmax': None, 'T_0.60': CHECK}
if sel not in (None, CHECK): variants[f'T_{sel:.2f}_selected'] = sel
G = [k for k in range(1, 16) if MAPPING[k]]
fp = {}
for name, T in variants.items():
    q = apply(T)
    save_evaluation(y, q, CLASS_IDS, CLASS_NAMES, 'val', os.path.join(RES, name), os.path.join(RES, name), f'U-Net validation, {name}')
    sub = pd.DataFrame([[int(((O == k) & (q == c)).sum()) for c in CLASS_IDS] for k in G], index=[f'{ORIGINAL_CLASSES[k]} ({CONSOLIDATED_CLASSES[MAPPING[k]]})' for k in G], columns=CLASS_NAMES)
    sub.to_csv(os.path.join(RES, name, 'val_original_class_vs_prediction.csv'))
    fp[name] = sub['Marine Debris']
fpt = pd.DataFrame(fp); fpt.insert(0, 'labelled_pixels', [int((O == k).sum()) for k in G]); fpt = fpt[[MAPPING[k] != MD for k in G]]
fpt.loc['Total false positives'] = fpt.sum(); fpt.to_csv(os.path.join(RES, 'val_marine_debris_false_positives_by_original_class.csv'))

# ---------------------------------------------------------------- what happened to the relabelled pixels
def moved(T):
    m = (base == MD) & (p[:, 0] < T); s = second[m]; t = y[m]
    return {'relabelled': int(m.sum()), 'now_correct': int((s == t).sum()), 'true_debris_lost': int((t == MD).sum()), 'still_wrong_other_class': int(((s != t) & (t != MD)).sum()),
            'new_label': {CONSOLIDATED_CLASSES[c]: int((s == c).sum()) for c in CLASS_IDS if c != MD}}

# ---------------------------------------------------------------- robustness over scenes (pixels of one scene are not independent)
U = np.unique(scene); CB = np.stack([cm_of(y[scene == u], base[scene == u]) for u in U]); C6 = np.stack([cm_of(y[scene == u], apply(CHECK)[scene == u]) for u in U])
CT = {T: np.stack([cm_of(y[scene == u], apply(T)[scene == u]) for u in U]) for T in GRID}
rng = np.random.default_rng(0); D = []
while len(D) < 2000:
    k = rng.integers(0, len(U), len(U)); b, c = CB[k].sum(0), C6[k].sum(0)
    if (b.sum(1) == 0).any(): continue                         # every class must be present
    (pb, rb, fb), (pc, rc, fc) = prf(b), prf(c); D.append([pc[0] - pb[0], rc[0] - rb[0], fc[0] - fb[0], fc.mean() - fb.mean(), *(fc[1:] - fb[1:])])
D = np.array(D); cols = ['MD precision', 'MD recall', 'MD F1', 'macro F1'] + [n + ' F1' for n in CLASS_NAMES[1:]]
boot = {c: {'ci95': np.quantile(D[:, j], [.025, .975]).round(4).tolist(), 'share_of_resamples_improved': float((D[:, j] > 0).mean())} for j, c in enumerate(cols)}
loso, held = {}, np.zeros((5, 5), int)
for j, u in enumerate(U):                                      # choose T without scene u, apply it to u
    keep = np.arange(len(U)) != j; best = (prf(CB[keep].sum(0))[2].mean(), None)
    for T in GRID:
        _, r, f = prf(CT[T][keep].sum(0))
        if r[0] >= RECALL_FLOOR and f.mean() > best[0]: best = (f.mean(), T)
    loso[str(u)] = best[1]; held += (CB if best[1] is None else CT[best[1]])[j]
hp, hr, hf = prf(held); bp, br, bf = prf(CB.sum(0))
per_scene = pd.DataFrame([{'scene': str(u), 'debris_pixels': int(CB[j][0].sum()), 'TP_base': int(CB[j][0, 0]), 'TP_0.6': int(C6[j][0, 0]), 'FP_base': int(CB[j][1:, 0].sum()), 'FP_0.6': int(C6[j][1:, 0].sum())} for j, u in enumerate(U)])
per_scene.to_csv(os.path.join(RES, 'val_per_scene_T_0.60.csv'), index=False)
summary = {'split': 'validation only', 'pixels': int(len(y)), 'baseline_checkpoint_sha256': h0, 'recall_floor': RECALL_FLOOR, 'grid': GRID, 'selected_threshold': sel,
           'relabelled_at_0.6': moved(CHECK), 'relabelled_at_selected': moved(sel) if sel else None,
           'paired_scene_bootstrap_0.6_minus_baseline': boot,
           'leave_one_scene_out': {'chosen_T_when_scene_left_out': loso, 'held_out_MD_P_R_F1': [hp[0], hr[0], hf[0]], 'held_out_macro_f1': hf.mean(), 'baseline_MD_P_R_F1': [bp[0], br[0], bf[0]], 'baseline_macro_f1': bf.mean()}}
json.dump(summary, open(os.path.join(RES, 'summary.json'), 'w'), indent=2)

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(1, 2, figsize=(14, 5)); t = fine['T'].values
for j, (n, c) in enumerate([('precision', '#1f77b4'), ('recall', '#d62728'), ('F1', '#2ca02c')]): ax[0].plot(t, [r[j][0] for r in fine['r']], color=c, label=n, lw=2)
ax[0].axhline(RECALL_FLOOR, color='grey', ls='--', lw=1, label=f'recall floor {RECALL_FLOOR}'); ax[0].set_title('Marine Debris (validation)')
for j, (n, c) in enumerate(zip(CLASS_NAMES, ['#e41a1c', '#2ca02c', '#1f3b8c', '#e6c229', '#8c564b'])): ax[1].plot(t, [r[2][j] for r in fine['r']], color=c, label=n, lw=1.6)
ax[1].plot(t, [r[2].mean() for r in fine['r']], 'k', lw=2.5, label='macro F1'); ax[1].set_ylim(.5, 1.01); ax[1].set_title('F1 of every class (validation)')
for a in ax: a.axvline(CHECK, color='k', ls=':', lw=1.2, label='T = 0.6'); a.set_xlabel('Marine Debris threshold T'); a.grid(alpha=.3); a.legend(fontsize=8, loc='lower left')
fig.tight_layout(); fig.savefig(os.path.join(VIS, 'val_threshold_curves.png'), dpi=300)
keys = [i for i in fpt.index if i != 'Total false positives' and fpt.loc[i, 'baseline_argmax'] >= 5]
keys.sort(key=lambda i: -fpt.loc[i, 'baseline_argmax']); wv = [i for i in fpt.index if i.startswith('Waves')]; keys += [w for w in wv if w not in keys]
fig, ax = plt.subplots(figsize=(10, 4.8)); xx = np.arange(len(keys)); n = len(variants)
for j, v in enumerate(variants): ax.bar_label(ax.bar(xx + (j - (n - 1) / 2) * .8 / n, fpt.loc[keys, v], .8 / n, label=v), fontsize=8)
ax.set_xticks(xx, [k.split(' (')[0] for k in keys], rotation=20, ha='right'); ax.set_ylabel('Pixels wrongly called Marine Debris'); ax.set_title('Validation false positives by original class'); ax.legend(); ax.grid(axis='y', alpha=.3); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(VIS, 'val_false_positives_by_original_class.png'), dpi=300)
assert sha(CKPT) == h0
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(sweep.round(4).T.to_string()); print(fpt.to_string()); print(per_scene.to_string(index=False)); print(json.dumps(summary, indent=1)); print('DONE, test split not loaded')
