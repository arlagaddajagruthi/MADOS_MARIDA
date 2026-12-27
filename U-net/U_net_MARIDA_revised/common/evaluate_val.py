# -*- coding: utf-8 -*-
'''
evaluate_val.py <experiment folder> - VALIDATION evaluation of one retrained experiment (the test split is never loaded).
1. arg-max result of best_model.pth (best validation macro F1), same files as Experiment A
2. Marine Debris threshold re-tuned on validation with the rule of Experiment A (same grid, recall floor 0.77)
3. threshold-free comparison: Marine Debris precision at fixed recall and average precision, from p(Marine Debris)
4. paired bootstrap over validation scenes against the baseline (arg-max)
'''
import os, sys, json
sys.dont_write_bytecode = True
REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); BASE = os.path.join(os.path.dirname(REV), 'MARIDA')
sys.path.insert(0, os.path.join(BASE, 'code'))
import numpy as np, pandas as pd, torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, precision_recall_curve
from classes import *
from unet import UNet
from dataloader import GenDEBRIS, bands_mean, bands_std, labels_file
from eval_utils import save_evaluation
FLOOR, GRID = 0.77, [round(.5 + .05 * k, 2) for k in range(10)]
G = [k for k in range(1, 16) if MAPPING[k]]
cm_of = lambda a, b: np.bincount((a - 1) * 5 + b - 1, minlength=25).reshape(5, 5)
def prf(cm):
    t = np.diag(cm).astype(float); P = t / np.maximum(cm.sum(0), 1); R = t / np.maximum(cm.sum(1), 1); return P, R, 2 * P * R / np.maximum(P + R, 1e-12)
def apply(p, T):
    b = p.argmax(1) + 1
    if T is None: return b
    q = p.copy(); q[:, 0] = -1; return np.where((b == 1) & (p[:, 0] < T), q.argmax(1) + 1, b)
def select(p, y):
    best = (-1, None)
    for T in [None] + GRID:
        _, r, f = prf(cm_of(y, apply(p, T)))
        if r[0] >= FLOOR and f.mean() > best[0]: best = (f.mean(), T)
    return best[1], best[0] > 0
def probs(ckpt, ds, M):
    m = UNet(11, NUM_CLASSES, 16); m.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True)); m.eval()
    with torch.no_grad(): P = np.concatenate([torch.softmax(m(x), 1).numpy() for x, _ in DataLoader(ds, batch_size=5)])
    return P.transpose(0, 2, 3, 1)[M].astype(np.float64)
def fp_table(O, q): return {ORIGINAL_CLASSES[k]: int(((O == k) & (q == 1)).sum()) for k in G if MAPPING[k] != 1}

def main(exp):
    out = os.path.join(REV, exp, 'results')
    ds = GenDEBRIS('val', transform=transforms.Compose([transforms.ToTensor()]), standardization=transforms.Normalize(bands_mean, bands_std))
    Y = np.stack(ds.y); M = Y > 0; y = Y[M]; L = np.load(labels_file); ix = {str(n): k for k, n in enumerate(L['names'])}
    O = L['labels'][[ix[str(n)] for n in ds.ROIs]][M]; scene = np.array([str(n).rsplit('_', 1)[0] for n in ds.ROIs])[np.nonzero(M)[0]]; U = np.unique(scene)
    pb = probs(os.path.join(BASE, 'checkpoints', 'best_model.pth'), ds, M); pe = probs(os.path.join(REV, exp, 'checkpoints', 'best_model.pth'), ds, M)
    assert (cm_of(y, apply(pb, None)) == pd.read_csv(os.path.join(BASE, 'results', 'confusion_matrices', 'val_confusion_matrix_counts.csv'), index_col=0).values).all()
    best = json.load(open(os.path.join(REV, exp, 'checkpoints', 'best_model.json'))); assert abs(best['macroF1'] - prf(cm_of(y, apply(pe, None)))[2].mean()) < 1e-6
    T, feasible = select(pe, y); S = {'experiment': exp, 'selected_epoch': best['epoch'], 'selected_threshold': T, 'recall_floor_reachable': bool(feasible), 'variants': {}}
    sw = []
    for t in [None] + GRID:
        P, R, F = prf(cm_of(y, apply(pe, t))); sw.append({'threshold': t or 'argmax', 'macro_f1': F.mean(), **{f'{n} {k}': v[j] for j, n in enumerate(CLASS_NAMES) for k, v in (('precision', P), ('recall', R), ('f1', F))}})
    pd.DataFrame(sw).to_csv(os.path.join(out, 'val_threshold_sweep.csv'), index=False)
    for name, t in {'argmax': None, **({f'T_{T:.2f}': T} if T else {})}.items():
        q = apply(pe, t); d = os.path.join(out, name); ov, pc, cm = save_evaluation(y, q, CLASS_IDS, CLASS_NAMES, 'val', d, d, f'{exp} validation, {name}')
        pd.DataFrame([[int(((O == k) & (q == c)).sum()) for c in CLASS_IDS] for k in G], index=[ORIGINAL_CLASSES[k] for k in G], columns=CLASS_NAMES).to_csv(os.path.join(d, 'val_original_class_vs_prediction.csv'))
        S['variants'][name] = {'overall': ov, 'per_class': pc.to_dict('records'), 'confusion_matrix': cm.tolist(), 'debris_false_positives': fp_table(O, q)}
    for tag, p in (('baseline', pb), ('experiment', pe)):
        pr, rc, _ = precision_recall_curve(y == 1, p[:, 0])
        S[f'ranking_{tag}'] = {'average_precision': average_precision_score(y == 1, p[:, 0]), **{f'precision_at_recall_{r}': float(pr[rc >= r].max()) for r in (.75, .77, .80, .85)}}
    A = {}
    for tag, p, t in (('b', pb, None), ('a', pb, .6), ('e', pe, None)): A[tag] = np.stack([cm_of(y[scene == u], apply(p, t)[scene == u]) for u in U])
    rng = np.random.default_rng(0); D = []
    while len(D) < 2000:
        k = rng.integers(0, len(U), len(U)); b, e = A['b'][k].sum(0), A['e'][k].sum(0)
        if (b.sum(1) == 0).any(): continue
        (x1, r1, f1), (x2, r2, f2) = prf(b), prf(e); D.append([x2[0] - x1[0], r2[0] - r1[0], f2[0] - f1[0], f2.mean() - f1.mean()])
    D = np.array(D); S['bootstrap_argmax_minus_baseline'] = {n: {'ci95': np.quantile(D[:, j], [.025, .975]).round(4).tolist(), 'share_improved': float((D[:, j] > 0).mean())} for j, n in enumerate(['MD precision', 'MD recall', 'MD F1', 'macro F1'])}
    h = pd.read_csv(os.path.join(REV, exp, 'logs', 'training_history.csv')); assert len(h) == 45 and (h.train_patches == 694).all() and (h.val_pixels == 193840).all()
    l = h.tail(5); S['last_5_epochs_mean_min_max'] = {c: [l[c].mean(), l[c].min(), l[c].max()] for c in ('val_P Marine Debris', 'val_R Marine Debris', 'val_F1 Marine Debris', 'val_macroF1')}
    json.dump(S, open(os.path.join(out, 'summary.json'), 'w'), indent=1); np.savez_compressed(os.path.join(out, 'val_probabilities.npz'), p=pe.astype(np.float32))
    for n, v in S['variants'].items(): print(n); print(pd.DataFrame(v['per_class']).round(4).to_string(index=False)); print('macro F1', round(v['overall']['macro_f1'], 4)); print(np.array(v['confusion_matrix'])); print(v['debris_false_positives'])
    print(json.dumps({k: v for k, v in S.items() if k != 'variants'}, indent=1))
if __name__ == '__main__': main(sys.argv[1])
