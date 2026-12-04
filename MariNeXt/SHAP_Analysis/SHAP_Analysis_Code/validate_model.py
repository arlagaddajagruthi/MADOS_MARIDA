"""Validate the NumPy MariNeXt port: run it over a MADOS split and score annotated pixels.
Usage: python validate_model.py MADOS_ROOT MODEL.pth SPLIT OUT_DIR START END [seedcheck]"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from marinext_numpy import MariNeXtNumpy
from mados_io import load_patch

root, pth, split, out, s, e = sys.argv[1:7]
s, e = int(s), int(e)
os.makedirs(out, exist_ok=True)
lst = split if os.path.isfile(split) else os.path.join(root, 'splits', f'{split}_X.txt')
split = os.path.splitext(os.path.basename(split))[0] if os.path.isfile(split) else split
names = [l.strip() for l in open(lst) if l.strip()][s:e]
m = MariNeXtNumpy(pth, nmf_seed=0)
cm = np.zeros((15, 15), np.int64)          # rows true, cols predicted
cm_seed = np.zeros(2, np.int64)            # [agree, total] between two NMF seeds
m2 = MariNeXtNumpy(pth, nmf_seed=123) if len(sys.argv) > 7 and sys.argv[7] == 'seedcheck' else None
t = time.time()
for i in range(0, len(names), 4):
    batch = [load_patch(root, n) for n in names[i:i + 4]]
    X = np.stack([b[0] for b in batch]); Y = np.stack([b[2] for b in batch])
    P = m.forward(X).argmax(1)
    msk = Y >= 0
    np.add.at(cm, (Y[msk], P[msk]), 1)
    if m2 is not None:
        P2 = m2.forward(X).argmax(1)
        cm_seed += [int((P2[msk] == P[msk]).sum()), int(msk.sum())]
np.save(os.path.join(out, f'cm_{split}_{s}_{e}.npy'), cm)
np.save(os.path.join(out, f'seed_{split}_{s}_{e}.npy'), cm_seed)
print('done', s, e, len(names), round(time.time() - t, 1), 's')
