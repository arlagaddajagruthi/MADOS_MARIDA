"""
MariNeXt test-split evaluation, reproducing MariNeXt/marinext/evaluation.py (default settings):
  * batch = 1 patch, test-time augmentation ON: 8 views = rot90 k in {0,1,2,3} x {identity, hflip}
  * per view: logits -> bilinear upsample to 240x240 -> softmax -> argmax
  * views mapped back to the original orientation, pixel-wise majority vote (torch.mode);
    ties are resolved to the smallest class index (as torch.mode does for equal counts)
  * only annotated pixels (label != -1) are scored
NMF bases of the Hamburger head are random in the original model; as in evaluation.py, the
generator is re-seeded with 0 before every patch, so predictions are deterministic.

Also records the plain single-pass prediction (view k=0, no flip) for reference.

Usage: python test_eval_worker.py MADOS_ROOT MODEL.pth OUT_DIR patch1 patch2 ...
Writes OUT_DIR/<patch>.npz with 15x15 confusion matrices (rows = ground truth, cols = predicted).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from marinext_numpy import MariNeXtNumpy
from mados_io import load_patch

K = 15


def views(x):
    out = []
    for k in range(4):
        r = np.rot90(x, k, axes=(-2, -1))
        out.append(r)
        out.append(r[..., ::-1])                      # horizontal flip (last axis)
    return np.ascontiguousarray(np.stack(out))


def unview(p):
    """p: (8,H,W) label maps of the 8 views -> back to original orientation."""
    out = []
    for k in range(4):
        out.append(np.rot90(p[2 * k], -k, axes=(-2, -1)))
        out.append(np.rot90(p[2 * k + 1][..., ::-1], -k, axes=(-2, -1)))
    return np.stack(out)


def cm(y, p):
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K)


if __name__ == '__main__':
    root, pth, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    model = MariNeXtNumpy(pth, nmf_seed=0)
    for name in sys.argv[4:]:
        f = os.path.join(out, f'{name}.npz')
        if os.path.exists(f):
            continue
        t = time.time()
        x, raw, lab = load_patch(root, name)
        model.rng = np.random.default_rng(0)          # seed_all(0) before every patch
        logits = model.forward(views(x))              # (8,15,240,240)
        pv = logits.argmax(1)                         # softmax is monotonic -> same argmax
        back = unview(pv)                             # (8,240,240)
        counts = np.stack([(back == c).sum(0) for c in range(K)])
        pred_tta = counts.argmax(0)                   # mode; ties -> smallest index
        pred_single = pv[0]
        m = lab >= 0
        y = lab[m]
        np.savez_compressed(f, cm_tta=cm(y, pred_tta[m]), cm_single=cm(y, pred_single[m]),
                            n_annotated=int(m.sum()), n_pixels=int(lab.size))
        print(name, round(time.time() - t, 1), 's', flush=True)
