"""Evaluate several MariNeXt checkpoints on the test split (same protocol as test_eval_worker.py).
Usage: python test_eval_multirun.py MADOS_ROOT TEST_LIST OUT_ROOT WORKER_ID N_WORKERS run1.pth run2.pth ...
Writes OUT_ROOT/run_<k>/<patch>.npz ; checkpoints are processed one after another."""
import os, sys, re, time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from marinext_numpy import MariNeXtNumpy
from mados_io import load_patch
from test_eval_worker import views, unview, cm, K

root, lst, out_root, wid, nw = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
names = [l.strip() for l in open(lst) if l.strip()][wid::nw]
for pth in sys.argv[6:]:
    run = re.search(r'marinext_(\d+)\.pth', pth).group(1)
    out = os.path.join(out_root, f'run_{run}'); os.makedirs(out, exist_ok=True)
    model = MariNeXtNumpy(pth, nmf_seed=0)
    for name in names:
        f = os.path.join(out, f'{name}.npz')
        if os.path.exists(f):
            continue
        t = time.time()
        x, raw, lab = load_patch(root, name)
        model.rng = np.random.default_rng(0)
        pv = model.forward(views(x)).argmax(1)
        back = unview(pv)
        pred_tta = np.stack([(back == c).sum(0) for c in range(K)]).argmax(0)
        m = lab >= 0; y = lab[m]
        tmp = f + '.tmp.npz'
        np.savez_compressed(tmp, cm_tta=cm(y, pred_tta[m]), cm_single=cm(y, pv[0][m]),
                            n_annotated=int(m.sum()), n_pixels=int(lab.size),
                            pred_tta_annotated=pred_tta[m].astype(np.int8), label_annotated=y.astype(np.int8))
        os.replace(tmp, f)
        print(run, name, round(time.time() - t, 1), flush=True)
