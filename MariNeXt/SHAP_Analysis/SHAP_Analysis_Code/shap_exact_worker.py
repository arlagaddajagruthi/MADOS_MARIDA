"""
Exact SHAP (Shapley values + SHAP interaction values) for MariNeXt with the 11 Sentinel-2
bands as players.

Explainer choice
----------------
MariNeXt is a deep convolutional network (MSCAN encoder + Hamburger/NMF decoder), so
TreeSHAP does not apply. Gradient-based explainers (DeepExplainer/GradientExplainer) need
autograd, and the Hamburger NMF step makes gradients a poor proxy. Because the feature set is
small (M = 11 bands), the Shapley values can be computed EXACTLY by evaluating the trained
network on all 2^11 = 2048 band coalitions. This is what shap.ExactExplainer does; here it is
implemented directly because the `shap` package could not be installed.

Value function
--------------
v(S) = MariNeXt output when only bands in S are kept; bands not in S are replaced by their
dataset mean reflectance (0 after standardisation), i.e. a "baseline / interventional"
Shapley value with the dataset mean as reference. The dataset mean is also what MariNeXt's own
pipeline substitutes for missing (NaN) band values, so "absent band" == "band at its mean".
The band is replaced over the whole patch, so spatial texture of that band is removed too.

Outputs explained (all from the same 2048 forward passes):
  * per-pixel logits of all 15 classes (low-res 60x60 maps; bilinear upsampling to 240x240
    is linear, so Shapley maps upsample exactly)
  * per-pixel logits and softmax probabilities at sampled annotated pixels
  * region-level targets: mean logit / mean probability of class c over the pixels annotated
    as c in the patch (stored for every coalition so any exact Shapley quantity, interaction
    or deletion curve can be recomputed offline)

The Hamburger NMF bases are random at every forward in the original model (RAND_INIT=True);
one fixed draw (seed 0) is used for all coalitions and patches (common random numbers),
otherwise v(S) would be noisy and Shapley values undefined.

Usage: python shap_exact_worker.py MADOS_ROOT MODEL.pth OUT_DIR patch1 patch2 ...
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import sys, time, math, itertools, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from marinext_numpy import MariNeXtNumpy, resize_bilinear, softmax
from mados_io import load_patch

M = 11
N_COAL = 2 ** M
BATCH = 16
PIX_PER_CLASS = 300
PAIRS = list(itertools.combinations(range(M), 2))


def coalition_matrices():
    masks = ((np.arange(N_COAL)[:, None] >> np.arange(M)[None, :]) & 1).astype(np.float32)
    size = masks.sum(1).astype(int)
    f = math.factorial
    w = lambda s: f(s) * f(M - s - 1) / f(M) if 0 <= s <= M - 1 else 0.0       # Shapley weight
    w2 = lambda s: f(s) * f(M - s - 2) / f(M - 1) if 0 <= s <= M - 2 else 0.0  # interaction index weight
    C = np.where(masks == 1, [[w(s - 1)] for s in size], [[-w(s)] for s in size]).astype(np.float64)
    D = np.zeros((N_COAL, len(PAIRS)))
    for p, (i, j) in enumerate(PAIRS):
        a, b = masks[:, i] == 1, masks[:, j] == 1
        D[a & b, p] = [w2(s - 2) for s in size[a & b]]
        D[a ^ b, p] = [-w2(s - 1) for s in size[a ^ b]]
        nn = ~a & ~b
        D[nn, p] = [w2(s) for s in size[nn]]
    return masks, C, D


def interaction_matrix(phi, I_pairs):
    """Lundberg SHAP interaction values: off-diag = I_ij / 2, diag = phi_i - sum_j off."""
    n = phi.shape[0]
    out = np.zeros((n, M, M))
    for p, (i, j) in enumerate(PAIRS):
        out[:, i, j] = out[:, j, i] = I_pairs[:, p] / 2
    for i in range(M):
        out[:, i, i] = phi[:, i] - out[:, i, :].sum(1)
    return out


def run_patch(model, bases, root, name, out_dir):
    x, raw, lab = load_patch(root, name)
    masks, C, D = coalition_matrices()
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    # sampled annotated pixels (<= PIX_PER_CLASS per class), deterministic per patch
    pix = []
    for c in range(15):
        idx = np.flatnonzero(lab.ravel() == c)
        if len(idx):
            pix.append(np.sort(rng.choice(idx, min(len(idx), PIX_PER_CLASS), replace=False)))
    pix = np.concatenate(pix)
    py, px = np.unravel_index(pix, lab.shape)
    present = [c for c in range(15) if (lab == c).any()]
    region = {c: (lab == c) for c in present}

    phi_low = np.zeros((M, 15, 60, 60))
    V_pix = np.zeros((N_COAL, len(pix), 15), np.float32)
    V_reg_logit = np.full((N_COAL, 15), np.nan, np.float32)
    V_reg_prob = np.full((N_COAL, 15), np.nan, np.float32)
    for s in range(0, N_COAL, BATCH):
        mk = masks[s:s + BATCH]
        X = x[None] * mk[:, :, None, None]
        low = model.forward(X, bases=bases, upsample=False)            # (B,15,60,60)
        phi_low += np.einsum('bi,bchw->ichw', C[s:s + BATCH], low.astype(np.float64))
        full = resize_bilinear(low.transpose(0, 2, 3, 1), 240, 240).transpose(0, 3, 1, 2)
        prob = softmax(full, 1)
        V_pix[s:s + BATCH] = full[:, :, py, px].transpose(0, 2, 1)
        for c in present:
            V_reg_logit[s:s + BATCH, c] = full[:, c][:, region[c]].mean(1)
            V_reg_prob[s:s + BATCH, c] = prob[:, c][:, region[c]].mean(1)

    # pixel-level exact Shapley values (logit and probability space)
    Vp = V_pix.reshape(N_COAL, -1).astype(np.float64)
    phi_pix_logit = (C.T @ Vp).reshape(M, len(pix), 15).transpose(1, 2, 0)      # (npix,15,11)
    P = softmax(V_pix, 2).reshape(N_COAL, -1).astype(np.float64)
    phi_pix_prob = (C.T @ P).reshape(M, len(pix), 15).transpose(1, 2, 0)
    true = lab[py, px]
    pred = V_pix[N_COAL - 1].argmax(1)
    Vt = V_pix[:, np.arange(len(pix)), true].astype(np.float64)               # (2048,npix)
    It = (D.T @ Vt).T                                                          # (npix,55)
    inter_true = interaction_matrix(phi_pix_logit[np.arange(len(pix)), true], It)

    np.savez_compressed(
        os.path.join(out_dir, f'{name}.npz'),
        name=name, pix_y=py, pix_x=px, label=true, pred=pred,
        raw=raw[:, py, px].T, xnorm=x[:, py, px].T,
        base_logit=V_pix[0], full_logit=V_pix[N_COAL - 1],
        phi_logit=phi_pix_logit.astype(np.float32), phi_prob=phi_pix_prob.astype(np.float32),
        inter_true_logit=inter_true.astype(np.float32),
        phi_map_low=phi_low.astype(np.float32),
        V_reg_logit=V_reg_logit, V_reg_prob=V_reg_prob,
        label_map=lab.astype(np.int8), rgb=raw[[3, 2, 1]].astype(np.float32),
        pred_map=resize_bilinear(model.forward(x[None], bases=bases, upsample=False)
                                 .transpose(0, 2, 3, 1), 240, 240)[0].argmax(-1).astype(np.int8),
        raw_full=raw.astype(np.float16))


if __name__ == '__main__':
    root, pth, out = sys.argv[1:4]
    names = sys.argv[4:]
    os.makedirs(out, exist_ok=True)
    model = MariNeXtNumpy(pth, nmf_seed=0)
    bases = model.new_bases(1)[0]           # one fixed NMF initialisation (seed 0)
    for n in names:
        if os.path.exists(os.path.join(out, f'{n}.npz')):
            continue
        t = time.time()
        run_patch(model, bases, root, n, out)
        print(n, 'done in', round(time.time() - t, 1), 's', flush=True)
