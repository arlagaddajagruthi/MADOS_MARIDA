"""
Exact NumPy re-implementation of the MariNeXt forward pass (inference mode).

It loads the *trained* MariNeXt checkpoint (marinext_k.pth) and reproduces, layer by layer,
the computation of
    MariNeXt/marinext/marinext_wrapper.py           (forward = decode_head(backbone(x)))
    MariNeXt/marinext/mmseg/models/backbones/mscan.py  (MSCAN, SegNeXt encoder)
    MariNeXt/marinext/mmseg/models/decode_heads/ham_head.py (LightHamHead, NMF2D "Hamburger")
with the config  marinext.tiny.240x240.mados.py  (in_chans=11, dims 32/64/160/256,
mlp ratios 8/8/4/4, depths 3/3/5/2, MD_R=16, 15 classes).

Why a NumPy port: neither the analysis machine nor the linked computer had PyTorch, and
package installation was blocked. The weights are the original trained weights; no layer is
simplified or approximated. Inference-time semantics are used: BatchNorm with running
statistics, dropout / drop-path disabled, NMF with EVAL_STEPS=7.

The only stochastic element of MariNeXt is the random initialisation of the NMF bases in the
Hamburger module (RAND_INIT=True: new uniform-random bases on every forward pass, also at
test time). Here the bases are drawn from a seeded NumPy generator and can be held fixed
(common random numbers), which is required for Shapley values to be well defined.

Layout: tensors are NHWC float32 internally.
"""
import numpy as np
try:
    from scipy.special import erf
except ImportError:  # high-precision fallback (|error| < 1.2e-7, below float32 resolution of GELU)
    def erf(x):
        x = np.asarray(x, np.float64)
        s = np.sign(x)
        a = np.abs(x)
        t = 1.0 / (1.0 + 0.5 * a)
        # Numerical Recipes erfc approximation (fractional error < 1.2e-7)
        y = t * np.exp(-a * a - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
            t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
            t * (-0.82215223 + t * 0.17087277)))))))))
        return (s * (1.0 - y)).astype(np.float32)

from pth_loader import load_pth

BAND_NAMES = ['B1 (442nm)', 'B2 (492nm)', 'B3 (559nm)', 'B4 (665nm)', 'B5 (704nm)',
              'B6 (739nm)', 'B7 (780nm)', 'B8 (833nm)', 'B8A (864nm)', 'B11 (1610nm)',
              'B12 (2186nm)']
BAND_SHORT = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']
WAVELENGTHS = [442, 492, 559, 665, 704, 739, 780, 833, 864, 1610, 2186]

# from MariNeXt/utils/dataset.py
BANDS_MEAN = np.array([0.0582676, 0.05223386, 0.04381474, 0.0357083, 0.03412902, 0.03680401,
                       0.03999107, 0.03566642, 0.03965081, 0.0267993, 0.01978944], np.float32)
BANDS_STD = np.array([0.03240627, 0.03432253, 0.0354812, 0.0375769, 0.03785412, 0.04992323,
                      0.05884482, 0.05545856, 0.06423746, 0.04211187, 0.03019115], np.float32)

# from MariNeXt/utils/assets.py (MADOS classes, label value k+1 -> index k)
CLASS_NAMES = ['Marine Debris', 'Dense Sargassum', 'Sparse Floating Algae',
               'Natural Organic Material', 'Ship', 'Oil Spill', 'Marine Water',
               'Sediment-Laden Water', 'Foam', 'Turbid Water', 'Shallow Water', 'Waves & Wakes',
               'Oil Platform', 'Jellyfish', 'Sea snot']

EPS = 1e-5


def gelu(x):
    return (0.5 * x * (1.0 + erf(x * np.float32(1 / np.sqrt(2))))).astype(np.float32)


def conv1x1(x, w, b=None):
    # x: (B,H,W,C), w: (O,C,1,1)
    y = x @ w[:, :, 0, 0].T
    if b is not None:
        y += b
    return y


def conv_kxk(x, w, b, stride, pad):
    # dense conv, x (B,H,W,C), w (O,C,kh,kw)
    O, C, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    B, Hp, Wp, _ = xp.shape
    Ho = (Hp - kh) // stride + 1
    Wo = (Wp - kw) // stride + 1
    y = np.zeros((B, Ho, Wo, O), np.float32)
    for i in range(kh):
        for j in range(kw):
            patch = xp[:, i:i + stride * (Ho - 1) + 1:stride, j:j + stride * (Wo - 1) + 1:stride, :]
            y += patch @ w[:, :, i, j].T
    if b is not None:
        y += b
    return y


def dwconv(x, w, b, ph, pw):
    # depthwise conv, stride 1. w (C,1,kh,kw)
    C, _, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (ph, ph), (pw, pw), (0, 0)))
    B, H, W, _ = x.shape
    y = np.empty_like(x)
    y[...] = b
    for i in range(kh):
        for j in range(kw):
            y += xp[:, i:i + H, j:j + W, :] * w[:, 0, i, j]
    return y


def bn(x, p):
    scale = p['weight'] / np.sqrt(p['running_var'] + EPS)
    return x * scale + (p['bias'] - p['running_mean'] * scale)


def layernorm(x, p):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + EPS) * p['weight'] + p['bias']


def groupnorm(x, p, groups=32):
    B, H, W, C = x.shape
    g = x.reshape(B, H * W, groups, C // groups)
    mu = g.mean(axis=(1, 3), keepdims=True)
    var = ((g - mu) ** 2).mean(axis=(1, 3), keepdims=True)
    g = (g - mu) / np.sqrt(var + EPS)
    return g.reshape(B, H, W, C) * p['weight'] + p['bias']


def bilinear_matrix(n_in, n_out):
    """PyTorch F.interpolate(mode='bilinear', align_corners=False) as a matrix (n_out, n_in)."""
    M = np.zeros((n_out, n_in), np.float32)
    scale = n_in / n_out
    for o in range(n_out):
        src = (o + 0.5) * scale - 0.5
        if src < 0:
            src = 0.0
        i0 = int(np.floor(src))
        i0 = min(i0, n_in - 1)
        i1 = min(i0 + 1, n_in - 1)
        lam = src - i0
        M[o, i0] += 1 - lam
        M[o, i1] += lam
    return M


def resize_bilinear(x, Ho, Wo):
    B, H, W, C = x.shape
    if (H, W) == (Ho, Wo):
        return x
    My = bilinear_matrix(H, Ho)
    Mx = bilinear_matrix(W, Wo)
    y = np.einsum('oh,bhwc->bowc', My, x, optimize=True)
    y = np.einsum('pw,bowc->bopc', Mx, y, optimize=True)
    return y.astype(np.float32)


class MariNeXtNumpy:
    def __init__(self, pth_path, nmf_seed=0):
        sd = load_pth(pth_path)
        self.p = {k: (v.astype(np.float32) if v.dtype != np.int64 else v) for k, v in sd.items()}
        self.depths = [3, 3, 5, 2]
        self.rng = np.random.default_rng(nmf_seed)
        self.fixed_bases = None

    def g(self, prefix):
        n = len(prefix) + 1
        return {k[n:]: v for k, v in self.p.items() if k.startswith(prefix + '.')}

    # ---------------- backbone ----------------
    def block(self, x, pre):
        P = self.p
        h = bn(x, self.g(pre + '.norm1'))
        a = pre + '.attn'
        s = conv1x1(h, P[a + '.proj_1.weight'], P[a + '.proj_1.bias'])
        s = gelu(s)
        u = s
        sg = a + '.spatial_gating_unit'
        attn = dwconv(s, P[sg + '.conv0.weight'], P[sg + '.conv0.bias'], 2, 2)
        a0 = dwconv(attn, P[sg + '.conv0_1.weight'], P[sg + '.conv0_1.bias'], 0, 3)
        a0 = dwconv(a0, P[sg + '.conv0_2.weight'], P[sg + '.conv0_2.bias'], 3, 0)
        a1 = dwconv(attn, P[sg + '.conv1_1.weight'], P[sg + '.conv1_1.bias'], 0, 5)
        a1 = dwconv(a1, P[sg + '.conv1_2.weight'], P[sg + '.conv1_2.bias'], 5, 0)
        a2 = dwconv(attn, P[sg + '.conv2_1.weight'], P[sg + '.conv2_1.bias'], 0, 10)
        a2 = dwconv(a2, P[sg + '.conv2_2.weight'], P[sg + '.conv2_2.bias'], 10, 0)
        attn = attn + a0 + a1 + a2
        attn = conv1x1(attn, P[sg + '.conv3.weight'], P[sg + '.conv3.bias'])
        s = attn * u
        s = conv1x1(s, P[a + '.proj_2.weight'], P[a + '.proj_2.bias'])
        s = s + h                                   # shortcut = input of SpatialAttention
        x = x + P[pre + '.layer_scale_1'] * s
        h = bn(x, self.g(pre + '.norm2'))
        m = pre + '.mlp'
        h = conv1x1(h, P[m + '.fc1.weight'], P[m + '.fc1.bias'])
        h = dwconv(h, P[m + '.dwconv.dwconv.weight'], P[m + '.dwconv.dwconv.bias'], 1, 1)
        h = gelu(h)
        h = conv1x1(h, P[m + '.fc2.weight'], P[m + '.fc2.bias'])
        return x + P[pre + '.layer_scale_2'] * h

    def backbone(self, x):
        P = self.p
        outs = []
        for i in range(4):
            pe = f'backbone.patch_embed{i + 1}'
            if i == 0:
                x = conv_kxk(x, P[pe + '.proj.0.weight'], P[pe + '.proj.0.bias'], 2, 1)
                x = gelu(bn(x, self.g(pe + '.proj.1')))
                x = conv_kxk(x, P[pe + '.proj.3.weight'], P[pe + '.proj.3.bias'], 2, 1)
                x = bn(x, self.g(pe + '.proj.4'))
            else:
                x = conv_kxk(x, P[pe + '.proj.weight'], P[pe + '.proj.bias'], 2, 1)
                x = bn(x, self.g(pe + '.norm'))
            for j in range(self.depths[i]):
                x = self.block(x, f'backbone.block{i + 1}.{j}')
            x = layernorm(x, self.g(f'backbone.norm{i + 1}'))
            outs.append(x)
        return outs

    # ---------------- decode head ----------------
    def new_bases(self, B, D=256, R=16):
        b = self.rng.random((B, D, R), dtype=np.float32)
        return b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)

    def nmf(self, x, bases):
        # x: (B,H,W,C) -> (B, D=C, N)
        B, H, W, C = x.shape
        X = x.reshape(B, H * W, C).transpose(0, 2, 1)            # (B,D,N)
        Xt = X.transpose(0, 2, 1)                                # (B,N,D)
        coef = Xt @ bases                                         # (B,N,R)
        coef = coef - coef.max(-1, keepdims=True)
        coef = np.exp(coef)
        coef /= coef.sum(-1, keepdims=True)                       # softmax(inv_t=1)
        for _ in range(7):                                        # EVAL_STEPS
            num = Xt @ bases
            den = coef @ (bases.transpose(0, 2, 1) @ bases)
            coef = coef * num / (den + 1e-6)
            num = X @ coef
            den = bases @ (coef.transpose(0, 2, 1) @ coef)
            bases = bases * num / (den + 1e-6)
        num = Xt @ bases
        den = coef @ (bases.transpose(0, 2, 1) @ bases)
        coef = coef * num / (den + 1e-6)
        Y = bases @ coef.transpose(0, 2, 1)                       # (B,D,N)
        return Y.transpose(0, 2, 1).reshape(B, H, W, C)

    def head(self, feats, bases):
        P = self.p
        H, W = feats[0].shape[1:3]
        x = np.concatenate([resize_bilinear(f, H, W) for f in feats], axis=-1)
        d = 'decode_head'
        x = conv1x1(x, P[d + '.squeeze.conv.weight'])
        x = np.maximum(groupnorm(x, self.g(d + '.squeeze.gn')), 0)
        e = conv1x1(x, P[d + '.hamburger.ham_in.conv.weight'], P[d + '.hamburger.ham_in.conv.bias'])
        e = np.maximum(e, 0)
        e = self.nmf(e, bases)
        e = conv1x1(e, P[d + '.hamburger.ham_out.conv.weight'])
        e = groupnorm(e, self.g(d + '.hamburger.ham_out.gn'))
        x = np.maximum(x + e, 0)
        x = conv1x1(x, P[d + '.align.conv.weight'])
        x = np.maximum(groupnorm(x, self.g(d + '.align.gn')), 0)
        return conv1x1(x, P[d + '.conv_seg.weight'], P[d + '.conv_seg.bias'])  # (B,60,60,15)

    def forward(self, x_nchw, bases=None, upsample=True):
        """x_nchw: normalised input (B,11,H,W). Returns logits (B,15,H,W) (upsampled
        bilinearly like evaluation.py) or at 1/4 resolution if upsample=False."""
        x = np.ascontiguousarray(np.asarray(x_nchw, np.float32).transpose(0, 2, 3, 1))
        B = x.shape[0]
        if bases is None:
            bases = self.new_bases(B)
        elif bases.ndim == 2:
            bases = np.broadcast_to(bases, (B,) + bases.shape).copy()
        feats = self.backbone(x)
        out = self.head(feats, bases)
        if upsample:
            out = resize_bilinear(out, x.shape[1], x.shape[2])
        return out.transpose(0, 3, 1, 2)


def softmax(z, axis=1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)
