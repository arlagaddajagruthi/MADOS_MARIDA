"""
Self-test, run before training (takes < 1 min on Colab):

 1. pure-PyTorch MariNeXt loads a published 11-band checkpoint with strict=True;
 2. with fixed NMF bases its logits equal the reference logits in selftest_reference.npz
    (produced by the independently validated NumPy port used for SHAP_Analysis / Test_Evaluation);
 3. the 19-channel model builds, runs forward + backward and has the expected output shape;
 4. the CHW augmentation reproduces MADOS.join_transform (HWC) draw for draw;
 5. vscp() reproduces ../utils/vscp.py;
 6. spectral indices are finite and inside their valid ranges on the reference patches.
Usage: python selftest.py --checkpoint ../marinext/trained_models/1/marinext_1.pth
"""
import os, sys, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config as C
from spectral_indices import compute_indices
from engine import PatchDataset, vscp


def check(ok, msg):
    print(('PASS  ' if ok else 'FAIL  ') + msg, flush=True)
    return ok


def original_join_transform(image, target):            # copy of ../utils/dataset.py (HWC)
    f = [1, 0, -1, 2, 2][np.random.randint(0, 5)]
    def flip(a, code):
        return np.flip(a, code) if code != -1 else np.fliplr(np.flipud(a))
    if f != 2:
        image, target = flip(image, f), flip(target, f)
    if np.random.random() < 0.8:
        k = np.random.randint(0, 4)
        image, target = np.rot90(image, k, (1, 0)), np.rot90(target, k, (1, 0))
    return image, target


def original_vscp(image, target):                       # copy of ../utils/vscp.py
    n = image.shape[0] // 2
    it = image[:n * 2].copy(); tt = target[:n * 2].copy(); ia, ta = [], []
    for i in range(n):
        it[i, :, tt[i + n] != -1] = it[i + n, :, tt[i + n] != -1]; ia.append(it[i].copy())
        tt[i, tt[i + n] != -1] = tt[i + n, tt[i + n] != -1]; ta.append(tt[i].copy())
    return np.stack(ia), np.stack(ta)


def numpy_checks(ref):
    ok = True
    rng = np.random.default_rng(0)
    for trial in range(40):
        x = rng.normal(size=(19, 24, 24)).astype(np.float32); y = rng.integers(-1, 15, (24, 24))
        np.random.seed(trial); a, b = PatchDataset.augment(x, y)
        np.random.seed(trial); a2, b2 = original_join_transform(x.transpose(1, 2, 0), y[:, :, None])
        ok &= np.array_equal(a, a2.transpose(2, 0, 1)) and np.array_equal(b, b2[:, :, 0])
    ok = check(ok, 'augmentation identical to MADOS.join_transform (40 random draws)') and ok
    img = rng.normal(size=(5, 19, 16, 16)).astype(np.float32)
    tgt = np.where(rng.random((5, 16, 16)) < 0.3, rng.integers(0, 15, (5, 16, 16)), -1)
    a, b = vscp(img, tgt); a2, b2 = original_vscp(img, tgt)
    ok = check(np.array_equal(a, a2) and np.array_equal(b, b2) and a.shape[0] == 2, 'vscp identical to utils/vscp.py (5 -> +2 patches)') and ok
    raw = ref['x'] * C.BANDS_STD[None, :, None, None] + C.BANDS_MEAN[None, :, None, None]
    ind = compute_indices(raw)
    nd = [C.INDICES.index(k) for k in C.NORMALIZED_DIFFERENCE]
    ok = check(np.isfinite(ind).all() and ind.shape == (2, 8, 240, 240) and np.abs(ind[:, nd]).max() <= 1.0,
               f'spectral indices finite, shape {ind.shape}, normalised differences in [-1, 1]') and ok
    return ok


def torch_checks(ref, ckpt):
    import torch
    from model import MariNeXt
    ok = True
    m = MariNeXt(in_chans=11).eval()
    sd = torch.load(ckpt, map_location='cpu')
    sd = {k.replace('decoder', 'decode_head'): v for k, v in sd.items() if 'proj1' not in k and 'proj2' not in k}
    res = m.load_state_dict(sd, strict=True)
    ok = check(not res.missing_keys and not res.unexpected_keys, f'checkpoint {os.path.basename(ckpt)} loads with strict=True ({len(sd)} tensors)') and ok
    m.decode_head.hamburger.ham.fixed_bases = torch.from_numpy(ref['bases'])
    with torch.no_grad():
        lo = m(torch.from_numpy(ref['x'])).numpy()
    diff = np.abs(lo - ref['logits_quarter']).max(); scale = np.abs(ref['logits_quarter']).max()
    ok = check(diff < 1e-3 * max(scale, 1), f'logits match the NumPy reference (max |diff| {diff:.2e}, max |logit| {scale:.1f})') and ok
    with torch.no_grad():
        up = torch.nn.functional.interpolate(torch.from_numpy(lo), size=(240, 240), mode='bilinear', align_corners=False)
    agree = (up.argmax(1).numpy() == ref['pred']).mean()
    ok = check(agree > 0.999, f'upsampled arg-max agrees with reference on {100 * agree:.3f}% of pixels') and ok
    m19 = MariNeXt(in_chans=19).train()
    x = torch.randn(7, 19, 240, 240); y = torch.randint(-1, 15, (7, 240, 240))
    out = torch.nn.functional.interpolate(m19(x), size=(240, 240), mode='bilinear', align_corners=False)
    loss = torch.nn.functional.cross_entropy(out, y, ignore_index=-1); loss.backward()
    g = m19.backbone.patch_embed1.proj[0].weight.grad
    ok = check(out.shape == (7, 15, 240, 240) and torch.isfinite(loss) and g is not None and g.shape[1] == 19,
               f'19-channel model: forward {tuple(out.shape)}, finite loss {loss.item():.3f}, gradients reach the 19-channel stem') and ok
    n11 = sum(p.numel() for p in m.parameters()); n19 = sum(p.numel() for p in m19.parameters())
    ok = check(n19 - n11 == 8 * 16 * 9, f'parameters: 11-band {n11:,}, 19-channel {n19:,} (+{n19 - n11} in the first conv only)') and ok
    return ok


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    a = p.parse_args()
    ref = np.load(os.path.join(HERE, 'selftest_reference.npz'))
    ok = numpy_checks(ref)
    ok = torch_checks(ref, a.checkpoint) and ok
    print('\nSELF-TEST ' + ('PASSED' if ok else 'FAILED'))
    sys.exit(0 if ok else 1)
