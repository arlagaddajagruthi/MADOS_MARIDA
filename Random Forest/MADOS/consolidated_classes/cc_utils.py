# -*- coding: utf-8 -*-
'''
cc_utils.py - shared helpers of the consolidated-class Random Forest experiments:
paths of results_consolidated/, logging, label mapping, feature cleaning and loading.
All dataset-specific settings live in configuration/config.py.
'''
import os
import sys
import json
import logging
import numpy as np
import pandas as pd

CC_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(CC_ROOT, 'configuration'))
import config as C  # noqa: E402

SUBDIRS = ['features', 'class_distribution', 'confusion_matrices', 'metrics', 'predictions',
           'feature_importance', 'top_k_results', 'models', 'logs']
DIRS = {k: os.path.join(C.RESULTS, k) for k in SUBDIRS}
FEATURES_H5 = os.path.join(DIRS['features'], 'features_original_labels.h5')
SPLITS = ['train', 'val', 'test']

BAND_FEATURES = C.FEATURES[:11]
INDEX_FEATURES = C.FEATURES[11:19]
TEXTURE_FEATURES = C.FEATURES[19:]
FEATURE_GROUP = {**{f: 'Spectral band' for f in BAND_FEATURES},
                 **{f: 'Spectral index' for f in INDEX_FEATURES},
                 **{f: 'GLCM texture' for f in TEXTURE_FEATURES}}
GROUP_COLOR = {'Spectral band': '#4C72B0', 'Spectral index': '#55A868', 'GLCM texture': '#C44E52'}

CLASS_IDS = sorted(C.CONSOLIDATED_CLASSES)
CLASS_NAMES = [C.CONSOLIDATED_CLASSES[i] for i in CLASS_IDS]


def ensure_dirs():
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)


def get_logger(name):
    ensure_dirs()
    lg = logging.getLogger(name)
    if lg.handlers:
        return lg
    lg.setLevel(logging.INFO)
    lg.propagate = False
    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh = logging.FileHandler(os.path.join(DIRS['logs'], name + '.log'), mode='a', encoding='utf-8')
    sh = logging.StreamHandler(sys.stdout)
    for h in (fh, sh):
        h.setFormatter(fmt)
        lg.addHandler(h)
    return lg


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, default=conv)


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


# ------------------------------------------------------------------ labels
def _lut():
    lut = np.full(256, -1, dtype=np.int16)
    for k, v in C.MAPPING.items():
        lut[k] = v
    return lut


def map_labels(orig):
    '''Original class IDs -> consolidated IDs (IGNORE_ID = excluded). Unknown IDs raise.'''
    orig = np.asarray(orig).astype(np.int64)
    if orig.min() < 0 or orig.max() > 255:
        raise ValueError('class id out of range')
    out = _lut()[orig]
    if (out < 0).any():
        raise ValueError(f'Unmapped original class ids: {sorted(set(orig[out < 0].tolist()))}')
    return out.astype(np.int16)


def map_label_image(cl):
    '''Label raster (0 = unlabelled) -> consolidated raster; unlabelled and ignored -> IGNORE_ID (0).'''
    out = np.zeros(cl.shape, dtype=np.uint8)
    lab = cl > 0
    out[lab] = map_labels(cl[lab])
    return out


# ------------------------------------------------------------------ features
def clean_features(X):
    '''Same NaN handling for train / val / test / maps (as the existing predicted-mask code):
    bands -> dataset band mean, indices and textures -> 0. +-inf (division by zero in an index)
    are treated like NaN. Returns float32 copy and the number of replaced values per feature.'''
    X = np.array(X, dtype=np.float32, copy=True)
    counts = {}
    for j, f in enumerate(C.FEATURES):
        bad = ~np.isfinite(X[:, j])
        counts[f] = int(bad.sum())
        if counts[f]:
            X[bad, j] = C.BANDS_MEAN[j] if j < 11 else 0.0
    return X, counts


def load_split(split):
    return pd.read_hdf(FEATURES_H5, split)


def confidence_weight(conf):
    '''1 / confidence level (High=1, Moderate=2, Low=3), as in the existing train_eval.py.'''
    conf = np.asarray(conf)
    valid = np.isin(conf, [1, 2, 3])
    w = np.ones(len(conf), dtype=np.float64)
    w[valid] = 1.0 / conf[valid]
    return w, int((~valid).sum())


def prepare_split(split):
    '''Loads a split, maps the labels and drops ignored pixels.'''
    df = load_split(split)
    df['label'] = map_labels(df['orig_class'].values)
    n_ignored = int((df['label'] == C.IGNORE_ID).sum())
    df = df[df['label'] != C.IGNORE_ID].reset_index(drop=True)
    assert list(df[C.FEATURES].columns) == C.FEATURES
    X, nan_counts = clean_features(df[C.FEATURES].values)
    y = df['label'].values.astype(np.int64)
    w, bad_conf = confidence_weight(df['conf'].values)
    return dict(df=df, X=X, y=y, w=w, n_ignored=n_ignored, nan_counts=nan_counts, invalid_conf=bad_conf)


def new_rf():
    '''A fresh, unfitted copy of the existing RF pipeline (StandardScaler + RF, same hyper-parameters
    and random_state) from <dataset>/random_forest/random_forest.py.
    oob_score is switched off: it does not change how the trees are built, and it cannot be computed
    when the forest is grown in resumable chunks (see fit_rf_resumable).'''
    from sklearn.base import clone
    sys.path.insert(0, os.path.join(C.RF_ROOT, 'random_forest'))
    import random_forest as existing_rf
    model = clone(existing_rf.rf_classifier)
    model.set_params(verbose=False, rf__oob_score=False)
    return model


# ------------------------------------------------------------------ resumable execution
# A time budget lets every stage stop cleanly and continue in the next call (used on machines that
# limit how long one process may run). With no budget (default) everything runs in one go.
import time  # noqa: E402
WORK = os.environ.get('CC_WORK', os.path.join(C.RESULTS, '_work'))   # checkpoints (safe to delete when done)


class OutOfTime(Exception):
    pass


class Budget:
    def __init__(self, seconds=0):
        self.deadline = time.time() + seconds if seconds and seconds > 0 else float('inf')

    def remaining(self):
        return self.deadline - time.time()

    def check(self, need=0.0):
        if time.time() + need > self.deadline:
            raise OutOfTime()


def fit_rf_resumable(name, X, y, w, budget, log):
    '''Grows the RF in chunks with warm_start, checkpointing after every chunk. sklearn draws the seeds of
    later trees exactly as in a single fit, so the final forest equals model.fit(X, y) with all trees at once.
    Returns (model, total fitting seconds).'''
    from joblib import dump as jdump, load as jload
    os.makedirs(WORK, exist_ok=True)
    ck = os.path.join(WORK, f'{name}_fit.joblib')
    mp = ck + '.json'
    if os.path.exists(ck):
        model, meta = jload(ck), load_json(mp)
    else:
        model = new_rf()
        meta = {'target': int(model.named_steps['rf'].n_estimators), 'seconds': 0.0, 'per_tree': None}
    rf = model.named_steps['rf']
    rf.set_params(warm_start=True)
    done = len(getattr(rf, 'estimators_', []))
    while done < meta['target']:
        left = meta['target'] - done
        if meta['per_tree'] is None:
            step = min(4, left)                                   # probe
        else:
            avail = budget.remaining() - 25 - 0.15 * done           # margin for saving the checkpoint
            step = left if avail == float('inf') else int(avail / (meta['per_tree'] * 1.25))
            step = min(left, step)
            if step > 4:
                step -= step % 4
            if step < 1:
                raise OutOfTime()
        rf.set_params(n_estimators=done + step)
        t = time.time()
        model.fit(X, y, rf__sample_weight=w)
        dt = time.time() - t
        meta['seconds'] += dt
        meta['per_tree'] = dt / step
        done = len(rf.estimators_)
        if done < meta['target'] or budget.remaining() != float('inf'):
            jdump(model, ck)
            save_json(meta, mp)
        log.info(f'  {name}: {done}/{meta["target"]} trees ({dt:.0f} s for {step}, {meta["per_tree"]:.1f} s/tree)')
    rf.set_params(warm_start=False)
    return model, meta['seconds']


def predict_resumable(model, X, key, budget, chunk=50000):
    '''model.predict(X) in chunks with a checkpoint (WORK/<key>.npy).'''
    os.makedirs(WORK, exist_ok=True)
    p = os.path.join(WORK, f'pred_{key}.npy')
    pm = p + '.json'
    if os.path.exists(pm):
        st = load_json(pm)
        if st['n'] == len(X) and st['done'] == len(X):
            return np.load(p)
        arr = np.load(p)
    else:
        st = {'n': len(X), 'done': 0, 'sec_per_row': None}
        arr = np.zeros(len(X), dtype=np.int16)
    while st['done'] < len(X):
        s = st['done']
        n = min(chunk, len(X) - s)
        if st['sec_per_row']:
            budget.check(n * st['sec_per_row'] * 1.3 + 5)
        t = time.time()
        arr[s:s + n] = model.predict(X[s:s + n])
        st['sec_per_row'] = (time.time() - t) / n
        st['done'] = s + n
        if st['done'] < len(X) or budget.remaining() != float('inf'):
            np.save(p, arr)
            save_json(st, pm)
    return arr
