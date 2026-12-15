# -*- coding: utf-8 -*-
'''
class_mapping.py - original -> consolidated class mapping (defined in config.py), its validation, the consolidated
label cubes used for training, and the class distribution report written BEFORE training.

Adapted from Random Forest/MADOS/consolidated_classes/class_mapping.py (same checks, same output files), but it
works on the MariNeXt label cubes: <cache>/labels_<split>.npy (int8, 0..14 = original class - 1, -1 = unannotated,
written by the 19-channel pipeline's "prepare" stage) -> <labels_cache>/labels_<split>.npy (0..5, -1 unchanged).
The 19-channel feature cubes are not copied: the consolidated model reads them directly.

Checks: every original class id has exactly one target; every target is a consolidated class or the ignore label;
every consolidated class receives at least one original class; every original id found in the data is mapped;
pixel counts are preserved by the mapping (per split and per class); unannotated pixels stay unannotated.

Output: <out>/class_distribution/
  class_mapping.csv, original_class_counts.csv, consolidated_class_counts.csv,
  mapping_validation.json, class_distribution_report.md, consolidated_class_distribution.png
'''
import os
import json
import numpy as np
import pandas as pd

import config as C
import visualize as viz

SPLITS = ['train', 'val', 'test']
CLASS_IDS = sorted(C.CONSOLIDATED_CLASSES)
plt = viz.plt


def md_table(df):
    '''DataFrame -> Markdown table (DataFrame.to_markdown without the optional tabulate dependency).'''
    fmt = lambda v: '' if isinstance(v, float) and np.isnan(v) else (f'{v:,}' if isinstance(v, (int, np.integer)) else str(v))
    rows = ['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '---|' * len(df.columns)]
    rows += ['| ' + ' | '.join(fmt(v) for v in r) + ' |' for r in df.itertuples(index=False)]
    return '\n'.join(rows)


def validate_mapping():
    errors = []
    orig, cons = set(C.ORIGINAL_CLASSES), set(C.CONSOLIDATED_CLASSES)
    if set(C.MAPPING) != orig:
        errors.append(f'mapping keys {sorted(set(C.MAPPING) ^ orig)} differ from the original classes')
    bad_t = {k: v for k, v in C.MAPPING.items() if v not in cons and v != C.IGNORE_ID}
    if bad_t:
        errors.append(f'targets that are not consolidated classes: {bad_t}')
    empty = [c for c in cons if c not in C.MAPPING.values()]
    if empty:
        errors.append(f'consolidated classes without an original class: {empty}')
    if any(v == C.IGNORE_ID for v in C.MAPPING.values()):
        errors.append('the MariNeXt label cubes have no "ignored" class: map every original class')
    return errors


def mapping_table():
    rows = []
    for oid, oname in sorted(C.ORIGINAL_CLASSES.items()):
        nid = C.MAPPING[oid]
        rows.append({'original_id': oid, 'original_name': oname, 'consolidated_id': nid,
                     'consolidated_name': C.CONSOLIDATED_CLASSES.get(nid, C.IGNORE_NAME),
                     'use': 'excluded (ignored)' if nid == C.IGNORE_ID else 'train + evaluate'})
    return pd.DataFrame(rows)


def map_label_cube(src, dst, log):
    '''15-class label cube -> 6-class label cube (memory map, patch by patch). Returns per-class counts.'''
    Y = np.load(src, mmap_mode='r')
    out = np.lib.format.open_memmap(dst + '.tmp.npy', 'w+', np.int8, Y.shape)
    lut = np.full(256, -2, np.int16)                   # index = original 0-based label + 1 (so -1 -> 0)
    lut[0] = -1
    lut[1:1 + len(C.INDEX_MAP_15_TO_6)] = C.INDEX_MAP_15_TO_6
    k15, k6 = len(C.ORIGINAL_CLASSES), C.NUM_CLASSES
    c15 = np.zeros(k15, np.int64); c6 = np.zeros(k6, np.int64); unl_in = unl_out = 0
    for i in range(Y.shape[0]):
        y = np.asarray(Y[i]).astype(np.int16)
        if y.min() < -1 or y.max() >= k15:
            raise SystemExit(f'{src}: patch {i} has unknown label ids {sorted(set(np.unique(y).tolist()) - set(range(-1, k15)))}')
        z = lut[y + 1]
        if (z == -2).any():
            raise SystemExit(f'{src}: patch {i} has unmapped label ids')
        out[i] = z.astype(np.int8)
        c15 += np.bincount(y[y >= 0], minlength=k15); c6 += np.bincount(z[z >= 0], minlength=k6)
        unl_in += int((y < 0).sum()); unl_out += int((z < 0).sum())
    out.flush(); del out
    os.replace(dst + '.tmp.npy', dst)
    return c15, c6, unl_in, unl_out


def main(cache, labels_cache, out, log):
    os.makedirs(labels_cache, exist_ok=True)
    d = os.path.join(out, 'class_distribution'); os.makedirs(d, exist_ok=True)
    errors = validate_mapping()
    for e in errors:
        log('ERROR ' + e)
    if errors:
        raise SystemExit('Invalid class mapping')
    mt = mapping_table()
    mt.to_csv(os.path.join(d, 'class_mapping.csv'), index=False)
    log('mapping:\n' + mt.to_string(index=False))

    orig_counts, cons_counts, checks = {}, {}, {}
    for split in SPLITS:
        src = os.path.join(cache, f'labels_{split}.npy'); dst = os.path.join(labels_cache, f'labels_{split}.npy')
        if not os.path.exists(src):
            raise FileNotFoundError(f'{src} missing: run the 19-channel pipeline stages "prepare features" first')
        c15, c6, unl_in, unl_out = map_label_cube(src, dst, log)
        for fn in [f'names_{split}.txt']:
            open(os.path.join(labels_cache, fn), 'w', encoding='utf-8').write(open(os.path.join(cache, fn), encoding='utf-8').read())
        orig_counts[split] = {o: int(c15[o - 1]) for o in C.ORIGINAL_CLASSES}
        cons_counts[split] = {C.IGNORE_ID: 0, **{c: int(c6[c - 1]) for c in CLASS_IDS}}
        for cid in CLASS_IDS:      # each consolidated count must equal the sum of its original classes
            expect = sum(orig_counts[split][o] for o, t in C.MAPPING.items() if t == cid)
            assert expect == cons_counts[split][cid], (split, cid, expect, cons_counts[split][cid])
        assert c15.sum() == c6.sum() and unl_in == unl_out, (split, 'pixel counts not preserved')
        checks[split] = {'labelled_pixels': int(c15.sum()), 'ignored_pixels (mapped to 0)': 0,
                         'unlabelled_pixels (class 0 in _cl)': unl_in, 'pixels_used': int(c6.sum()),
                         'original_classes_absent': [C.ORIGINAL_CLASSES[k] for k, v in orig_counts[split].items() if v == 0],
                         'consolidated_classes_absent': [C.CONSOLIDATED_CLASSES[k] for k in CLASS_IDS if cons_counts[split][k] == 0]}
        log(f'labels {split}: {c15.sum():,} annotated pixels mapped 15 -> {C.NUM_CLASSES} classes -> {dst}')

    ot = mt[['original_id', 'original_name', 'consolidated_id', 'consolidated_name']].copy()
    for s in SPLITS:
        ot[s] = ot['original_id'].map(orig_counts[s])
    ot['total'] = ot[SPLITS].sum(axis=1)
    ot.to_csv(os.path.join(d, 'original_class_counts.csv'), index=False)

    ct = pd.DataFrame({'consolidated_id': [C.IGNORE_ID] + CLASS_IDS,
                       'consolidated_name': [C.IGNORE_NAME] + [C.CONSOLIDATED_CLASSES[i] for i in CLASS_IDS]})
    ct['original_classes'] = ct['consolidated_id'].map(
        lambda c: ', '.join(C.ORIGINAL_CLASSES[o] for o, t in sorted(C.MAPPING.items()) if t == c))
    for s in SPLITS:
        ct[s] = ct['consolidated_id'].map(cons_counts[s])
        used = ct.loc[ct.consolidated_id != C.IGNORE_ID, s].sum()
        ct[s + '_%_of_used'] = np.where(ct.consolidated_id == C.IGNORE_ID, np.nan, 100 * ct[s] / used).round(3)
    ct['total'] = ct[SPLITS].sum(axis=1)
    ct.to_csv(os.path.join(d, 'consolidated_class_counts.csv'), index=False)

    lw = pd.DataFrame({'class': C.CLASSES, 'abbr': C.CLASS_ABBR, 'pixel_distribution_p': C.CLASS_DISTR,
                       'loss_weight_1/ln(1.03+p)': 1.0 / np.log(1.03 + C.CLASS_DISTR.astype(np.float64))})
    lw.to_csv(os.path.join(d, 'loss_class_weights.csv'), index=False)

    json.dump({'dataset': C.DATASET, 'mapping_errors': errors, 'per_split': checks,
               'every_original_class_mapped': True, 'counts_preserved': True,
               'labels_cache': os.path.abspath(labels_cache)},
              open(os.path.join(d, 'mapping_validation.json'), 'w', encoding='utf-8'), indent=2)

    used = ct[ct.consolidated_id != C.IGNORE_ID]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(used)); wdt = 0.27
    for i, s in enumerate(SPLITS):
        ax.bar(x + (i - 1) * wdt, used[s], wdt, label=s)
    ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(used['consolidated_name'], rotation=20, ha='right')
    ax.set_ylabel('Labelled pixels (log scale)')
    ax.set_title(f'{C.DATASET}: consolidated class distribution (MariNeXt patches)')
    ax.legend(); ax.grid(axis='y', alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(d, 'consolidated_class_distribution.png'), dpi=300); plt.close(fig)

    with open(os.path.join(d, 'class_distribution_report.md'), 'w', encoding='utf-8') as f:
        f.write(f'# {C.DATASET}: original -> consolidated class mapping and distribution (MariNeXt)\n\n')
        f.write('Validation: every original class is mapped exactly once, every consolidated class has at '
                'least one source class, and per-class pixel counts are preserved by the mapping.\n\n')
        f.write('## Mapping\n\n' + md_table(mt) + '\n\n')
        f.write('## Original class pixel counts (labelled pixels)\n\n' + md_table(ot) + '\n\n')
        f.write('## Consolidated class pixel counts\n\n' + md_table(ct) + '\n\n')
        f.write('## Loss weights (original MariNeXt rule, distribution summed over merged classes)\n\n'
                + md_table(lw) + '\n\n')
        f.write('## Ignored / excluded pixels\n\n')
        for s in SPLITS:
            f.write(f'- **{s}**: {checks[s]}\n')
    log('consolidated counts:\n' + ct.to_string(index=False))
    log(f'class distribution report written to {d}')
