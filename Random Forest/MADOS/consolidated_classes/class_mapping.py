# -*- coding: utf-8 -*-
'''
class_mapping.py - original -> consolidated class mapping (defined in configuration/config.py),
its validation, and the class distribution report written BEFORE training.

Checks: every original class id has exactly one target; every target is a consolidated class or the
ignore label; every consolidated class receives at least one original class; every original id found
in the data is mapped; pixel counts are preserved by the mapping.

Output: results_consolidated/class_distribution/
  class_mapping.csv, original_class_counts.csv, consolidated_class_counts.csv,
  mapping_validation.json, class_distribution_report.md, consolidated_class_distribution.png
'''
import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cc_utils import (C, DIRS, SPLITS, CLASS_IDS, get_logger, save_json, load_json,  # noqa: E402
                      load_split, map_labels)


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
    return errors


def mapping_table():
    rows = []
    for oid, oname in sorted(C.ORIGINAL_CLASSES.items()):
        nid = C.MAPPING[oid]
        rows.append({'original_id': oid, 'original_name': oname, 'consolidated_id': nid,
                     'consolidated_name': C.CONSOLIDATED_CLASSES.get(nid, C.IGNORE_NAME),
                     'use': 'excluded (ignored)' if nid == C.IGNORE_ID else 'train + evaluate'})
    return pd.DataFrame(rows)


def main(args):
    log = get_logger('02_class_mapping')
    log.info('=' * 70)
    out = DIRS['class_distribution']
    errors = validate_mapping()
    for e in errors:
        log.error(e)
    if errors:
        raise SystemExit('Invalid class mapping')
    mt = mapping_table()
    mt.to_csv(os.path.join(out, 'class_mapping.csv'), index=False)
    log.info('Mapping:\n' + mt.to_string(index=False))

    summ = load_json(os.path.join(DIRS['features'], 'feature_extraction_summary.json'))
    orig_counts, cons_counts, checks = {}, {}, {}
    for split in SPLITS:
        df = load_split(split)[['orig_class']]
        oc = df['orig_class'].value_counts()
        unknown = sorted(set(oc.index) - set(C.ORIGINAL_CLASSES))
        if unknown:
            raise SystemExit(f'{split}: unknown original class ids {unknown}')
        new = map_labels(df['orig_class'].values)
        nc = pd.Series(new).value_counts()
        orig_counts[split] = {int(k): int(oc.get(k, 0)) for k in C.ORIGINAL_CLASSES}
        cons_counts[split] = {int(k): int(nc.get(k, 0)) for k in [C.IGNORE_ID] + CLASS_IDS}
        # each consolidated count must equal the sum of its original classes
        for cid in [C.IGNORE_ID] + CLASS_IDS:
            expect = sum(orig_counts[split][o] for o, t in C.MAPPING.items() if t == cid)
            assert expect == cons_counts[split][cid], (split, cid)
        assert sum(cons_counts[split].values()) == len(df)
        checks[split] = {'labelled_pixels': len(df),
                         'ignored_pixels (mapped to 0)': cons_counts[split][C.IGNORE_ID],
                         'unlabelled_pixels (class 0 in _cl)': summ['splits'][split]['unlabelled_pixels'],
                         'pixels_used': len(df) - cons_counts[split][C.IGNORE_ID],
                         'original_classes_absent': [C.ORIGINAL_CLASSES[k] for k, v in orig_counts[split].items() if v == 0],
                         'consolidated_classes_absent': [C.CONSOLIDATED_CLASSES[k] for k in CLASS_IDS if cons_counts[split][k] == 0]}

    ot = mt[['original_id', 'original_name', 'consolidated_id', 'consolidated_name']].copy()
    for s in SPLITS:
        ot[s] = ot['original_id'].map(orig_counts[s])
    ot['total'] = ot[SPLITS].sum(axis=1)
    ot.to_csv(os.path.join(out, 'original_class_counts.csv'), index=False)

    ct = pd.DataFrame({'consolidated_id': [C.IGNORE_ID] + CLASS_IDS,
                       'consolidated_name': [C.IGNORE_NAME] + [C.CONSOLIDATED_CLASSES[i] for i in CLASS_IDS]})
    ct['original_classes'] = ct['consolidated_id'].map(
        lambda c: ', '.join(C.ORIGINAL_CLASSES[o] for o, t in sorted(C.MAPPING.items()) if t == c))
    for s in SPLITS:
        ct[s] = ct['consolidated_id'].map(cons_counts[s])
        used = ct.loc[ct.consolidated_id != C.IGNORE_ID, s].sum()
        ct[s + '_%_of_used'] = np.where(ct.consolidated_id == C.IGNORE_ID, np.nan, 100 * ct[s] / used).round(3)
    ct['total'] = ct[SPLITS].sum(axis=1)
    ct.to_csv(os.path.join(out, 'consolidated_class_counts.csv'), index=False)

    save_json({'dataset': C.DATASET, 'mapping_errors': errors, 'per_split': checks,
               'every_original_class_mapped': True, 'counts_preserved': True},
              os.path.join(out, 'mapping_validation.json'))

    # plot
    used = ct[ct.consolidated_id != C.IGNORE_ID]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(used)); wdt = 0.27
    for i, s in enumerate(SPLITS):
        ax.bar(x + (i - 1) * wdt, used[s], wdt, label=s)
    ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(used['consolidated_name'], rotation=20, ha='right')
    ax.set_ylabel('Labelled pixels (log scale)')
    ax.set_title(f'{C.DATASET}: consolidated class distribution (ignored pixels excluded)')
    ax.legend(); ax.grid(axis='y', alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'consolidated_class_distribution.png'), dpi=300); plt.close(fig)

    with open(os.path.join(out, 'class_distribution_report.md'), 'w', encoding='utf-8') as f:
        f.write(f'# {C.DATASET}: original -> consolidated class mapping and distribution\n\n')
        f.write('Validation: every original class is mapped exactly once, every consolidated class has at '
                'least one source class, and per-class pixel counts are preserved by the mapping.\n\n')
        f.write('## Mapping\n\n' + mt.to_markdown(index=False) + '\n\n')
        f.write('## Original class pixel counts (labelled pixels)\n\n' + ot.to_markdown(index=False) + '\n\n')
        f.write('## Consolidated class pixel counts\n\n' + ct.to_markdown(index=False) + '\n\n')
        f.write('## Ignored / excluded pixels\n\n')
        for s in SPLITS:
            f.write(f'- **{s}**: {checks[s]}\n')
    log.info('Consolidated counts:\n' + ct.to_string(index=False))
    log.info(f'Class distribution report written to {out}')


if __name__ == '__main__':
    main(argparse.ArgumentParser().parse_args())
