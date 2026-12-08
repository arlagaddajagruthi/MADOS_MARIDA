# -*- coding: utf-8 -*-
'''
run_pipeline.py - runs the whole consolidated-class experiment of this dataset in order and records
the time spent in every stage in results_consolidated/logs/timing.json.

  python run_pipeline.py                         # all stages, in one go
  python run_pipeline.py --stages train topk     # selected stages (they need the earlier outputs)
  python run_pipeline.py --budget 150            # stop cleanly after ~150 s; run again to continue

Stages: extract -> mapping -> train -> topk -> maps
With --budget, each stage resumes from its checkpoints (results_consolidated/_work or $CC_WORK);
the time of every call is added to the stage, so timing.json holds the total compute time.
Exit code 0 = all requested stages finished, 3 = stopped by the budget (run again).
'''
import os
import sys
import json
import time
import argparse
import platform
from types import SimpleNamespace
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'top_k_analysis'))
from cc_utils import C, DIRS, Budget, OutOfTime, ensure_dirs  # noqa: E402

ORDER = ['extract', 'mapping', 'train', 'topk', 'maps']


def run_stage(st, budget):
    if st == 'extract':
        import extract_features as m
        m.main(SimpleNamespace(verify_px=300), budget)
    elif st == 'mapping':
        import class_mapping as m
        m.main(SimpleNamespace())
    elif st == 'train':
        import train_eval_consolidated as m
        m.main(SimpleNamespace(), budget)
    elif st == 'topk':
        import top_k_analysis as m
        m.main(SimpleNamespace(k=C.K_LIST), budget)
    elif st == 'maps':
        import predict_maps as m
        m.main(SimpleNamespace(limit=0), budget)


def main(args):
    ensure_dirs()
    budget = Budget(args.budget)
    tpath = os.path.join(DIRS['logs'], 'timing.json')
    timing = json.load(open(tpath)) if os.path.exists(tpath) else {'dataset': C.DATASET, 'stages': {}}
    import multiprocessing
    timing['machine'] = {'cpus': multiprocessing.cpu_count(), 'platform': platform.platform(),
                         'python': platform.python_version()}
    for st in args.stages:
        rec = timing['stages'].setdefault(st, {'seconds': 0.0, 'calls': 0, 'done': False})
        if rec['done'] and not args.force:
            continue
        print(f'\n===== {C.DATASET}: stage {st}', flush=True)
        rec.setdefault('start', datetime.now().isoformat(timespec='seconds'))
        t = time.time()
        finished = True
        try:
            run_stage(st, budget)
        except OutOfTime:
            finished = False
        rec['seconds'] = round(rec['seconds'] + time.time() - t, 1)
        rec['calls'] += 1
        rec['done'] = finished
        if finished:
            rec['end'] = datetime.now().isoformat(timespec='seconds')
        timing['total_seconds'] = round(sum(v['seconds'] for v in timing['stages'].values()), 1)
        with open(tpath, 'w') as f:
            json.dump(timing, f, indent=2)
        if not finished:
            print(f'===== {C.DATASET}: stage {st} paused (budget) after {rec["seconds"]:.0f} s so far', flush=True)
            sys.exit(3)
        print(f'===== {C.DATASET}: stage {st} DONE ({rec["seconds"]:.0f} s)', flush=True)
    print(f'ALL DONE {C.DATASET}: total {timing["total_seconds"] / 60:.1f} min', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--stages', nargs='+', default=ORDER, choices=ORDER)
    p.add_argument('--budget', type=float, default=0, help='seconds per call (0 = no limit)')
    p.add_argument('--force', action='store_true', help='re-run stages already marked done')
    main(p.parse_args())
