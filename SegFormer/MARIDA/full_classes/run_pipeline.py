"""
SegFormer-B0 for this experiment (classes, references and recipe: config.py in this folder; code: ../../segformer/).

  python run_pipeline.py                                  run 1 (seed 0), 19 channels, all stages -> results_19ch/
  python run_pipeline.py --runs 1 2 3 4 5                 five runs (seeds 0..4)
  python run_pipeline.py --features bands11               the 11 bands only                       -> results_11band/
  python run_pipeline.py --stages compare                 only rebuild 99_comparison (e.g. after another model ran)

Stages: labels, model_summary, train, test, compare (resumable; finished work is skipped).
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'segformer')]
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import pipeline   # noqa: E402  (after sys.path is set)
import config     # noqa: E402

if __name__ == '__main__':
    args = pipeline.parse_args()
    config.set_features(args.features)
    pipeline.main(args)
