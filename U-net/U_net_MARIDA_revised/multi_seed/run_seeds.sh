#!/bin/bash
# Two more seeds of the baseline (D script with --factor 1, bit-identical to the baseline code) and of Experiment D (--factor 3).
# Every run has its own folder; an interrupted run continues exactly.
cd "$(dirname "$0")"; R="$PWD"
for s in 1 2; do for m in baseline D; do
  f=$([ $m = D ] && echo 3 || echo 1); o="$R/${m}_seed$s"; mkdir -p "$o/logs" "$o/checkpoints"
  for t in 1 2 3; do
    grep -q "TRAINING COMPLETE" "$o/logs/log_unet.log" 2>/dev/null && break
    EXP_OUT="$o" python3 -u ../D_hard_negative_mining/code/train.py --factor $f --seed $s --resume 1 >> "$o/logs/train_console.log" 2>&1; sleep 15
  done
  [ -s "$o/results/val_probabilities.npz" ] || python3 code/val_probs.py ${m}_seed$s > "$o/logs/val_probs.log" 2>&1
done; done
