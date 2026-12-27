# -*- coding: utf-8 -*-
'''val_probs.py <run folder> - class probabilities of best_model.pth on the labelled VALIDATION pixels -> results/val_probabilities.npz'''
import os, sys, json
sys.dont_write_bytecode = True
MS = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(MS), 'common'))
from evaluate_val import *
run = os.path.join(MS, sys.argv[1]); os.makedirs(os.path.join(run, 'results'), exist_ok=True)
ds = GenDEBRIS('val', transform=transforms.Compose([transforms.ToTensor()]), standardization=transforms.Normalize(bands_mean, bands_std))
Y = np.stack(ds.y); M = Y > 0; p = probs(os.path.join(run, 'checkpoints', 'best_model.pth'), ds, M); f = prf(cm_of(Y[M], apply(p, None)))[2].mean()
b = json.load(open(os.path.join(run, 'checkpoints', 'best_model.json'))); assert abs(b['macroF1'] - f) < 1e-6
np.savez_compressed(os.path.join(run, 'results', 'val_probabilities.npz'), p=p.astype(np.float32)); print(sys.argv[1], b, 'reproduced')
