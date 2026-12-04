"""Select representative MADOS *validation* patches for SHAP.
Greedy coverage selection: each step picks the patch that most increases the annotated-pixel
coverage of under-represented classes (each class needs min(600, total-in-val) pixels),
with at most 2 patches per Sentinel-2 scene (scene diversity), ties broken by total
annotated pixels. Deterministic (no randomness)."""
import sys, pandas as pd, numpy as np
src, out, K = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = pd.read_csv(src).set_index('patch')
d.columns = range(15)
tot = d.sum(axis=0)
need = np.minimum(600, tot.values).astype(float)
have = np.zeros(15)
scene = d.index.str.rsplit('_', n=1).str[0]
chosen = []
for _ in range(K):
    best, bscore = None, -1
    for p, row in d.iterrows():
        if p in chosen or sum(scene[d.index.get_loc(c)] == scene[d.index.get_loc(p)] for c in chosen) >= 2:
            continue
        gain = np.minimum(row.values, np.maximum(need - have, 0)) / need
        score = gain.sum() + 1e-9 * row.values.sum()
        if score > bscore:
            best, bscore = p, score
    chosen.append(best); have += d.loc[best].values
sel = d.loc[chosen].copy()
sel.insert(0, 'order', range(1, K + 1))
sel.to_csv(out)
cov = pd.DataFrame({'val_total': tot.values, 'selected': sel[list(range(15))].sum(0).values,
                    'n_patches_with_class': (sel[list(range(15))] > 0).sum(0).values})
print(cov.to_string()); print(chosen)
