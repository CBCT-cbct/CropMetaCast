
"""segment_bootstrap_reduce.py -- reduce the 1.46GB rice210_T_r17boot.json (per-fold f/c/sign
arrays) to a compact per-gene-per-fold summary + a stable gene list."""
import json, numpy as np, sys, os

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'

with open(os.path.join(OUT, 'out', 'rice210_T_r17boot.json')) as f:
    data = json.load(f)

fold_f = [np.array(x) for x in data['fold_f']]
fold_c = [np.array(x) for x in data['fold_c']]
fold_sign = [np.array(x) for x in data['fold_sign']]
fold_kept_idx = [np.array(x) for x in data['fold_kept_idx']]

n_folds = len(fold_f)
k = fold_f[0].shape[1]
print('folds:', n_folds, 'targets:', k, 'kept per fold:', [len(x) for x in fold_kept_idx], flush=True)

qualify_count = np.zeros((24994, k), dtype=np.int8)
sign_lists = {}

for fold in range(n_folds):
    kept = fold_kept_idx[fold]
    f_arr, c_arr, s_arr = fold_f[fold], fold_c[fold], fold_sign[fold]
    qual = (f_arr >= 0.8) & (c_arr >= 0.9)
    rows, cols = np.where(qual)
    for r, col in zip(rows, cols):
        gene_idx = int(kept[r])
        qualify_count[gene_idx, col] += 1
        sign_lists.setdefault((gene_idx, col), []).append(float(s_arr[r, col]))

stable_rows = []
for (gene_idx, col), signs in sign_lists.items():
    n_qual = qualify_count[gene_idx, col]
    if n_qual >= 4 and len(set(signs)) == 1:
        stable_rows.append(dict(target_col=int(col), gene_idx=int(gene_idx), n_qualifying_folds=int(n_qual), sign=signs[0]))

print('stable (gene,target) pairs:', len(stable_rows), flush=True)

from collections import Counter
per_target_counts = Counter(r['target_col'] for r in stable_rows)
summary_per_target = [dict(target_col=j, n_stable_genes_step17=per_target_counts.get(j, 0)) for j in range(k)]

with open(os.path.join(OUT, 'out', 'rice210_T_r17boot_stable.json'), 'w') as f:
    json.dump(dict(stable_rows=stable_rows, summary_per_target=summary_per_target), f)
print('COMPLETE', flush=True)
