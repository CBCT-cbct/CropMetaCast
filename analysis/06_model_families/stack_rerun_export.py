"""Export pooled outer-fold predictions per panel unit for the stacking re-analysis.
old: stored predictions used by Supplementary Table 7a–e (out_krrfix for 9 units, out_v2 for CUBIC leaf T/GT)
new: this rerun (out/ of stackfix_20261125), 9 units.
Writes exports/<dataset>_<layer>.npz with Y, old_<fam>, new_<fam> (n x targets), old/new inner mse
(folds x targets), new STACK weights (folds x targets x 6), fold of each line."""
import os, json, glob
import numpy as np

W = '/work'
ROOT = os.path.join(W, 'stackfix_20261125')
FAMS = ['LIN', 'ENET', 'RF', 'GBM', 'KRR', 'MLP', 'STACK']
UNITS = [('CUBIC_leaf', 'G'), ('CUBIC_leaf', 'T'), ('CUBIC_leaf', 'GT'), ('Rice210', 'G'), ('Rice210', 'T'),
         ('Rice210', 'GT'), ('HZAU_leaf', 'G'), ('HZAU_grain', 'G'), ('IPK_canola', 'G'), ('IPK_canola', 'T'),
         ('IPK_canola', 'GT')]
os.makedirs(os.path.join(ROOT, 'exports'), exist_ok=True)
status = {}
for ds, lay in UNITS:
    z = np.load(os.path.join(W, 'data', ds + '.npz')); Y = z['Y']; n, T = Y.shape
    out = dict(Y=Y)
    fold_of = np.full(n, -1)
    old_dir = 'out_v2' if (ds == 'CUBIC_leaf' and lay in ('T', 'GT')) else 'out_krrfix'
    for fam in FAMS:
        out['old_' + fam] = np.full((n, T), np.nan)
        out['old_mse_' + fam] = np.full((5, T), np.nan)
    for jf in sorted(glob.glob(os.path.join(W, old_dir, f'{ds}_{lay}_fold*.json'))):
        j = json.load(open(jf)); a = np.load(jf[:-5] + '.npz')
        rows = np.asarray(j['test_rows']); fold_of[rows] = j['fold']
        for k, t in enumerate(j['target_idx']):
            for fam in FAMS:
                out['old_' + fam][rows, t] = a[fam + '_pred'][k]
                out['old_mse_' + fam][j['fold'], t] = a[fam + '_inner_mse'][k] if fam + '_inner_mse' in a else np.nan
    out['fold_of'] = fold_of
    nnew = 0
    if old_dir == 'out_krrfix':
        for fam in FAMS:
            out['new_' + fam] = np.full((n, T), np.nan)
            out['new_mse_' + fam] = np.full((5, T), np.nan)
        out['new_w'] = np.full((5, T, 6), np.nan)
        for jf in sorted(glob.glob(os.path.join(ROOT, 'out', f'{ds}_{lay}_f*_t*.json'))):
            j = json.load(open(jf)); a = np.load(jf[:-5] + '.npz'); f = j['fold']
            rows = a['test_rows']
            for k, t in enumerate(j['targets']):
                nnew += 1
                for fam in FAMS:
                    out['new_' + fam][rows, t] = a[fam + '_pred'][k]
                    if fam != 'STACK':
                        out['new_mse_' + fam][f, t] = a[fam + '_inner_mse'][k]
                out['new_w'][f, t] = a['STACK_weights'][k]
    np.savez_compressed(os.path.join(ROOT, 'exports', f'{ds}_{lay}.npz'), **out)
    status[f'{ds}_{lay}'] = dict(n=n, T=T, old_dir=old_dir, new_target_folds=nnew,
                                 old_missing=int(np.isnan(out['old_STACK']).sum()))
json.dump(status, open(os.path.join(ROOT, 'exports', 'export_status.json'), 'w'), indent=1)
print(json.dumps(status))
