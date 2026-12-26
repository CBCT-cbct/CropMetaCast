"""Compare rerun outer-fold predictions with the stored predictions (out_krrfix for the 9
units): max |diff| per family. LIN/ENET/RF/GBM/MLP and KRR (already centred in out_krrfix) should
reproduce; STACK is expected to change. Usage: compare.py [glob of rerun json files]"""
import os, sys, json, glob, re
import numpy as np

ROOT = '/work/stackfix_20261125'
OLD = '/work/out_krrfix'
pat = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'out', '*.json')
FAMS = ['LIN', 'ENET', 'RF', 'GBM', 'KRR', 'MLP', 'STACK']

old_index = {}
for f in glob.glob(os.path.join(OLD, '*.json')):
    j = json.load(open(f))
    if 'dataset' not in j:
        continue
    for k, t in enumerate(j['target_idx']):
        old_index[(j['dataset'], j['layer'], j['fold'], t)] = (f[:-5] + '.npz', k, j['test_rows'])

rows = []
cache = {}
for f in sorted(glob.glob(pat)):
    j = json.load(open(f))
    z = np.load(f[:-5] + '.npz')
    for k, t in enumerate(j['targets']):
        of, ok, otest = old_index[(j['dataset'], j['layer'], j['fold'], t)]
        assert list(z['test_rows']) == list(otest)
        if of not in cache:
            cache[of] = np.load(of)
        zo = cache[of]
        rec = dict(task=j['task'], target=t)
        for fam in FAMS:
            a, b = z[fam + '_pred'][k], zo[fam + '_pred'][ok]
            rec[fam] = float(np.nanmax(np.abs(a - b)) / (np.nanstd(b) + 1e-300))
        rows.append(rec)
summary = {fam: max(r[fam] for r in rows) for fam in FAMS}
print(json.dumps(dict(n=len(rows), max_rel_diff=summary)))
bad = [r for r in rows if max(r[f] for f in FAMS[:-1]) > 1e-6]
print(json.dumps(dict(n_targets_nonreproduced=len(bad), examples=bad[:10])))
