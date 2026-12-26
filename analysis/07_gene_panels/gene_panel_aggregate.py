#!/usr/bin/env python
"""gene_panel_aggregate.py -- pool the five outer folds of each dataset x split and compute per-metabolite r and R2
for every panel configuration. Writes per_target_long.csv, random_draw_medians.csv and gate_full_T.csv."""
import os, sys, json, csv
import numpy as np

OUT = sys.argv[1]; DEST = sys.argv[2]
REF = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
DATASETS = ('CUBIC_leaf', 'WiDiv', 'Rice210', 'IPK', 'Canola_RIPR')
os.makedirs(DEST, exist_ok=True)


def metrics(y, p):
    """y, p: (T, n) pooled over folds. Pearson r and R2 per target on finite pairs."""
    T = y.shape[0]
    r = np.full(T, np.nan); r2 = np.full(T, np.nan); n = np.zeros(T, int)
    for j in range(T):
        m = np.isfinite(y[j]) & np.isfinite(p[j])
        n[j] = m.sum()
        if n[j] < 3 or np.std(y[j, m]) < 1e-12:
            continue
        yy, pp = y[j, m], p[j, m]
        r2[j] = 1 - np.sum((yy - pp) ** 2) / np.sum((yy - yy.mean()) ** 2)
        r[j] = np.corrcoef(yy, pp)[0, 1] if np.std(pp) > 1e-12 else 0.0   # constant prediction: r = 0 (Methods)
    return r, r2, n


rows, draws, gate = [], [], []
for ds in DATASETS:
    for scheme in ('random', 'genetic'):
        files = [os.path.join(OUT, f'{ds}_{scheme}_{f}.npz') for f in range(5)]
        if not all(os.path.exists(f) for f in files):
            print('incomplete', ds, scheme, flush=True); continue
        Z = [np.load(f, allow_pickle=True) for f in files]
        test = np.concatenate([z['test'] for z in Z])
        assert len(np.unique(test)) == len(test)
        y = np.concatenate([z['y'] for z in Z], axis=1)
        targets = [str(t) for t in Z[0]['targets']]
        configs = [tuple(c) for c in Z[0]['configs']]
        pred = np.concatenate([z['pred'] for z in Z], axis=2)        # (configs, T, n)
        pf = np.concatenate([z['pred_full'] for z in Z], axis=1)
        r, r2, n = metrics(y, pf)
        key = f'{ds}|{scheme}'
        g = dict(dataset=ds, split=scheme, n_targets=len(targets), n_lines=len(test), median_r=float(np.nanmedian(r)), median_R2=float(np.nanmedian(r2)))
        if key in REF:
            g.update(reported_median_r=REF[key]['median_r'], reported_median_R2=REF[key]['median_R2'],
                     abs_diff_r=abs(g['median_r'] - REF[key]['median_r']), gate_pass=bool(abs(g['median_r'] - REF[key]['median_r']) <= 0.01))
        gate.append(g)
        for j, t in enumerate(targets):
            rows.append([ds, scheme, j, t, 'full', 0, r[j], r2[j], n[j], '', '', '', ''])
        rnd = {}
        for ci, (kind, k, d) in enumerate(configs):
            if kind == 'full':
                continue
            rr, rr2, _ = metrics(y, pred[ci].astype(float))
            if kind == 'random':
                rnd.setdefault(int(k), []).append((rr, rr2))
                draws.append([ds, scheme, int(k), int(d), float(np.nanmedian(rr)), float(np.nanmedian(rr2))])
            else:
                for j, t in enumerate(targets):
                    rows.append([ds, scheme, j, t, kind, int(k), rr[j], rr2[j], n[j], '', '', '', ''])
        for k, lst in sorted(rnd.items()):
            R = np.array([a for a, b in lst]); R2 = np.array([b for a, b in lst])
            for j, t in enumerate(targets):
                rows.append([ds, scheme, j, t, 'random', k, np.nanmean(R[:, j]), np.nanmean(R2[:, j]), n[j],
                             np.nanstd(R[:, j]), np.nanmin(R[:, j]), np.nanmax(R[:, j]), len(lst)])
        print('aggregated', ds, scheme, len(configs), flush=True)

with open(os.path.join(DEST, 'per_target_long.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['dataset', 'split', 'target_index', 'target', 'panel', 'k', 'r', 'R2', 'n_test_lines', 'random_r_sd_draws', 'random_r_min', 'random_r_max', 'random_n_draws'])
    w.writerows(rows)
with open(os.path.join(DEST, 'random_draw_medians.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['dataset', 'split', 'k', 'draw', 'median_r', 'median_R2']); w.writerows(draws)
keys = ['dataset', 'split', 'n_targets', 'n_lines', 'median_r', 'median_R2', 'reported_median_r', 'reported_median_R2', 'abs_diff_r', 'gate_pass']
with open(os.path.join(DEST, 'gate_full_T.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(gate)
print(json.dumps(gate, indent=1))
