# Release v1.1: inputs are read from the folder given by the environment variable R4_INPUT (default: the working folder);
# see analysis/09_enzyme_loci_R4/README_r4fix_v11.md for the list of input files.
import os
# R4 fix, minor 3 of the Fable check (2026-12-08): the Rice210 proximity test rerun with 10,000 circular shifts and 10,000 other-compound permutations
# (was 1,000); everything else as in r4fix_tests.py.
# R4 fix: Rice210 tests that depend on locus positions, redone on the published bin map (IRGSP-1.0 coordinates):
# Supplementary Table 10k (validated HZAU enzymes vs Rice210 loci), 10m Rice210 rows (proximity of the top locus of each metabolite to its enzyme sets,
# windows 200 kb / 1 Mb / 2.3 Mb around the lead-bin interval; joint circular-shift and other-compound nulls as in the release code),
# 10n Rice210 rows (LD decay by physical distance between bin midpoints, within chromosomes).
import pandas as pd, numpy as np, json, re
A = pd.read_pickle('r210_sets.pkl')
L = pd.read_csv('I3_Rice210_all_loci_binmap.csv')
co = pd.read_csv('rice_gene_coords_irgsp1.csv')
Bm = pd.read_csv('rice210_binmap_yu2011_lifted.csv')
CHRLEN = {c: int(max(co[co.chrom == c].end.max(), Bm[Bm.chrom == c].stop7.max())) for c in sorted(co.chrom.unique())}
CHROMS = sorted(CHRLEN); CH = {}
for c, g in co.groupby('chrom'):
    g = g.sort_values('start'); CH[c] = (g.start.values, g.end.values, g.rap.values)
MAXLEN = int((co.end - co.start).max())
def genes_near(c, s, e, W):
    st, en, r = CH[c]; i0 = np.searchsorted(st, s - W - MAXLEN); i1 = np.searchsorted(st, e + W, side='right')
    return set(r[i0:i1][en[i0:i1] >= s - W])
def prep(fsub, setcol):
    rows = []
    for _, r in fsub.iterrows():
        Lf = L[L.mcode == r.mcode].sort_values('lead_p').head(1)
        if len(r[setcol]) > 0 and len(Lf) > 0:
            x = Lf.iloc[0]; rows.append((r.mcode, r[setcol], (x.chrom, int(x.lead_start), int(x.lead_stop))))
    return rows
def clusters(rows, merge=250_000):
    pts = sorted([(ls[0], ls[1], ls[2], i) for i, (_, _, ls) in enumerate(rows)])
    cl = np.zeros(len(rows), int); k = -1; lc, le = None, -1e18
    for c, s, e, i in pts:
        if c != lc or s - le > merge: k += 1; le = -1e18
        cl[i] = k; lc = c; le = max(le, e)
    return cl
def proximity_test(fsub, setcol, W, B=10000, seed=7, label=''):
    rng = np.random.default_rng(seed); rows = prep(fsub, setcol); n = len(rows)
    base = dict(label=label, set=setcol, W_kb=W // 1000, n_features=n)
    if n < 3: return base, None
    near = [genes_near(c, s, e, W) for _, _, (c, s, e) in rows]; sets = [s for _, s, _ in rows]
    obs = np.array([len(a & b) > 0 for a, b in zip(near, sets)]); o = obs.mean()
    cl = clusters(rows); ncl = cl.max() + 1; ocl = np.mean([obs[cl == k].any() for k in range(ncl)])
    jc = np.empty(B); jcl = np.empty(B)
    for b in range(B):
        off = {c: int(rng.integers(1, CHRLEN[c])) for c in CHROMS}
        hh = []
        for _, st, (c, s, e) in rows:
            s2 = (s + off[c]) % CHRLEN[c]; e2 = s2 + (e - s)
            hh.append(len(genes_near(c, s2, e2, W) & st) > 0)
        hh = np.array(hh); jc[b] = hh.mean(); jcl[b] = np.mean([hh[cl == k].any() for k in range(ncl)])
    csets = [set().union(*[sets[i] for i in np.where(cl == k)[0]]) for k in range(ncl)]
    cnear = [set().union(*[near[i] for i in np.where(cl == k)[0]]) for k in range(ncl)]
    permcl = np.empty(B)
    for b in range(B):
        pi = rng.permutation(ncl); permcl[b] = np.mean([len(cnear[i] & csets[pi[i]]) > 0 for i in range(ncl)])
    base.update(n_hit=int(obs.sum()), obs_hit=o, null_jointshift_mean=jc.mean(), p_jointshift=(1 + (jc >= o).sum()) / (B + 1),
                n_clusters=int(ncl), n_cluster_hit=int(round(ocl * ncl)), obs_cluster_hit=ocl, null_cluster_shift_mean=jcl.mean(),
                null_cluster_shift_q025=np.quantile(jcl, .025), null_cluster_shift_q975=np.quantile(jcl, .975),
                p_cluster_shift=(1 + (jcl >= ocl).sum()) / (B + 1), null_cluster_othercompound_mean=permcl.mean(),
                null_cluster_othercompound_q975=np.quantile(permcl, .975), p_cluster_othercompound=(1 + (permcl >= ocl).sum()) / (B + 1),
                hit_features=';'.join(f for (f, _, _), h in zip(rows, obs) if h))
    det = [(f, c, s, e, ';'.join(sorted(nr & st))) for (f, st, (c, s, e)), nr, h in zip(rows, near, obs) if h]
    return base, det
z = np.load(os.path.join(os.environ.get('R4_INPUT', '.'), 'rice210_bundle.npz'))
T = A.iloc[z['targets_idx']].copy(); T['has_locus'] = T.mcode.isin(set(L.mcode))
import sys
W = int(sys.argv[1]); mode = sys.argv[2]; sets = sys.argv[3].split(',')
res, det = [], []
for sc in sets:
    if mode == 'agly':
        fs = T[(T.tier != '') & T.has_locus] if sc in 'DP' else T[(T.F.apply(len) > 0) & T.has_locus]
        lab = 'Rice210 G bins | KEGG exact+aglycone' if sc in 'DP' else 'Rice210 G bins | enzyme family (specialised)'
    else:
        fs = T[(T.tier == 't1') & T.has_locus]; lab = 'Rice210 G bins | KEGG exact only'
    b, d = proximity_test(fs, sc, W, label=lab); res.append(b)
    if d: det += [(W, sc) + x for x in d]
tag = f'{mode}_{W//1000}_{"".join(sets)}'
pd.DataFrame(res).to_csv(f'parts10k/prox_{tag}.csv', index=False)
pd.DataFrame(det, columns=['W', 'set', 'mcode', 'chrom', 'lead_start', 'lead_stop', 'genes']).to_csv(f'parts10k/hits_{tag}.csv', index=False)
print(pd.DataFrame(res)[['label','set','W_kb','n_clusters','n_cluster_hit','null_cluster_shift_mean','p_cluster_shift','p_cluster_othercompound']].round(4).to_string())
