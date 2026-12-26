# Release v1.1: inputs are read from the folder given by the environment variable R4_INPUT (default: the working folder);
# see analysis/09_enzyme_loci_R4/README_r4fix_v11.md for the list of input files.
import os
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
def proximity_test(fsub, setcol, W, B=1000, seed=7, label=''):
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
res, det = [], []
for W in [200_000, 1_000_000, 2_300_000]:
    for sc in ['D', 'P']:
        b, d = proximity_test(T[(T.tier != '') & T.has_locus], sc, W, label='Rice210 G bins | KEGG exact+aglycone'); res.append(b)
        if d: det += [(W, sc) + x for x in d]
    b, d = proximity_test(T[(T.F.apply(len) > 0) & T.has_locus], 'F', W, label='Rice210 G bins | enzyme family (specialised)'); res.append(b)
    if d: det += [(W, 'F') + x for x in d]
R = pd.DataFrame(res); R.to_csv('R4_Rice210G_proximity_binmap.csv', index=False)
pd.DataFrame(det, columns=['W', 'set', 'mcode', 'chrom', 'lead_start', 'lead_stop', 'genes']).to_csv('R4_Rice210G_hits_detail_binmap.csv', index=False)
pd.set_option('display.width', 250)
print(R[['label', 'set', 'W_kb', 'n_features', 'n_hit', 'n_clusters', 'n_cluster_hit', 'null_cluster_shift_mean', 'p_cluster_shift', 'p_cluster_othercompound', 'p_jointshift']].round(4).to_string())
# Supplementary Table 10k: validated HZAU enzymes and Rice210 loci of the same compounds
msu = pd.read_csv(os.path.join(os.environ.get('R4_INPUT', '.'), 'msu_7.0.txt'), sep='\t', dtype=str); msu = msu[msu['chr'].str.match(r'^Chr\d+$')]
msu[['start', 'stop']] = msu[['start', 'stop']].astype(int)
ml = msu.groupby('locus').agg(chr=('chr', 'first'), start=('start', 'min'), end=('stop', 'max')).reset_index(); ml['chrom'] = 'chr' + ml.chr.str.replace('Chr', '').str.zfill(2)
mlx = ml.set_index('locus')
def nrm(s): s = str(s).lower().replace("β", "beta").replace("α", "alpha"); return re.sub(r"[^a-z0-9]", "", s)
keys = {'sakuranetin': 'Os12g13800', 'feruloylputrescine': 'Os09g37200', 'coumaroylspermidine': 'Os12g27220', 'apigenin5oglucoside': 'Os07g32060',
        'trigonelline': 'Os02g57760', 'feruloylagmatine': 'Os04g56910', 'apigenin7oglucoside': 'Os01g53460'}
nn = T['name'].fillna('').map(nrm); vr = []
for k, g in keys.items():
    hitf = T[nn.str.contains(k)]; gl = mlx.loc['LOC_' + g]
    if hitf.empty: vr.append(dict(compound_key=k, gene=g, rice210_feature='not measured')); continue
    for _, r in hitf.iterrows():
        Lf = L[L.mcode == r.mcode]; same = Lf[Lf.chrom == gl.chrom]
        gap_lead = np.maximum(0, np.maximum(gl.start - same.lead_stop, same.lead_start - gl.end)) if len(same) else pd.Series(dtype=float)
        gap_span = np.maximum(0, np.maximum(gl.start - same.span_end, same.span_start - gl.end)) if len(same) else pd.Series(dtype=float)
        vr.append(dict(compound_key=k, gene=g, gene_chrom=gl.chrom, gene_start=int(gl.start), gene_end=int(gl.end), rice210_feature=r.mcode, rice210_name=r['name'],
                       n_loci=len(Lf), loci=';'.join(f'{a}:{b/1e6:.2f}-{c/1e6:.2f}' for a, b, c in zip(Lf.chrom, Lf.lead_start, Lf.lead_stop)),
                       nearest_locus_same_chr_Mb=(gap_lead.min() / 1e6 if len(gap_lead) else np.nan),
                       nearest_locus_span_same_chr_Mb=(gap_span.min() / 1e6 if len(gap_span) else np.nan)))
V = pd.DataFrame(vr); V.to_csv('R4_rice_validated_positive_controls_Rice210_binmap.csv', index=False); print(V.to_string())
# Supplementary Table 10n, Rice210: LD decay by physical distance
G = z['G'].astype(float); Zg = (G - G.mean(0)) / G.std(0); n = len(G)
BINS = np.array([0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15, 20]) * 1e6
sums = np.zeros(len(BINS) - 1); cnt = np.zeros(len(BINS) - 1)
for c in CHROMS:
    idx = Bm.index[Bm.chrom == c].values; Zc = Zg[:, idx]; pc = Bm.mid7.values[idx]
    for lag in range(1, len(idx)):
        r = (Zc[:, :-lag] * Zc[:, lag:]).sum(0) / n; d = pc[lag:] - pc[:-lag]; ok = d < BINS[-1]
        if not ok.any(): break
        b = np.digitize(d[ok], BINS) - 1; np.add.at(sums, b, r[ok] ** 2); np.add.at(cnt, b, 1)
LD = pd.DataFrame({'d_lo_kb': BINS[:-1] / 1e3, 'd_hi_kb': BINS[1:] / 1e3, 'd_mid_kb': (BINS[:-1] + BINS[1:]) / 2e3, 'mean_r2': sums / np.maximum(cnt, 1), 'n_pairs': cnt,
                   'dataset': 'Rice210 RIL (bins; Yu et al. 2011 bin map, IRGSP-1.0)'})
LD.to_csv('R4_LD_decay_Rice210_binmap.csv', index=False); print(LD.round(4).to_string())
y = LD.mean_r2.values; x = LD.d_mid_kb.values; half = y[0] / 2; i = int(np.argmax(y <= half))
print('half-decay distance (relative to the 0-250 kb class): %.0f kb' % np.interp(half, [y[i], y[i - 1]], [x[i], x[i - 1]]))
# also relative to adjacent-bin r2
adj = np.mean([((Zg[:, Bm.index[Bm.chrom == c].values[:-1]] * Zg[:, Bm.index[Bm.chrom == c].values[1:]]).sum(0) / n) ** 2 for c in CHROMS for _ in [0]][0])
