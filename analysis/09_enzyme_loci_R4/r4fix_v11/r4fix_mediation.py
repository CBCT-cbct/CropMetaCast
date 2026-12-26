# Release v1.1: inputs are read from the folder given by the environment variable R4_INPUT (default: the working folder);
# see analysis/09_enzyme_loci_R4/README_r4fix_v11.md for the list of input files.
import os
# R4 fix: Rice210 mediation of locus effects by expression of nearby genes, redone on the published bin map.
# Records: the 10 strongest trait-locus records (smallest lead P) of the bin-map locus table. Candidate probes: expressed probes whose
# gene (IRGSP-1.0, Ensembl Plants r62; probe -> gene via GPL2025 -> NCBI Gene -> RAP) overlaps the lead-bin interval +- 100 kb.
# Model: all variables whitened by the trait's null-model covariance (K + delta I; K from the bins as in the scan, delta by REML on a
# log10 grid -3..3), then OLS: total y~g, a: e~g, b and direct: y~g+e; indirect = a*b, proportion = indirect/total;
# 95% percentile intervals from 2,000 bootstrap resamples of (whitened) lines, seed 20261208.
import numpy as np, pandas as pd
z = np.load(os.path.join(os.environ.get('R4_INPUT', '.'), 'rice210_bundle.npz'))
G = z['G'].astype(float); Tx = z['T'].astype(float); Y = z['Y'].astype(float); probes = z['gene_names'].astype(str)
L = pd.read_csv('I3_Rice210_all_loci_binmap.csv'); A = pd.read_pickle('r210_sets.pkl').set_index('mcode')
pp = pd.read_csv('probe_pos.csv').drop_duplicates('ID').set_index('ID'); co = pd.read_csv('rice_gene_coords_irgsp1.csv').set_index('rap')
def grm(G, call_min=0.9, maf_min=0.05):
    call = np.isfinite(G).mean(0); p = np.nanmean(G, 0) / 2; keep = (call >= call_min) & (np.minimum(p, 1 - p) >= maf_min)
    Z = G[:, keep]; mu = np.nanmean(Z, 0); Z = np.where(np.isfinite(Z), Z, mu); sd = Z.std(0); sd[sd < 1e-12] = 1; Z = (Z - mu) / sd
    K = Z @ Z.T / Z.shape[1]; n = len(K); P = np.eye(n) - 1.0 / n; return K / (np.trace(P @ K @ P) / (n - 1))
K = grm(G); n = len(K)
def whitener(y, idx):
    Kc = K[np.ix_(idx, idx)]; d, U = np.linalg.eigh(Kc); d = np.clip(d, 0, None); yt = U.T @ y; one = U.T @ np.ones(len(idx)); best = None
    for ld in np.linspace(-3, 3, 121):
        w = 1 / (d + 10 ** ld); Aa = (one * one * w).sum(); be = (w * one * yt).sum() / Aa; r = yt - one * be; Q = (r * r * w).sum()
        ll = 0.5 * ((len(idx) - 1) * np.log(Q / (len(idx) - 1)) + np.log(d + 10 ** ld).sum() + np.log(Aa))
        if best is None or ll < best[0]: best = (ll, ld)
    W = (U / np.sqrt(d + 10 ** best[1])).T     # rows: whitened lines
    return W, best[1]
def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None); return beta
def paths(o, g, e, y):
    tot = ols(np.c_[o, g], y)[1]; a = ols(np.c_[o, g], e)[1]; bb = ols(np.c_[o, g, e], y); return a, bb[2], bb[1], tot, a * bb[2]
def _solve(Xs, ys):
    XtX = np.einsum('bnp,bnq->bpq', Xs, Xs); Xty = np.einsum('bnp,bn->bp', Xs, ys); return np.linalg.solve(XtX, Xty[..., None])[..., 0]
def paths_boot(o, g, e, y):
    X2 = np.stack([o, g], -1); X3 = np.stack([o, g, e], -1)
    tot = _solve(X2, y)[:, 1]; a = _solve(X2, e)[:, 1]; bb = _solve(X3, y)
    return np.stack([a, bb[:, 2], bb[:, 1], tot, a * bb[:, 2]], 1)
top = L.sort_values('lead_p').head(10).reset_index(drop=True)
rng = np.random.default_rng(20261208); rows = []
for k, r in top.iterrows():
    y = Y[:, r.target_index]; idx = np.where(np.isfinite(y))[0]
    W, ld = whitener(y[idx] - y[idx].mean(), idx)
    g = G[idx, r.lead_bin]; o = np.ones(len(idx))
    s, e_ = r.lead_start - 100_000, r.lead_stop + 100_000
    cand = [i for i, p in enumerate(probes) if p in pp.index and pp.at[p, 'chrom'] == r.chrom and pp.at[p, 'rap'] in co.index
            and co.at[pp.at[p, 'rap'], 'end'] >= s and co.at[pp.at[p, 'rap'], 'start'] <= e_]
    yw, gw, ow = W @ y[idx], W @ g, W @ o
    B = rng.integers(0, len(idx), (2000, len(idx)))
    for i in cand:
        ex = Tx[idx, i]
        if np.std(ex) < 1e-12: rows.append(dict(record=k + 1, mcode=r.mcode, probe=probes[i], status='NOT_EVALUABLE_constant')); continue
        ew = W @ ex; a, b_, d_, t_, ind = paths(ow, gw, ew, yw)
        bs = paths_boot(ow[B], gw[B], ew[B], yw[B])
        pm = ind / t_; bpm = bs[:, 4] / bs[:, 3]
        q = lambda v: np.percentile(v, [2.5, 97.5])
        rows.append(dict(record=k + 1, mcode=r.mcode, name=A.at[r.mcode, 'name'], chrom=r.chrom, lead_bin=r.lead_bin, lead_bin_name=r.lead_bin_name,
                         lead_start=r.lead_start, lead_stop=r.lead_stop, lead_p=r.lead_p, log10_delta=ld, probe=probes[i], rap=pp.at[probes[i], 'rap'],
                         status='EVALUABLE', n=len(idx), bootstrap=2000, a=a, a_low=q(bs[:, 0])[0], a_high=q(bs[:, 0])[1], b=b_, b_low=q(bs[:, 1])[0], b_high=q(bs[:, 1])[1],
                         direct=d_, direct_low=q(bs[:, 2])[0], direct_high=q(bs[:, 2])[1], total=t_, total_low=q(bs[:, 3])[0], total_high=q(bs[:, 3])[1],
                         indirect=ind, indirect_low=q(bs[:, 4])[0], indirect_high=q(bs[:, 4])[1], proportion_mediated=pm,
                         proportion_mediated_low=q(bpm)[0], proportion_mediated_high=q(bpm)[1]))
    print(k + 1, r.mcode, A.at[r.mcode, 'name'], r.chrom, round(r.lead_start / 1e6, 2), round(r.lead_stop / 1e6, 2), 'p %.1e' % r.lead_p, 'probes', len(cand), flush=True)
M = pd.DataFrame(rows); M.to_csv('I3_Rice210_mediation_binmap.csv', index=False)
E = M[M.status == 'EVALUABLE']
excl = (E.indirect_low > 0) | (E.indirect_high < 0)
print('records', top.shape[0], 'metabolites', top.mcode.nunique(), 'pairs', len(E), '| indirect CI excludes 0:', int(excl.sum()))
print(E.groupby('record').proportion_mediated.median().round(4).to_dict())
print(E.loc[excl, ['record', 'name', 'probe', 'rap', 'proportion_mediated', 'proportion_mediated_low', 'proportion_mediated_high', 'indirect_low', 'indirect_high']].round(4).to_string())
