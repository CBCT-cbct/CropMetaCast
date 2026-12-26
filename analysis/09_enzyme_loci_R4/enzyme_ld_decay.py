"""LD decay for R4 cross-crop table (2026-11-25): HZAU 529 (all / indica / japonica), CUBIC 20-kb grid, Rice210 bins.
Writes r4_out/R4_LD_decay.csv. Mean r2 of marker pairs by distance bin (up to 400 / 100 following markers per chromosome)."""
import os, numpy as np, pandas as pd
OUT = "r4_out"; os.makedirs(OUT, exist_ok=True)
GD = "data/cubic/external/r25_rice_search/geno529"
BINS = np.array([0, 5e3, 1e4, 2.5e4, 5e4, 7.5e4, 1e5, 1.5e5, 2e5, 3e5, 4e5, 5e5, 7.5e5, 1e6, 1.5e6, 2e6])


def standardise(X):
    X = X.astype(np.float32); X[(X < 0) | (X > 2) | np.isnan(X)] = np.nan
    X = np.where(np.isnan(X), np.nanmean(X, 0), X); sd = X.std(0); keep = sd > 0
    return (X[:, keep] - X[:, keep].mean(0)) / sd[keep], keep


def ld_decay(Z, chrom, pos, maxlag):
    n = Z.shape[0]; sums = np.zeros(len(BINS) - 1); cnt = np.zeros(len(BINS) - 1)
    for c in np.unique(chrom):
        idx = np.where(chrom == c)[0]; Zc = Z[:, idx]; pc = pos[idx]
        for lag in range(1, min(maxlag, len(idx) - 1) + 1):
            r = (Zc[:, :-lag] * Zc[:, lag:]).sum(0) / n; d = pc[lag:] - pc[:-lag]; ok = d < BINS[-1]
            b = np.digitize(d[ok], BINS) - 1; np.add.at(sums, b, r[ok] ** 2); np.add.at(cnt, b, 1)
    return pd.DataFrame({'d_lo_kb': BINS[:-1] / 1e3, 'd_hi_kb': BINS[1:] / 1e3, 'd_mid_kb': (BINS[:-1] + BINS[1:]) / 2e3,
                         'mean_r2': sums / np.maximum(cnt, 1), 'n_pairs': cnt})


out = []
snps = pd.read_csv(os.path.join(GD, 'geno529_snps.csv')); X = np.load(os.path.join(GD, 'geno529_dosage_int8.npy'))
samp = pd.read_csv(os.path.join(GD, 'geno529_samples.csv'))
ci = pd.read_csv("data/cubic/external/r25_rice_search/ricevarmap_cultivars_information.csv")
sp = samp.merge(ci[['Cultivar ID', 'Subpopulation']], left_on='accession', right_on='Cultivar ID', how='left').Subpopulation.fillna('')
for name, m in [('HZAU 529 (all)', np.ones(len(sp), bool)), ('HZAU indica (299)', sp.str.contains('Indica').values),
                ('HZAU japonica (156)', sp.str.contains('Japonica').values)]:
    Xg = X[m].astype(np.float32); p = np.nanmean(np.where((Xg < 0) | (Xg > 2), np.nan, Xg), 0) / 2
    sel = np.minimum(p, 1 - p) >= (0.05 if name != 'HZAU 529 (all)' else 0)
    Z, keep = standardise(Xg[:, sel]); ch = snps.chrom.values[sel][keep]; ps = snps.pos.values[sel][keep]
    out.append(ld_decay(Z, ch, ps, 400).assign(dataset=name))
zz = np.load("data/cubic/geno/cubic_grid20kb.npz", allow_pickle=True); cp = zz['chrom_pos']
Z, keep = standardise(zz['G']); out.append(ld_decay(Z, cp[keep, 0].astype(str), cp[keep, 1].astype(np.int64), 100).assign(dataset='CUBIC 1428 (grid SNPs)'))
rg = pd.read_csv("maize_project/data/raw/rice210/Rice_geno.csv")
Zb, _ = standardise(rg.iloc[:, 1:].values.T * 1.0)
rows = [dict(dataset='Rice210 RIL (bins; approx. 0.2305 Mb/bin)', lag_bins=lag, d_mid_kb=lag * 230.5,
             mean_r2=float(np.mean(((Zb[:, :-lag] * Zb[:, lag:]).mean(0)) ** 2))) for lag in [1, 2, 3, 4, 5, 8, 10, 15, 20, 30, 40]]
out.append(pd.DataFrame(rows))
res = pd.concat(out, ignore_index=True); res.to_csv(os.path.join(OUT, 'R4_LD_decay.csv'), index=False)


def d50(g):
    g = g.sort_values('d_mid_kb'); y = g.mean_r2.values; x = g.d_mid_kb.values; half = y[0] / 2; i = int(np.argmax(y <= half))
    return float(np.interp(half, [y[i], y[i - 1]], [x[i], x[i - 1]])) if y[i] <= half else np.nan


print(res.groupby('dataset')[['d_mid_kb', 'mean_r2']].apply(d50))
