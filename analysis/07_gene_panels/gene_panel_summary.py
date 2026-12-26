"""gene_panel_summary.py -- summary statistics for the small-panel analysis (runs on the PC; light).
Inputs (from the server aggregation): per_target_long.csv, random_draw_medians.csv.
Outputs: gene_panels_results.csv (long, per metabolite), gene_panels_summary.csv (per dataset x split x panel x size), gene_panels_smallest.csv."""
import sys, numpy as np, pandas as pd
SRC, DEST = sys.argv[1], sys.argv[2]
B, SEED = 10000, 20261119
NAMES = {'CUBIC_leaf': 'CUBIC leaf (maize)', 'WiDiv': 'WiDiv (maize)', 'Rice210': 'Rice210 (rice)', 'IPK': 'IPK (canola)', 'Canola_RIPR': 'RIPR leaf (canola)'}
SPLIT = {'random': 'random', 'genetic': 'relatedness-based'}
PANEL = {'full': 'full transcriptome', 'permet': 'per-metabolite panel (top-k |r|)', 'shared': 'shared panel (vote count)', 'random': 'random genes (mean of 20 draws)'}

long = pd.read_csv(f'{SRC}/per_target_long.csv')
draws = pd.read_csv(f'{SRC}/random_draw_medians.csv')
rng = np.random.default_rng(SEED)


def ci(x):
    return np.nanpercentile(x, [2.5, 97.5])


rows, small = [], []
for (ds, sp), g in long.groupby(['dataset', 'split'], sort=False):
    full = g[g.panel == 'full'].set_index('target_index')
    T = len(full)
    idx = rng.integers(0, T, size=(B, T))
    fr, fr2 = full.r.to_numpy(), full.R2.to_numpy()
    mfr, mfr2 = np.nanmedian(fr), np.nanmedian(fr2)
    bfr, bfr2 = np.nanmedian(fr[idx], 1), np.nanmedian(fr2[idx], 1)
    rows.append(dict(dataset=ds, split=sp, panel='full', k=0, n_metabolites=T, median_r=mfr, median_R2=mfr2,
                     median_r_ci_lo=ci(bfr)[0], median_r_ci_hi=ci(bfr)[1]))
    rnd = {k: gg.set_index('target_index').loc[full.index] for k, gg in g[g.panel == 'random'].groupby('k')}
    for (pn, k), gg in g[g.panel != 'full'].groupby(['panel', 'k'], sort=False):
        gg = gg.set_index('target_index').loc[full.index]
        pr, pr2 = gg.r.to_numpy(), gg.R2.to_numpy()
        mr, mr2 = np.nanmedian(pr), np.nanmedian(pr2)
        bpr, bpr2 = np.nanmedian(pr[idx], 1), np.nanmedian(pr2[idx], 1)
        elig = fr > 0
        r2ok = mfr2 > 0
        br2 = np.where(bfr2 > 0, bpr2 / np.where(bfr2 > 0, bfr2, 1), np.nan)
        d = dict(dataset=ds, split=sp, panel=pn, k=int(k), n_metabolites=T, median_r=mr, median_R2=mr2,
                 median_r_ci_lo=ci(bpr)[0], median_r_ci_hi=ci(bpr)[1],
                 full_median_r=mfr, full_median_R2=mfr2,
                 ratio_r=mr / mfr, ratio_r_ci_lo=ci(bpr / bfr)[0], ratio_r_ci_hi=ci(bpr / bfr)[1],
                 ratio_R2=mr2 / mfr2 if r2ok else np.nan,
                 ratio_R2_ci_lo=ci(br2)[0] if r2ok else np.nan, ratio_R2_ci_hi=ci(br2)[1] if r2ok else np.nan,
                 median_diff_r_vs_full=np.nanmedian(pr - fr), diff_r_vs_full_ci_lo=ci(np.nanmedian((pr - fr)[idx], 1))[0],
                 diff_r_vs_full_ci_hi=ci(np.nanmedian((pr - fr)[idx], 1))[1],
                 n_full_r_positive=int(elig.sum()), share_keep90_r=float(np.mean(pr[elig] >= 0.9 * fr[elig])))
        if pn == 'random':
            dd = draws[(draws.dataset == ds) & (draws.split == sp) & (draws.k == k)]
            d.update(random_draw_median_r_mean=dd.median_r.mean(), random_draw_median_r_min=dd.median_r.min(), random_draw_median_r_max=dd.median_r.max(),
                     random_draw_median_R2_mean=dd.median_R2.mean())
        else:
            rr, rr2 = rnd[k].r.to_numpy(), rnd[k].R2.to_numpy()
            dv, dv2 = pr - rr, pr2 - rr2
            d.update(random_median_r=np.nanmedian(rr), random_median_R2=np.nanmedian(rr2),
                     median_diff_r_vs_random=np.nanmedian(dv), diff_r_vs_random_ci_lo=ci(np.nanmedian(dv[idx], 1))[0], diff_r_vs_random_ci_hi=ci(np.nanmedian(dv[idx], 1))[1],
                     median_diff_R2_vs_random=np.nanmedian(dv2), diff_R2_vs_random_ci_lo=ci(np.nanmedian(dv2[idx], 1))[0], diff_R2_vs_random_ci_hi=ci(np.nanmedian(dv2[idx], 1))[1],
                     share_metabolites_better_than_random=float(np.mean(dv > 0)))
        rows.append(d)
S = pd.DataFrame(rows)
for (ds, sp), g in S[S.panel.isin(['shared', 'random', 'permet'])].groupby(['dataset', 'split'], sort=False):
    rec = dict(dataset=ds, split=sp, full_median_r=g.full_median_r.iloc[0])
    for pn in ('shared', 'permet', 'random'):
        gg = g[g.panel == pn].sort_values('k')
        ok = gg[gg.ratio_r >= 0.9]; ok2 = gg[gg.ratio_r_ci_lo >= 0.9]
        rec[f'{pn}_smallest_k_ratio_ge_0.90'] = int(ok.k.iloc[0]) if len(ok) else np.nan
        rec[f'{pn}_ratio_at_that_k'] = float(ok.ratio_r.iloc[0]) if len(ok) else np.nan
        rec[f'{pn}_smallest_k_ci_lower_ge_0.90'] = int(ok2.k.iloc[0]) if len(ok2) else np.nan
        rec[f'{pn}_sizes_tested'] = ','.join(str(int(v)) for v in gg.k)
    small.append(rec)
for df in (long, S):
    df.insert(1, 'dataset_label', df.dataset.map(NAMES)); df['split_label'] = df.split.map(SPLIT); df['panel_label'] = df.panel.map(PANEL)
M = pd.DataFrame(small); M.insert(1, 'dataset_label', M.dataset.map(NAMES)); M['split_label'] = M.split.map(SPLIT)
long.to_csv(f'{DEST}/gene_panels_results.csv', index=False, encoding='utf-8-sig')
S.to_csv(f'{DEST}/gene_panels_summary.csv', index=False, encoding='utf-8-sig')
M.to_csv(f'{DEST}/gene_panels_smallest.csv', index=False, encoding='utf-8-sig')
print(S.shape, long.shape, M.shape)
