"""Analysis 5 statistics: segment and chromosome removal losses (pooled OOF R2), circular-shift nulls, per-fold REML
variance shares and LRT, paired Ward-50 bootstrap, pre-specified segment flags, comparison with known loci.
Writes out/kernel_segment_results.csv, out/kernel_chromosome_results.csv, out/kernel_segment_flags.csv,
out/kernel_top_segments_loci.csv."""
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
TG = ['Sucrose', 'Raffinose', 'Oleic acid', 'Linoleic acid', 'Palmitic acid', 'log2(Oleic/Linoleic)', 'Lysine', 'Methionine', 'AA_index']
SLUG = {'log2(Oleic/Linoleic)': 'ratio_OL', 'Oleic acid': 'Oleic', 'Linoleic acid': 'Linoleic', 'Palmitic acid': 'Palmitic'}
SCH = ('random', 'genetic')
GRID_S = [0.0, None, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7]
GRID_C = [0.0, None, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.8]
BWK = Path(r'maize_project/reports/step8_20261023/kernel/setup/bootstrap_weights_kernel.npy')
R11 = Path(r'maize_project/reports/step11_20261025/kernel_loci')
KGENES = {'oil/fatty acid': ['dgati2', 'dgatii1', 'fad1', 'fad2', 'fat1', 'fat2', 'wri1', 'wri2'],
          'amino acid': ['o2', 'o1', 'fl2', 'o7', 'lkrsdh1', 'ask1', 'ask2'],
          'sugar/starch': ['sh1', 'su1', 'sh2', 'bt2', 'sus1', 'ae1', 'wx1'],
          'raffinose': ['rafs1', 'rafs2', 'rafs3', 'gols1', 'aga1', 'aga2', 'aga4', 'aga6']}


def slug(t):
    return SLUG.get(t, t)


def wr2(W, y, p):
    sw = W.sum(1)
    ybar = (W @ y) / sw
    sst = W @ (y ** 2) - sw * ybar ** 2
    return 1.0 - (W @ ((y - p) ** 2)) / sst


def bh(p):
    p = np.asarray(p, float); n = p.size; o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


def wval(grid, w0, x):
    return [w0 if g is None else g for g in grid][x]


def main():
    W = np.load(BWK).astype(np.float64)
    S = pd.read_csv(OUT / 'annotation' / 'kernel_segments.csv')
    NB = np.load(OUT / 'annotation' / 'kernel_null_blocks.npz')
    KZ = [np.load(OUT / 'ckpt' / f'kernel_k{k}.npz') for k in range(5)]
    GZ = {(sc, k): np.load(OUT / 'ckpt' / f'gate_kernel_{sc}_{k}.npz') for sc in SCH for k in range(5)}
    nseg = len(S)
    sb = NB['seg_blocks'][:200]          # addendum A1: first 200 null blocks
    seg_rows, chr_rows = [], []
    for si, sc in enumerate(SCH):
        for ti, t in enumerate(TG):
            s = slug(t)
            te = np.concatenate([GZ[(sc, k)][f'{s}_te'] for k in range(5)])
            y = np.concatenate([GZ[(sc, k)][f'{s}_y'] for k in range(5)])
            pf = np.concatenate([GZ[(sc, k)][f'{s}_pred'] for k in range(5)])
            sst = float(np.sum((y - y.mean()) ** 2)); sse_f = float(np.sum((y - pf) ** 2)); r2f = 1 - sse_f / sst
            Wt = W[:, te]; bf = wr2(Wt, y, pf)
            sse_null = sum(KZ[k]['segnull_sse'][:, si, ti] for k in range(5))
            loss_null = (sse_null - sse_f) / sst
            for kind, nun, grid in (('seg', nseg, GRID_S), ('chr', 10, GRID_C)):
                P0 = np.concatenate([KZ[k][f'{kind}_pred0_{sc}_{s}'] for k in range(5)], axis=1)
                PB = np.concatenate([KZ[k][f'{kind}_predbest_{sc}_{s}'] for k in range(5)], axis=1)
                LL = np.stack([KZ[k][f'{kind}_ll'][:, :, si, ti] for k in range(5)])       # folds x units x grid
                BWs = np.stack([KZ[k][f'{kind}_bestw'][:, si, ti] for k in range(5)])      # folds x units
                w0 = KZ[0][f'{kind}_w0']
                for u in range(nun):
                    sse0 = float(np.sum((y - P0[u]) ** 2)); loss = (sse0 - sse_f) / sst
                    bd = bf - wr2(Wt, y, P0[u].astype(np.float64))
                    lrt, wh = [], []
                    for k in range(5):
                        wb = BWs[k, u]
                        if np.isclose(wb, w0[u]):
                            lrt.append(0.0)
                        else:
                            gi = [i for i, g in enumerate(grid) if g is not None and np.isclose(g, wb)][0]
                            lrt.append(max(0.0, 2 * (LL[k, u, gi] - LL[k, u, 1])))
                        wh.append(wb)
                    lrt, wh = np.array(lrt), np.array(wh)
                    p1 = np.where(wh > w0[u], 0.5 * stats.chi2.sf(lrt, 1), 1.0)
                    r2b = 1 - float(np.sum((y - PB[u]) ** 2)) / sst
                    rec = dict(target=t, scheme=sc, R2_full=r2f, R2_removed=1 - sse0 / sst, loss=loss, boot_lo=float(np.quantile(bd, 0.025)),
                               boot_hi=float(np.quantile(bd, 0.975)), w0=float(w0[u]), w_hat_mean=float(wh.mean()), w_ratio_mean=float(wh.mean() / w0[u]),
                               folds_w_gt_w0=int(np.sum(wh > w0[u] * (1 + 1e-9))), lrt_mean=float(lrt.mean()), R2_weighted=r2b, gain_weighted=r2b - r2f)
                    if kind == 'seg':
                        a, b = int(S.col_start[u]), int(S.col_end[u])
                        keep = ~((sb[:, 0] < b) & (a < sb[:, 1]))
                        ln = loss_null[keep]
                        rec.update(seg_id=S.seg_id[u], chrom=int(S.chrom[u]), v3_start=int(S.v3_start[u]), v3_end=int(S.v3_end[u]),
                                   v5_start=S.v5_start[u], v5_end=S.v5_end[u], n_markers=int(S.n_markers[u]),
                                   p_emp=float((1 + np.sum(ln >= loss)) / (ln.size + 1)), n_null=int(ln.size),
                                   null_q95=float(np.quantile(ln, 0.95)), folds_lrt_bonf=int(np.sum(p1 < 0.05 / nseg)))
                        seg_rows.append(rec)
                    else:
                        cn = sum(KZ[k]['chrnull_sse'][u, :, si, ti] for k in range(5))
                        lnc = (cn - sse_f) / sst
                        rec.update(chrom=u + 1, p_emp=float((1 + np.sum(lnc >= loss)) / (lnc.size + 1)), n_null=int(lnc.size),
                                   null_mean=float(lnc.mean()), null_q95=float(np.quantile(lnc, 0.95)), folds_lrt_bonf=int(np.sum(p1 < 0.05 / 10)))
                        chr_rows.append(rec)
    SG = pd.DataFrame(seg_rows)
    SG['q_BH_emp'] = np.nan
    for (t, sc), d in SG.groupby(['target', 'scheme']):
        SG.loc[d.index, 'q_BH_emp'] = bh(d.p_emp.to_numpy())
    SG['flag'] = (SG.folds_lrt_bonf >= 4) & (SG.p_emp < 0.05) & (SG.boot_lo > 0)
    CH = pd.DataFrame(chr_rows)
    # loci
    fdx = pd.read_csv(r'data/cubic/external/pretrain/annotation/Zm00001eb.1.fulldata.txt.gz', sep='\t', header=None,
                      low_memory=False).drop_duplicates(1)
    sym = fdx[[1, 7, 8, 10]]; sym.columns = ['gene', 'chrom', 'start', 'symbol']
    kg = []
    for grp, ss in KGENES.items():
        for x in ss:
            m = sym[sym.symbol == x]
            for _, r_ in m.iterrows():
                c = int(str(r_.chrom).replace('chr', '')) if str(r_.chrom).replace('chr', '').isdigit() else -1
                hit = S[(S.chrom == c) & (S.v5_start <= r_.start) & (S.v5_end >= r_.start)]
                if len(hit) == 0:
                    d = S[S.chrom == c].copy()
                    d['dist'] = np.minimum(np.abs(d.v5_start - r_.start), np.abs(d.v5_end - r_.start))
                    hit = d.sort_values('dist').head(1)
                kg.append(dict(group=grp, symbol=x, gene=r_.gene, chrom=c, v5_pos=int(r_.start), seg_id=hit.seg_id.iloc[0] if len(hit) else ''))
    KG = pd.DataFrame(kg)
    KG.to_csv(OUT / 'out' / 'kernel_known_genes_segments.csv', index=False, encoding='utf-8-sig')
    names = np.load(r'data/cubic/geno/cubic_grid20kb.npz', allow_pickle=True)['marker_names'].astype(str)
    keep = np.load(Path(r'data/cubic/external/step16/plantcad/prior_models_bundle.npz'))['keep']
    col_of = {m: i for i, m in enumerate(names[keep])}
    seg_of_col = np.zeros(len(keep), int)
    for u in range(nseg):
        seg_of_col[S.col_start[u]:S.col_end[u]] = u
    lf = pd.read_csv(R11 / 'leads_per_fold.csv')
    lf = lf[lf.fit_scope == 'outer'] if 'outer' in set(lf.fit_scope) else lf
    lf['seg_id'] = [S.seg_id[seg_of_col[col_of[m]]] if m in col_of else '' for m in lf.marker]
    r11 = lf.groupby(['target', 'seg_id']).apply(lambda d: d[['scheme', 'outer_fold']].drop_duplicates().shape[0]).rename('n_within_fold_association_leads').reset_index()
    amp = pd.read_csv(R11 / 'amp_gwas_leads.csv')
    amp['seg_id'] = [S.seg_id[seg_of_col[col_of[m]]] if m in col_of else '' for m in amp.marker]
    SG = SG.merge(r11, on=['target', 'seg_id'], how='left')
    SG['n_within_fold_association_leads'] = SG.n_within_fold_association_leads.fillna(0).astype(int)
    ampg = amp.groupby(['target', 'seg_id']).agg(amp_leads=('marker', 'size'), amp_min_p=('p', 'min')).reset_index()
    SG = SG.merge(ampg, on=['target', 'seg_id'], how='left')
    SG['amp_leads'] = SG.amp_leads.fillna(0).astype(int)
    kgs = KG.groupby('seg_id').symbol.apply(lambda s: ';'.join(sorted(set(s)))).to_dict()
    SG['known_genes'] = SG.seg_id.map(kgs).fillna('')
    SG.to_csv(OUT / 'out' / 'kernel_segment_results.csv', index=False, encoding='utf-8-sig')
    CH.to_csv(OUT / 'out' / 'kernel_chromosome_results.csv', index=False, encoding='utf-8-sig')
    SG[SG.flag].to_csv(OUT / 'out' / 'kernel_segment_flags.csv', index=False, encoding='utf-8-sig')
    top = SG.sort_values('loss', ascending=False).groupby(['target', 'scheme']).head(5)
    top.to_csv(OUT / 'out' / 'kernel_top_segments_loci.csv', index=False, encoding='utf-8-sig')
    print('flags', int(SG.flag.sum()), SG[SG.flag][['target', 'scheme', 'seg_id', 'loss', 'p_emp', 'folds_lrt_bonf', 'w_ratio_mean', 'known_genes', 'n_within_fold_association_leads']].to_string())
    print(CH[['target', 'scheme', 'chrom', 'loss', 'p_emp', 'w_ratio_mean', 'folds_lrt_bonf']].round(4).to_string()[:4000])


if __name__ == '__main__':
    main()
