"""infold_gwas.py -- I4 concentration-of-signal: in-fold GWAS top-1/5/10 share
(summed single-marker EMMAX-style partial R2, optionally merged into loci within a
window before ranking) + Gini of |GBLUP marker effect|, per fold, cached so the
expensive REML eigendecomposition + whitened-marker matrix is computed ONCE per
unique fold-training finite-row mask and shared across every target with that mask
(G/genotype arrays have no missing values; only the label matrix does).
Also computes pooled R2_G per target (for R2_G>0.05 eligibility) in the same pass.
"""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import sys, json, time, argparse
import numpy as np
from scipy import stats as spstats
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ipk_lib as L


def fold_filter_standardize(G_train):
    n, m = G_train.shape
    count = np.isfinite(G_train).sum(0)
    mean = np.divide(np.nansum(G_train, 0), count, out=np.zeros(m), where=count > 0)
    freq = mean / 2
    keep = (count / n >= 0.9) & (np.minimum(freq, 1 - freq) >= 0.05)
    X = np.where(np.isfinite(G_train), G_train, mean)
    sd = X.std(0)
    keep &= sd > 1e-12
    X = (X - mean) / np.where(sd > 1e-12, sd, 1)
    return X, keep


def gini_coefficient(x):
    x = np.abs(np.asarray(x, dtype=float))
    if x.sum() <= 0 or len(x) == 0:
        return float('nan')
    x = np.sort(x); n = len(x); cum = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)


def merge_topk(share, unit=None, pos=None, gap=250_000, ks=(1, 5, 10)):
    """If unit/pos given: collapse markers within `gap` bp on the same unit to one
    representative value (max share in the window) before ranking -- avoids summing
    LD-redundant single-marker partial R2 as if independent. Returns dict k->summed
    top-k value on the (possibly collapsed) ranking, plus n_units."""
    if unit is None:
        vals = share
    else:
        order = np.lexsort((pos, unit))
        u, p, s = unit[order], pos[order], share[order]
        vals = []
        cur_unit = None; cur_pos = None; cur_max = -1.0
        for ui, pi, si in zip(u, p, s):
            if cur_unit is None or ui != cur_unit or pi - cur_pos > gap:
                if cur_unit is not None:
                    vals.append(cur_max)
                cur_unit, cur_max = ui, si
            else:
                cur_max = max(cur_max, si)
            cur_pos = pi
        if cur_unit is not None:
            vals.append(cur_max)
        vals = np.asarray(vals)
    s_sorted = np.sort(vals)[::-1]
    out = {f'top{k}': float(s_sorted[:k].sum()) for k in ks}
    out['n_units'] = int(len(vals))
    out['max_single'] = float(s_sorted[0]) if len(s_sorted) else float('nan')
    return out


def run_target_G_pooled(K, y, folds):
    n = len(y); pred_all = np.full(n, np.nan)
    for tr, te in folds:
        mask = np.isfinite(y[tr]); tr_obs = tr[mask]
        reml = L.REMLEigen(K[np.ix_(tr_obs, tr_obs)])
        fit = reml.fit_many(y[tr_obs][:, None])
        Kcross = K[np.ix_(te, tr_obs)]
        pred_all[te] = L.gblup_predict(Kcross, fit['alpha'], fit['beta0'])[:, 0]
    return pred_all


def pooled_r2(y_true, y_pred):
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[m], y_pred[m]
    if len(yt) < 3 or np.std(yt) < 1e-12:
        return float('nan')
    return float(1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2))


def fast_gwas_fold(G, K, p_global, denom_global, M, tr, unit=None, pos=None, cache_max=40):
    ntgt = M.shape[1]
    cache = OrderedDict()
    out = {k: np.full(ntgt, np.nan) for k in ('top1', 'top5', 'top10', 'gini', 'n_eff', 'max_single')}
    lead_markers = [None] * ntgt

    def get_cache(mask):
        key = mask.tobytes()
        if key in cache:
            return cache[key]
        if len(cache) >= cache_max:
            cache.popitem(last=False)
        tr_obs = tr[mask]
        reml = L.REMLEigen(K[np.ix_(tr_obs, tr_obs)])
        Xstd, keep = fold_filter_standardize(G[tr_obs, :])
        kept_idx = np.flatnonzero(keep)
        zr = reml.U.T @ Xstd[:, kept_idx]
        it = reml.it
        Z_tr = G[tr_obs, :] - 2 * p_global[None, :]
        entry = dict(tr_obs=tr_obs, reml=reml, zr=zr, kept_idx=kept_idx, it=it, Z_tr=Z_tr, n=len(tr_obs))
        cache[key] = entry
        return entry

    for j in range(ntgt):
        y = M[:, j]
        mask = np.isfinite(y[tr])
        ent = get_cache(mask)
        tr_obs, reml, zr, kept_idx, it, Z_tr, n = (ent['tr_obs'], ent['reml'], ent['zr'], ent['kept_idx'],
                                                      ent['it'], ent['Z_tr'], ent['n'])
        fit = reml.fit_many(y[tr_obs][:, None])
        alpha = fit['alpha'][:, 0]; delta = float(fit['delta'][0])
        b_full = (Z_tr.T @ alpha) / denom_global
        w = 1.0 / (reml.d + delta + 1e-12)
        yt = reml.U.T @ y[tr_obs]
        ii = float(np.sum(w * it * it)); yi = float(np.sum(w * yt * it))
        yy = float(np.sum(w * yt * yt) - yi * yi / ii)
        zi = zr.T @ (w * it); zy = zr.T @ (w * yt)
        zz = np.einsum('ij,i,ij->j', zr, w, zr) - zi * zi / ii
        zy2 = zy - zi * yi / ii
        share = np.divide(zy2 * zy2, zz * yy, out=np.zeros_like(zz), where=zz > 1e-12)
        share = np.clip(share, 0, 1)
        df2 = n - 2
        F = np.divide(df2 * share, (1 - share), out=np.zeros_like(share), where=share < 1)
        pval = spstats.f.sf(F, 1, df2)

        u = unit[kept_idx] if unit is not None else None
        p = pos[kept_idx] if pos is not None else None
        merged = merge_topk(share, u, p)
        out['top1'][j] = merged['top1']; out['top5'][j] = merged['top5']; out['top10'][j] = merged['top10']
        out['max_single'][j] = merged['max_single']
        out['gini'][j] = gini_coefficient(b_full); out['n_eff'][j] = n
        lead_markers[j] = kept_idx[pval < 1e-6].tolist()
    return out, lead_markers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--gfile', default='G.npy')
    ap.add_argument('--yfile', default='Y.npy')
    ap.add_argument('--kfile', default=None, help='optional precomputed K.npy; else build via grm(G)')
    ap.add_argument('--foldfile', default=None, help='design.json with partitions.random; else regenerate via seed')
    ap.add_argument('--seed', type=int, default=20261129)
    ap.add_argument('--unitfile', default=None)
    ap.add_argument('--posfile', default=None)
    ap.add_argument('--tstart', type=int, default=0)
    ap.add_argument('--tend', type=int, default=10**9)
    args = ap.parse_args()

    G = np.load(os.path.join(args.data, args.gfile)).astype(float)
    Y = np.load(os.path.join(args.data, args.yfile)).astype(float)
    if np.isnan(G).any():
        col_mean = np.nanmean(G, axis=0)
        nanmask = np.isnan(G)
        G[nanmask] = np.take(col_mean, np.where(nanmask)[1])

    if args.kfile:
        K = np.load(os.path.join(args.data, args.kfile)).astype(float)
    else:
        K = L.grm(G)
    p_global = np.clip(G.mean(axis=0) / 2.0, 1e-6, 1 - 1e-6)
    denom_global = 2.0 * np.sum(p_global * (1 - p_global))

    n = G.shape[0]
    if args.foldfile:
        with open(os.path.join(args.data, args.foldfile), encoding='utf-8') as f:
            design = json.load(f)
        folds = [(np.asarray(p['train'], int), np.asarray(p['test'], int)) for p in design['partitions']['random']]
    else:
        folds = L.random_folds(n, k=5, seed=args.seed)

    unit = np.load(os.path.join(args.data, args.unitfile), allow_pickle=True) if args.unitfile else None
    pos = np.load(os.path.join(args.data, args.posfile)) if args.posfile else None

    Ysub = Y[:, args.tstart:min(args.tend, Y.shape[1])]
    ntgt = Ysub.shape[1]

    R2_G = np.full(ntgt, np.nan)
    t0 = time.time()
    for j in range(ntgt):
        R2_G[j] = pooled_r2(Ysub[:, j], run_target_G_pooled(K, Ysub[:, j], folds))
    print(json.dumps(dict(stage='r2g_done', elapsed=time.time() - t0)), flush=True)

    agg = {k: np.full((ntgt, len(folds)), np.nan) for k in ('top1', 'top5', 'top10', 'gini', 'max_single')}
    lead_by_fold = [[None] * len(folds) for _ in range(ntgt)]
    for fi, (tr, te) in enumerate(folds):
        out, lead = fast_gwas_fold(G, K, p_global, denom_global, Ysub, tr, unit, pos)
        for k in agg:
            agg[k][:, fi] = out[k]
        for j in range(ntgt):
            lead_by_fold[j][fi] = lead[j]
        print(json.dumps(dict(stage='fold_done', fold=fi, elapsed=time.time() - t0)), flush=True)

    os.makedirs(args.out, exist_ok=True)
    dest = os.path.join(args.out, f"{args.dataset}_i4_t{args.tstart}_{args.tend}.npz")
    np.savez_compressed(dest + '.tmp.npz', R2_G=R2_G,
                         top1=agg['top1'], top5=agg['top5'], top10=agg['top10'],
                         gini=agg['gini'], max_single=agg['max_single'],
                         lead_by_fold=np.array(json.dumps(lead_by_fold)))
    os.replace(dest + '.tmp.npz', dest)
    print(json.dumps(dict(stage='complete', elapsed=time.time() - t0)))


if __name__ == '__main__':
    main()
