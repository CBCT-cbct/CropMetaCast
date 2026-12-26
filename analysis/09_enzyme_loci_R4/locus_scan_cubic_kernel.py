
"""locus_scan_cubic_kernel.py -- maize CUBIC kernel G-arm scan for I4 cross-species
benchmark (lead analyst request 2026-11-13: use CUBIC kernel/AMP, never the unpublished dataset).
Algebra identical to locus_scan_hzau.py (see its docstring for provenance)."""
import numpy as np, json, time, sys, os
from scipy.stats import t as student_t

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
NPROC = int(os.environ.get('R34_NPROC', '20'))
try:
    import threadpoolctl
    threadpoolctl.threadpool_limits(NPROC)
except Exception:
    pass

LOG_DELTA = np.round(np.linspace(-3.0, 3.0, 121), 10)
DELTA_EXT_STEPS, DELTA_EXT_MAX = 40, 2

def grm(G, call_min=0.9, maf_min=0.05):
    G = np.asarray(G, float)
    call = np.isfinite(G).mean(0)
    p = np.nanmean(G, 0) / 2
    keep = (call >= call_min) & (np.minimum(p, 1 - p) >= maf_min)
    Z = G[:, keep].astype(np.float64)
    mu = np.nanmean(Z, 0)
    Z = np.where(np.isfinite(Z), Z, mu)
    sd = Z.std(0); sd[sd < 1e-12] = 1.0
    Z = (Z - mu) / sd
    K = Z @ Z.T / Z.shape[1]
    n = len(K)
    P = np.eye(n) - 1.0 / n
    return K / (np.trace(P @ K @ P) / (n - 1)), int(keep.sum())

class REMLVec:
    def __init__(self, K_tr):
        d, U = np.linalg.eigh(K_tr)
        self.d, self.U, self.n = np.clip(d, 0.0, None), U, K_tr.shape[0]
    def _scan(self, yt, ht, grid):
        n, k = yt.shape
        nq = n - 1
        ll = np.empty((len(grid), k)); betas = np.empty((len(grid), k))
        for gi, ld in enumerate(grid):
            w = 1.0 / (self.d + 10.0 ** ld)
            A = float(np.sum(ht * ht * w))
            b = (w * ht) @ yt
            beta = b / A
            r = yt - ht[:, None] * beta[None, :]
            Q = np.sum(r * r * w[:, None], axis=0)
            ll[gi] = -0.5 * (nq * np.log(Q / nq) + np.sum(np.log(self.d + 10.0 ** ld)) + np.log(A)
                              + nq * (1.0 + np.log(2 * np.pi)))
            betas[gi] = beta
        return ll, betas
    def fit_many(self, Y, grid=LOG_DELTA):
        yt = self.U.T @ Y
        ht = self.U.T @ np.ones(self.n)
        grid = np.asarray(grid, float)
        ll, betas = self._scan(yt, ht, grid)
        n, k = yt.shape
        nq = n - 1
        full_grid, full_ll, full_betas = grid.copy(), ll, betas
        for _ext in range(DELTA_EXT_MAX):
            jbest = np.argmax(full_ll, axis=0)
            at_lo, at_hi = jbest == 0, jbest == len(full_grid) - 1
            if not (at_lo.any() or at_hi.any()):
                break
            step = float(np.round(full_grid[1] - full_grid[0], 10))
            new_lo = np.round(full_grid[0] - step * np.arange(DELTA_EXT_STEPS, 0, -1), 10)
            new_hi = np.round(full_grid[-1] + step * np.arange(1, DELTA_EXT_STEPS + 1), 10)
            ll_lo, b_lo = self._scan(yt, ht, new_lo)
            ll_hi, b_hi = self._scan(yt, ht, new_hi)
            full_grid = np.r_[new_lo, full_grid, new_hi]
            full_ll = np.r_[ll_lo, full_ll, ll_hi]
            full_betas = np.r_[b_lo, full_betas, b_hi]
        jbest = np.argmax(full_ll, axis=0)
        ld = full_grid[jbest]
        beta = full_betas[jbest, np.arange(k)]
        delta = 10.0 ** ld
        w = 1.0 / (self.d[:, None] + delta[None, :])
        r = yt - ht[:, None] * beta[None, :]
        Q = np.sum(r * r * w, axis=0)
        sigma_e2 = Q / nq * delta
        sigma_g2 = Q / nq
        alpha = self.U @ (w * r)
        edge = (jbest == 0) | (jbest == len(full_grid) - 1)
        return dict(log_delta=ld, beta=beta, alpha=alpha, sigma_g2=sigma_g2, sigma_e2=sigma_e2, edge=edge)

def fold_filter_and_standardize(G_train, call_min=0.9, maf_min=0.05):
    G_train = np.asarray(G_train, float)
    n, m = G_train.shape
    count = np.isfinite(G_train).sum(0)
    mean = np.divide(np.nansum(G_train, 0), count, out=np.zeros(m), where=count > 0)
    freq = mean / 2
    keep = (count / n >= call_min) & (np.minimum(freq, 1 - freq) >= maf_min)
    X = np.where(np.isfinite(G_train), G_train, mean)
    sd = X.std(0)
    keep &= sd > 1e-12
    X = (X - mean) / np.where(sd > 1e-12, sd, 1)
    X[:, ~keep] = 0
    return X, keep

def random_folds_from_json(folds):
    return [(np.asarray(f['train']), np.asarray(f['test'])) for f in folds]

def gini(x):
    x = np.sort(np.abs(np.asarray(x, float)))
    n = len(x)
    if n == 0 or x.sum() <= 1e-300:
        return float('nan')
    cum = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)

def full_scan_and_effects(X_std, d, U, log_delta, alpha, y_train_rot, it, p_thresh=1e-6, topk=15, chunk=2048):
    n, m = X_std.shape
    k = y_train_rot.shape[1]
    delta = 10.0 ** np.asarray(log_delta, float)
    W = 1.0 / (d[:, None] + delta[None, :])
    yt = y_train_rot
    ii = np.sum(W * (it[:, None] ** 2), axis=0)
    yi = np.sum(W * it[:, None] * yt, axis=0)
    yy = np.sum(W * yt * yt, axis=0) - yi * yi / ii
    cur_idx = np.full((k, topk), -1, dtype=np.int64)
    cur_share = np.full((k, topk), -1.0, dtype=np.float64)
    hits = {j: [] for j in range(k)}
    marker_effect = X_std.T @ alpha / m
    for start in range(0, m, chunk):
        xblock = X_std[:, start:start + chunk]
        z = U.T @ xblock
        c = z.shape[1]
        zi = z.T @ (W * it[:, None])
        zy = z.T @ (W * yt)
        zz = (z * z).T @ W - zi * zi / ii[None, :]
        zy2 = zy - zi * yi[None, :] / ii[None, :]
        share = np.divide(zy2 * zy2, zz * yy[None, :], out=np.zeros_like(zz), where=zz > 1e-12)
        share = np.clip(share, 0, 1)
        stat = np.sqrt(np.maximum(0., (n - 2) * share / np.maximum(1 - share, 1e-300)))
        pval = 2 * student_t.sf(stat, n - 2)
        rows, cols = np.where(pval < p_thresh)
        if len(rows):
            idxs = start + rows
            for r_, c_, p_, s_ in zip(idxs, cols, pval[rows, cols], share[rows, cols]):
                hits[int(c_)].append((int(r_), float(p_), float(s_)))
        combined_idx = np.concatenate([cur_idx, np.broadcast_to(np.arange(start, start + c), (k, c))], axis=1)
        combined_share = np.concatenate([cur_share, share.T], axis=1)
        order = np.argsort(-combined_share, axis=1)[:, :topk]
        cur_idx = np.take_along_axis(combined_idx, order, axis=1)
        cur_share = np.take_along_axis(combined_share, order, axis=1)
    return marker_effect, hits, cur_idx, cur_share

def main():
    b = np.load(os.path.join(OUT, 'cubic_kernel_bundle.npz'), allow_pickle=True)
    G = b['G'].astype(np.float64)
    M = b['Y'].astype(np.float64)
    feat_ids = b['targets']
    folds = random_folds_from_json(json.loads(b['folds_json'].item()))
    n, mfull = G.shape
    k = M.shape[1]
    K, n_kept = grm(G)
    print(f'n={n} m={mfull} markers_kept={n_kept}', flush=True)
    stable_sets = {j: [] for j in range(k)}
    top_shares = {j: [] for j in range(k)}
    ginis = {j: [] for j in range(k)}
    for fold, (train, test) in enumerate(folds):
        t0 = time.time()
        Ytr = M[train]
        col_mean = np.nanmean(Ytr, axis=0)
        miss = ~np.isfinite(Ytr)
        Ytr_imp = np.where(miss, col_mean[None, :], Ytr)
        X_std, keep = fold_filter_and_standardize(G[train])
        reml = REMLVec(K[np.ix_(train, train)])
        fit = reml.fit_many(Ytr_imp)
        U, d = reml.U, reml.d
        y_rot = U.T @ Ytr_imp
        it = U.T @ np.ones(len(train))
        me, hits, top_idx, top_sh = full_scan_and_effects(X_std, d, U, fit['log_delta'], fit['alpha'], y_rot, it)
        n_top1 = max(1, int(round(0.01 * mfull)))
        for j in range(k):
            order = np.argsort(-np.abs(me[:, j]))[:n_top1]
            stable_sets[j].append(set(order.tolist()))
            s = top_sh[j]
            s_sorted = np.sort(s[s >= 0])[::-1]
            top_shares[j].append((float(s_sorted[:1].sum()), float(s_sorted[:5].sum()), float(s_sorted[:10].sum())))
            ginis[j].append(gini(me[:, j]))
        print(f'fold {fold} done in {time.time()-t0:.1f}s', flush=True)
    rows = []
    for j in range(k):
        counts = {}
        for s in stable_sets[j]:
            for m_ in s:
                counts[m_] = counts.get(m_, 0) + 1
        stable = [m_ for m_, c in counts.items() if c >= 4]
        shares = top_shares[j]
        rows.append(dict(feature_id=str(feat_ids[j]), n_stable_markers=len(stable),
                          top1_share_median=float(np.median([s[0] for s in shares])),
                          top5_share_median=float(np.median([s[1] for s in shares])),
                          top10_share_median=float(np.median([s[2] for s in shares])),
                          gini_median=float(np.nanmedian(ginis[j]))))
    outdir = os.path.join(OUT, 'out')
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, 'cubic_kernel_summary.json'), 'w') as f:
        json.dump(rows, f)
    with open(os.path.join(outdir, 'DONE_FLAG_CUBIC_KERNEL'), 'w') as f:
        f.write('done')
    print('COMPLETE', len(rows), 'targets', flush=True)

if __name__ == '__main__':
    main()
