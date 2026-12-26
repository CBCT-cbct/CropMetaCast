
"""locus_scan_hzau.py -- HZAU leaf/grain I1/I2/I4 building blocks: GBLUP, marker-effect
back-solve, full in-fold EMMAX-style marker scan (share+p for ALL markers, not just best).

Algebra for GRM / REMLX / REMLVec / fold_filter_and_standardize / random_folds is an
unchanged copy of work/panel_three_species_parallel/out/R/scripts/ipk_curve_lib.py (earlier pipeline
), itself a faithful copy of atlas_models.py / cv_core.py (atlas P7).
The full per-marker scan (vs the earlier version's single best-marker-only `largest_share`) and the
marker-effect back-solve + Gini are newly added here, same underlying GLS algebra.
"""
import numpy as np, json, time, sys, os
from scipy.stats import t as student_t

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
NPROC = int(os.environ.get('R34_NPROC', '30'))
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
    sd = Z.std(0)
    sd[sd < 1e-12] = 1.0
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


def random_folds(n, k=5, seed=20261130):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    folds = np.array_split(order, k)
    out = []
    for i in range(k):
        test = np.sort(folds[i])
        train = np.sort(np.concatenate([folds[j] for j in range(k) if j != i]))
        out.append((train, test))
    return out


def gini(x):
    x = np.sort(np.abs(np.asarray(x, float)))
    n = len(x)
    if n == 0 or x.sum() <= 1e-300:
        return float('nan')
    cum = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)


def full_scan_and_effects(X_std, d, U, log_delta, alpha, y_train_rot, it, p_thresh=1e-6, topk=15, chunk=2048):
    """X_std: n x m standardized training markers (not yet rotated). d: (n,) eigvals.
    U: n x n eigvecs. log_delta: (k,) per target. alpha: (n,k) GBLUP dual coeffs (ROTATED
    space scaling as in REMLVec.fit_many: already = U @ (w*r), i.e. USABLE DIRECTLY for
    marker-effect back-solve b = X_std.T @ alpha_raw / m, where alpha_raw is the ORIGINAL
    (non-rotated) dual: alpha_raw = fit['alpha'] from REMLVec (already un-rotated, see
    atlas_models.Genetics.fit: alpha stored in observation space). y_train_rot: (n,k) =
    U.T @ Y. it: (n,) = U.T @ ones(n).
    Returns per target: gini of |marker effect|, top1pct marker-index set, top-K share sum.
    """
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
    hits = {j: [] for j in range(k)}  # j -> list of (marker_idx, p, share)
    marker_effect = X_std.T @ alpha / m  # m x k  (back-solved GBLUP marker effects)
    for start in range(0, m, chunk):
        xblock = X_std[:, start:start + chunk]
        z = U.T @ xblock  # n x c  (rotate this chunk)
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
            ps = pval[rows, cols]
            shs = share[rows, cols]
            for r_, c_, p_, s_ in zip(idxs, cols, ps, shs):
                hits[int(c_)].append((int(r_), float(p_), float(s_)))
        combined_idx = np.concatenate([cur_idx, np.broadcast_to(np.arange(start, start + c), (k, c))], axis=1)
        combined_share = np.concatenate([cur_share, share.T], axis=1)
        order = np.argsort(-combined_share, axis=1)[:, :topk]
        cur_idx = np.take_along_axis(combined_idx, order, axis=1)
        cur_share = np.take_along_axis(combined_share, order, axis=1)
    return marker_effect, hits, cur_idx, cur_share


def process_tissue(tissue, G_sub, M, feat_ids, chrom, pos, outdir, seed=20261130):
    os.makedirs(outdir, exist_ok=True)
    n, mfull = G_sub.shape
    k = M.shape[1]
    folds = random_folds(n, 5, seed)
    K, n_kept = grm(G_sub)
    print(f'[{tissue}] n={n} m={mfull} markers_kept_global={n_kept}', flush=True)
    fold_records = []
    stable_sets = {j: [] for j in range(k)}  # per target: list of sets (one per fold) of top1% marker idx
    top_shares = {j: [] for j in range(k)}   # per target: list of (top1,top5,top10) per fold
    ginis = {j: [] for j in range(k)}
    all_hits = {j: [] for j in range(k)}     # per target: list of (fold, marker_idx, p, share)
    for fold, (train, test) in enumerate(folds):
        t0 = time.time()
        Ytr = M[train]
        col_mean = np.nanmean(Ytr, axis=0)
        miss = ~np.isfinite(Ytr)
        n_imputed = int(miss.sum())
        Ytr_imp = np.where(miss, col_mean[None, :], Ytr)
        X_std, keep = fold_filter_and_standardize(G_sub[train])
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
            for (midx, p, sh) in hits[j]:
                all_hits[j].append((fold, midx, p, sh))
        fold_records.append(dict(fold=fold, n_train=len(train), n_test=len(test),
                                  n_imputed_targets_cells=n_imputed, seconds=time.time() - t0,
                                  edge_count=int(np.sum(fit['edge']))))
        print(f'[{tissue}] fold {fold} done in {time.time()-t0:.1f}s, hits_total={sum(len(v) for v in hits.values())}', flush=True)

    # ---- assemble per-target summary ----
    rows = []
    for j in range(k):
        n_stable_folds = 0
        # count folds where marker is in top1% set, per marker, then check target-level: at least one marker recurring >=4 folds -> count distinct recurring markers
        counts = {}
        for s in stable_sets[j]:
            for m_ in s:
                counts[m_] = counts.get(m_, 0) + 1
        stable_markers = [m_ for m_, c in counts.items() if c >= 4]
        shares = top_shares[j]
        rows.append(dict(
            tissue=tissue, feature_id=feat_ids[j],
            n_stable_markers_top1pct_ge4of5=len(stable_markers),
            stable_marker_idx=stable_markers,
            top1_share_median=float(np.median([s[0] for s in shares])),
            top5_share_median=float(np.median([s[1] for s in shares])),
            top10_share_median=float(np.median([s[2] for s in shares])),
            gini_median=float(np.nanmedian(ginis[j])),
        ))
    with open(os.path.join(outdir, f'{tissue}_summary.json'), 'w') as f:
        json.dump(rows, f)

    # hits -> with chrom/pos attached, for locus merging later (done locally, off-cluster)
    hit_rows = []
    for j in range(k):
        for (fold, midx, p, sh) in all_hits[j]:
            hit_rows.append(dict(tissue=tissue, feature_id=feat_ids[j], fold=fold,
                                  marker_idx=int(midx), chrom=str(chrom[midx]), pos=int(pos[midx]),
                                  p=p, share=sh))
    with open(os.path.join(outdir, f'{tissue}_hits.json'), 'w') as f:
        json.dump(hit_rows, f)
    with open(os.path.join(outdir, f'{tissue}_folds.json'), 'w') as f:
        json.dump(fold_records, f)
    print(f'[{tissue}] COMPLETE: {len(rows)} targets, {len(hit_rows)} total p<1e-6 hits', flush=True)


def main():
    bundle = np.load(os.path.join(OUT, 'hzau_bundle.npz'), allow_pickle=True)
    dosage = bundle['dosage'].astype(np.float32)
    dosage[dosage < 0] = np.nan
    chrom, pos = bundle['chrom'], bundle['pos']
    for tissue in ['leaf', 'grain']:
        geno_rows = bundle[f'{tissue}_geno_rows']
        M = bundle[f'{tissue}_M']
        feat_ids = bundle[f'{tissue}_feat_ids']
        G_sub = dosage[geno_rows]
        process_tissue(tissue, G_sub, M, feat_ids, chrom, pos, os.path.join(OUT, 'out'))
    with open(os.path.join(OUT, 'out', 'DONE_FLAG'), 'w') as f:
        f.write('done ' + time.strftime('%Y-%m-%d %H:%M:%S'))


if __name__ == '__main__':
    main()
