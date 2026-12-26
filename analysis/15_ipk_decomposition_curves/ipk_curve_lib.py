"""ipk_curve_lib.py -- Track R shared library.

Faithful reimplementations of the locked atlas algorithms (cv_core.REMLX,
cv_core.grm, atlas_models.Genetics.largest_share / P7 EMMAX scan,
atlas_statistics.association) needed for HZAU (rice) and IPK (canola) Track R
analyses: G-arm GBLUP, REML SNP heritability (P1), largest-locus GLS partial
variance share (P7), and the H5 partial-Spearman association statistic.

Deviation (declared): REMLVec below is a vectorised multi-trait version of
cv_core.REMLX (single shared eigendecomposition, same REML profile
likelihood and log-delta grid/edge-extension, evaluated for many traits at
once). This is the "vectorised re-implementation ... allowed only if it
reproduces the ... arm to max abs difference 1e-8" pattern already used in
this project (protocol section 2); validated against the exact
cv_core.REMLX class below (see validate_remlvec() in the driver script).
"""
from __future__ import annotations
import numpy as np
from scipy import stats as _stats

LOG_DELTA = np.round(np.linspace(-3.0, 3.0, 121), 10)
DELTA_EXT_STEPS, DELTA_EXT_MAX = 40, 2


# ----------------------------------------------------------------- genomics
def grm(G, call_min=0.9, maf_min=0.05):
    """VanRaden method-1 GRM, exactly cv_core.grm: call>=0.9, MAF>=0.05,
    standardised markers, Gower-trace-normalised. G: n x m, 0/1/2 (NaN allowed).
    Returns (K, n_markers_kept)."""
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


# ------------------------------------------------------------- REML GBLUP
class REMLX:
    """Exact copy of cv_core.REMLX (single trait, intercept-only fixed effect)."""

    def __init__(self, K_tr):
        d, U = np.linalg.eigh(K_tr)
        self.d, self.U, self.n = np.clip(d, 0.0, None), U, K_tr.shape[0]

    def _scan(self, yt, Xt, grid):
        nq = self.n - Xt.shape[1]
        out = []
        for ld in grid:
            w = 1.0 / (self.d + 10.0 ** ld)
            XW = Xt.T * w
            A, b = XW @ Xt, XW @ yt
            beta = np.linalg.solve(A, b)
            r = yt - Xt @ beta
            Q = float(np.sum(r * r * w))
            ll = -0.5 * (nq * np.log(Q / nq) + np.sum(np.log(self.d + 10.0 ** ld)) + np.linalg.slogdet(A)[1]
                         + nq * (1.0 + np.log(2 * np.pi)))
            out.append((ll, ld, beta, w, r, Q))
        return out

    def fit(self, y, X, grid=LOG_DELTA):
        yt, Xt = self.U.T @ y, self.U.T @ X
        grid = np.asarray(grid, float)
        res = self._scan(yt, Xt, grid)
        n_ext = 0
        step = float(np.round(grid[1] - grid[0], 10))
        while n_ext < DELTA_EXT_MAX:
            j = int(np.argmax([r[0] for r in res]))
            if 0 < j < len(res) - 1:
                break
            if j == 0:
                new = np.round(grid[0] - step * np.arange(DELTA_EXT_STEPS, 0, -1), 10)
                res = self._scan(yt, Xt, new) + res
                grid = np.r_[new, grid]
            else:
                new = np.round(grid[-1] + step * np.arange(1, DELTA_EXT_STEPS + 1), 10)
                res = res + self._scan(yt, Xt, new)
                grid = np.r_[grid, new]
            n_ext += 1
        j = int(np.argmax([r[0] for r in res]))
        ll, ld, beta, w, r, Q = res[j]
        nq = self.n - Xt.shape[1]
        sigma_e2 = Q / nq * 10.0 ** ld
        sigma_g2 = Q / nq
        return dict(loglik=float(ll), log_delta=float(ld), beta=beta, alpha=self.U @ (w * r), n_extensions=n_ext,
                    edge=bool(j in (0, len(res) - 1)), sigma_g2=float(sigma_g2), sigma_e2=float(sigma_e2))


def h2_from_fit(fit, K_tr):
    """cv_core.h2_from_fit: heritability on the GRM scale."""
    vg = fit['sigma_g2'] * float(np.mean(np.diag(K_tr)))
    return vg / (vg + fit['sigma_e2'])


class REMLVec:
    """Vectorised multi-trait version of REMLX for an intercept-only model
    (many traits share one K_train eigendecomposition). See module docstring."""

    def __init__(self, K_tr):
        d, U = np.linalg.eigh(K_tr)
        self.d, self.U, self.n = np.clip(d, 0.0, None), U, K_tr.shape[0]

    def _scan(self, yt, ht, grid):
        n, k = yt.shape
        nq = n - 1
        ll = np.empty((len(grid), k))
        betas = np.empty((len(grid), k))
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
        """Y: n x k (no missing). Returns dict with delta,beta,alpha (n x k),
        sigma_g2,sigma_e2,edge per trait."""
        yt = self.U.T @ Y
        ht = self.U.T @ np.ones(self.n)
        grid = np.asarray(grid, float)
        ll, betas = self._scan(yt, ht, grid)
        n, k = yt.shape
        nq = n - 1
        full_grid = grid.copy()
        full_ll, full_betas = ll, betas
        for _ext in range(DELTA_EXT_MAX):
            jbest = np.argmax(full_ll, axis=0)
            at_lo = jbest == 0
            at_hi = jbest == len(full_grid) - 1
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


def gblup_predict(K_cross, alpha, beta0):
    """K_cross: n_test x n_train; alpha: n_train x k; beta0: (k,) -> n_test x k."""
    return beta0[None, :] + K_cross @ alpha


# -------------------------------------------------------- P7 locus share
def largest_share_batch(zr, d, log_delta, y_train, it):
    """Batched largest-locus GLS partial variance share (atlas P7 / EMMAX),
    exact algebra of atlas_models.Genetics.largest_share, vectorised over many
    target features (columns of y_train) at once.
    zr: n x m rotated-and-standardised marker matrix (eig.U.T @ X_std).
    d: (n,) eigenvalues of K_train.
    log_delta: (k,) per-feature log10(delta) from the feature's own GBLUP fit.
    y_train: (n, k) training-fold trait values, ROTATED (eig.U.T @ y), no missing.
    it: (n,) = eig.U.T @ ones(n), shared.
    Returns (k,) array of max_j zy_j^2 / (zz_j * yy) per feature, clipped to [0,1].
    """
    n, m = zr.shape
    k = y_train.shape[1]
    delta = 10.0 ** np.asarray(log_delta, float)
    W = 1.0 / (d[:, None] + delta[None, :])            # n x k
    yt = y_train
    ii = np.sum(W * (it[:, None] ** 2), axis=0)          # k
    yi = np.sum(W * it[:, None] * yt, axis=0)            # k
    yy = np.sum(W * yt * yt, axis=0) - yi * yi / ii      # k
    best = np.zeros(k)
    chunk = 2048
    for start in range(0, m, chunk):
        z = zr[:, start:start + chunk]                   # n x c
        zi = z.T @ (W * it[:, None])                     # c x k
        zy = z.T @ (W * yt)                               # c x k
        zz = (z * z).T @ W - zi * zi / ii[None, :]        # c x k
        zy = zy - zi * yi[None, :] / ii[None, :]
        share = np.divide(zy * zy, zz * yy[None, :], out=np.zeros_like(zz), where=zz > 1e-12)
        best = np.maximum(best, np.max(share, axis=0))
    return np.clip(best, 0, 1)


def fold_filter_and_standardize(G_train, call_min=0.9, maf_min=0.05):
    """Per-training-fold marker filter + standardisation + mean-impute, exactly
    the filter inside atlas_models.Genetics.largest_share. G_train: n x m (NaN
    allowed). Returns (X_std, keep)."""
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


# --------------------------------------------------------------- statistics
def association(x, y, h2=None, classes=None):
    """Exact copy of atlas_statistics.association: raw Spearman (h2=None) or
    rank-residual partial Spearman controlling rank(h2) (+ class dummies)."""
    m = np.isfinite(x) & np.isfinite(y)
    if h2 is not None:
        m &= np.isfinite(h2)
    x, y = np.asarray(x)[m], np.asarray(y)[m]
    n = len(x)
    if n < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, n
    if h2 is None:
        stat, p = _stats.spearmanr(x, y)
        return float(stat), float(p), n
    hr = _stats.rankdata(np.asarray(h2)[m])
    cl = np.asarray(classes)[m] if classes is not None else np.repeat('all', n)
    levels = sorted(set(cl))
    Z = np.column_stack([np.ones(n), hr] + [(cl == v).astype(float) for v in levels[1:]])
    rank = np.linalg.matrix_rank(Z)
    if n <= rank + 2:
        return np.nan, np.nan, n
    xr, yr = _stats.rankdata(x), _stats.rankdata(y)
    xr = xr - Z @ np.linalg.lstsq(Z, xr, rcond=None)[0]
    yr = yr - Z @ np.linalg.lstsq(Z, yr, rcond=None)[0]
    if np.linalg.norm(xr) < 1e-10 or np.linalg.norm(yr) < 1e-10:
        return np.nan, np.nan, n
    rho = float(np.clip(np.dot(xr, yr) / (np.linalg.norm(xr) * np.linalg.norm(yr)), -1, 1))
    df = n - rank - 1
    t = rho * np.sqrt(df / max(1 - rho * rho, 1e-30))
    return rho, float(2 * _stats.t.sf(abs(t), df)), n


def holm(p):
    p = np.asarray(p, float)
    ix = np.argsort(p, kind='stable')
    adjusted = np.minimum(1, np.maximum.accumulate(p[ix] * (len(p) - np.arange(len(p)))))
    result = np.empty(len(p))
    result[ix] = adjusted
    return result


def bootstrap_ci(values, stat_fn, B=2000, seed=0, alpha=0.05):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return np.nan, np.nan, np.nan
    point = stat_fn(values)
    boots = np.empty(B)
    idx_all = rng.integers(0, n, size=(B, n))
    for i in range(B):
        boots[i] = stat_fn(values[idx_all[i]])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def pooled_r2_r(y_true, y_pred):
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[m], y_pred[m]
    if len(yt) < 3 or np.std(yt) < 1e-12:
        return np.nan, np.nan
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - yt.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    r = np.corrcoef(yt, yp)[0, 1] if np.std(yp) > 1e-12 else 0.0   # constant prediction: r = 0 (Methods; release v1.1)
    return float(r2), float(r)


# ------------------------------------------------- A-G G: relatedness vs error
def ag_g_statistic(K, folds, M, pred_test, seed=20261130, B=2000):
    """Exact algebra of troles_dg.run_g (protocol_GT_roles_AG_v1.md, analysis G):
    relatedness = max off-diagonal K to the fold's training rows;
    error = mean over targets of the squared standardised G-arm prediction
    error, standardised by the TRAINING fold's observed-label population SD
    (ddof=0); one-sided Spearman(relatedness, -error), alternative='greater'.
    K: n x n. folds: list of (train, test) index arrays covering all n rows
    exactly once. M: n x k true values (NaN allowed). pred_test: n x k, NaN
    off the line's own test fold.
    Returns dict with relatedness, error (n,), rho, p, ci, n_test, etc.
    """
    n, k = M.shape
    relatedness = np.full(n, np.nan)
    squared = np.full((n, k), np.nan)
    train_n = np.zeros(n, int)
    for train, test in folds:
        block = K[np.ix_(test, train)]
        relatedness[test] = np.max(block, axis=1)
        train_n[test] = len(train)
        for j in range(k):
            ytr = M[train, j]
            observed = np.isfinite(ytr)
            sd = float(np.std(ytr[observed], ddof=0)) if observed.any() else np.nan
            if not (np.isfinite(sd) and sd > 0):
                continue
            ytest, pred = M[test, j], pred_test[test, j]
            valid = np.isfinite(ytest) & np.isfinite(pred)
            idx = test[valid]
            squared[idx, j] = ((ytest[valid] - pred[valid]) / sd) ** 2
    count = np.isfinite(squared).sum(axis=1)
    error = np.divide(np.nansum(squared, axis=1), count, out=np.full(n, np.nan), where=count > 0)
    valid = np.isfinite(relatedness) & np.isfinite(error)
    x, e, tn = relatedness[valid], error[valid], train_n[valid]
    out = dict(n_test=int(valid.sum()), n_excluded=int((~valid).sum()),
                median_relatedness=float(np.median(x)) if len(x) else np.nan,
                median_standardised_error=float(np.median(e)) if len(e) else np.nan,
                median_training_n=float(np.median(tn)) if len(tn) else np.nan,
                relatedness=relatedness, error=error, train_n=train_n, valid=valid,
                rho=np.nan, p_value=np.nan, rho_ci_low=np.nan, rho_ci_high=np.nan, status='NOT_EVALUABLE')
    if len(x) >= 50 and np.ptp(x) > 0 and np.ptp(e) > 0:
        res = _stats.spearmanr(x, -e, alternative='greater')
        out.update(rho=float(res.statistic), p_value=float(res.pvalue), status='EVALUABLE')
        rng = np.random.default_rng(seed)
        boots = np.empty(B)
        for b in range(B):
            ix = rng.integers(0, len(x), len(x))
            xx, ee = x[ix], e[ix]
            boots[b] = _stats.spearmanr(xx, -ee).statistic if (np.ptp(xx) > 0 and np.ptp(ee) > 0) else np.nan
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        out['rho_ci_low'], out['rho_ci_high'] = float(lo), float(hi)
    return out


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
