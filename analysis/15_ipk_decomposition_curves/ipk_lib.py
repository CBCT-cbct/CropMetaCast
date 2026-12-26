
"""ipk_lib.py -- core statistical functions for IPK canola G/T/GT atlas
and Analysis A (heritable vs non-heritable T), reimplemented from the documented
methodology in protocol_ipk_canola_v1.md and protocol_GT_roles_AG_v1.md.

Pure numpy/scipy, no external project modules (see deviations in the report:
this is a faithful reimplementation of the documented algorithms, not a literal
re-execution of the fixed cv_core/r15_core/cubic_core dependency chain, which
reaches outside the files named as reusable reference).
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import eigh
from scipy.cluster.hierarchy import linkage, fcluster

# ---------------------------------------------------------------- genomics --

def grm(G):
    """VanRaden method-1 additive genomic relationship matrix. G: n x m, coded 0/1/2."""
    G = np.asarray(G, float)
    p = G.mean(axis=0) / 2.0
    p = np.clip(p, 1e-6, 1 - 1e-6)
    Z = G - 2 * p
    denom = 2.0 * np.sum(p * (1 - p))
    K = (Z @ Z.T) / denom
    return K


# ------------------------------------------------------------- REML GBLUP --

class REMLEigen:
    """Shared eigendecomposition of a training K submatrix for fast per-trait REML
    (EMMA-style restricted ML with an intercept-only fixed effect), vectorised over
    many traits/genes at once via a log-delta grid search.
    """
    def __init__(self, K_train, grid=None):
        K_train = np.asarray(K_train, float)
        n = K_train.shape[0]
        d, U = eigh(K_train)
        d = np.clip(d, 0, None)
        self.n = n
        self.d = d          # eigenvalues (n,)
        self.U = U          # eigenvectors (n,n)
        self.it = U.sum(axis=0)  # U' * 1
        if grid is None:
            grid = np.concatenate([[0.0], np.logspace(-4, 4, 161)])
        self.grid = grid

    def fit_many(self, Y_train):
        """Y_train: n x k matrix of training-fold trait/gene values (no missing).
        Returns dict(delta[k], sigma_g2[k], beta0[k], alpha (n,k))."""
        U, d, it, grid = self.U, self.d, self.it, self.grid
        Yt = U.T @ Y_train                      # n x k
        n, k = Yt.shape
        best_nll = np.full(k, np.inf)
        best_delta = np.zeros(k)
        # vectorised grid search over delta for all k traits at once
        for delta in grid:
            w = 1.0 / (d + delta + 1e-12)        # (n,)
            wit2 = float(np.sum(w * it * it))
            beta0 = (w * it) @ Yt / wit2          # (k,)
            resid = Yt - np.outer(it, beta0)
            wrss = np.sum((w[:, None]) * resid * resid, axis=0)   # (k,)
            sigma2 = wrss / max(n - 1, 1)
            sigma2 = np.maximum(sigma2, 1e-12)
            nll = 0.5 * (np.sum(np.log(d + delta + 1e-12)) + (n - 1) * np.log(sigma2) + np.log(wit2))
            better = nll < best_nll
            best_nll[better] = nll[better]
            best_delta[better] = delta
        # refit at the chosen delta per trait
        w = 1.0 / (d[:, None] + best_delta[None, :] + 1e-12)   # n x k
        wit2 = np.sum(w * it[:, None] * it[:, None], axis=0)    # k
        beta0 = np.sum(w * it[:, None] * Yt, axis=0) / wit2      # k
        resid = Yt - it[:, None] * beta0[None, :]
        wrss = np.sum(w * resid * resid, axis=0)
        sigma_g2 = np.maximum(wrss / max(n - 1, 1), 1e-12)
        alpha = U @ (w * resid)   # n x k :  U diag(1/(d+delta)) U' (y - beta0*1)
        return dict(delta=best_delta, sigma_g2=sigma_g2, beta0=beta0, alpha=alpha)


def gblup_predict(K_cross, alpha, beta0):
    """K_cross: n_test x n_train ; alpha: n_train x k ; beta0: (k,) -> n_test x k"""
    return beta0[None, :] + K_cross @ alpha


def gblup_heritability(delta):
    return 1.0 / (1.0 + delta)


# ---------------------------------------------------------- ridge / KRR --

GRID_FRACTIONS = np.logspace(-3, 3, 41)   # regularisation-fraction grid (documented choice; see deviations)


class DualRidgePath:
    """Centred, trace-normalised dual ridge regression path (same algebra as the
    documented FastRidge/KernelRidge.path trick: one eigendecomposition gives the
    ridge solution for an entire grid of regularisation fractions at once).
    """
    def __init__(self, Xa, Xb, mask):
        Xa = np.asarray(Xa, float)
        Xb = np.asarray(Xb, float)
        mean = Xa.mean(axis=0)
        a, b = Xa - mean, Xb - mean
        energy = np.mean(np.sum(a * a, axis=1))
        if not energy > 1e-12:
            raise ValueError('Degenerate feature energy')
        a, b = a / np.sqrt(energy), b / np.sqrt(energy)
        a = a[mask]
        m = a.mean(axis=0)
        a, b = a - m, b - m
        self.N = a.shape[0]
        if a.shape[1] < a.shape[0]:
            v, U = eigh(a.T @ a)
            self.project = U.T @ a.T
            self.cross = b @ U
        else:
            v, U = eigh(a @ a.T)
            self.project = U.T
            self.cross = (b @ a.T) @ U
        self.v = np.maximum(v, 0)

    def path(self, y, fracs):
        mean = float(np.mean(y))
        proj = self.project @ (y - mean)
        denom = self.v[:, None] + self.N * np.asarray(fracs)[None, :]
        return (mean + self.cross @ (proj[:, None] / denom)).T   # len(fracs) x len(b)


def tune_predict_ridge(levels, lf, feature_of, grid=GRID_FRACTIONS, want_oof=False):
    """levels: list of (a_idx, b_idx) index arrays; last entry is the outer (train,test).
    lf(a,b) -> (ya, yb) label arrays (possibly with NaN for missing).
    feature_of(li) -> (Xa, Xb) feature matrices for level li (rows aligned with a,b of that level).
    """
    items, loss, count = [], np.zeros(len(grid)), 0
    for li, (a, b) in enumerate(levels[:-1]):
        ya, yb = lf(a, b)
        ma, mb = np.isfinite(ya), np.isfinite(yb)
        if ma.sum() < 3 or not mb.any():
            raise ValueError('Insufficient observed labels in inner split')
        Xa, Xb = feature_of(li)
        path = DualRidgePath(Xa, Xb, ma)
        P = path.path(ya[ma], grid)
        loss += np.sum((P[:, mb] - yb[mb]) ** 2, axis=1)
        count += int(mb.sum())
        items.append((P, b))
    j = int(np.argmin(loss))
    frac = float(grid[j])
    a, b = levels[-1]
    ya, yb = lf(a, b)
    ma = np.isfinite(ya)
    Xa, Xb = feature_of(len(levels) - 1)
    path = DualRidgePath(Xa, Xb, ma)
    pred = path.path(ya[ma], [frac])[0]
    result = dict(pred=pred, ytr=ya, yev=yb, frac=frac, inner_mse=float(loss[j] / max(count, 1)))
    if want_oof:
        index = {int(row): i for i, row in enumerate(a)}
        oof = np.full(len(a), np.nan)
        for P, rows in items:
            oof[[index[int(r)] for r in rows]] = P[j]
        result['oof'] = oof
    return result


# ------------------------------------------------------------ stacking --

def nnls_intercept_stack(y, f1, f2):
    """Non-negative-weight linear stack of two OOF prediction vectors with an intercept
    (documented as step6_common._nnls_intercept). Returns (w1, w2, b0, fitted_fn)."""
    from scipy.optimize import nnls
    m = np.isfinite(y) & np.isfinite(f1) & np.isfinite(f2)
    yc, f1c, f2c = y[m], f1[m], f2[m]
    ybar, m1, m2 = yc.mean(), f1c.mean(), f2c.mean()
    A = np.column_stack([f1c - m1, f2c - m2])
    w, _ = nnls(A, yc - ybar)
    w1, w2 = w
    b0 = ybar - w1 * m1 - w2 * m2

    def apply(p1, p2):
        return b0 + w1 * p1 + w2 * p2
    return w1, w2, b0, apply


# ------------------------------------------------------------- metrics --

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


def bootstrap_ci(values, stat_fn, B=10000, seed=0, alpha=0.05):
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


# ---------------------------------------------------------- partitions --

def random_folds(n, k=5, seed=20261129):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    folds = np.array_split(order, k)
    out = []
    for i in range(k):
        test = np.sort(folds[i])
        train = np.sort(np.concatenate([folds[j] for j in range(k) if j != i]))
        out.append((train, test))
    return out


def inner_folds(train_idx, k=5, seed=20261129, fold_offset=0):
    rng = np.random.default_rng(seed + 1000 * (fold_offset + 1))
    order = rng.permutation(len(train_idx))
    sub = np.array_split(order, k)
    out = []
    for i in range(k):
        te = np.sort(train_idx[sub[i]])
        tr = np.sort(np.concatenate([train_idx[sub[j]] for j in range(k) if j != i]))
        out.append((tr, te))
    return out


def genetic_folds(K, k=5, seed=20261129, n_clusters=25):
    """Ward-linkage kinship-cluster folds: cluster lines by genomic distance, then
    greedily bin-pack whole clusters into k roughly-balanced folds (documented as
    'genetic (Ward-cluster) folds' in the protocol; the exact clustering recipe of the
    original partition builder is not among the files named as reference for
    so this is a direct, clearly-specified reconstruction -- see deviations).
    """
    n = K.shape[0]
    d = 1.0 - K / np.sqrt(np.outer(np.diag(K), np.diag(K)))
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0.0)
    d[d < 0] = 0.0
    from scipy.spatial.distance import squareform
    Z = linkage(squareform(d, checks=False), method='average')
    nc = min(n_clusters, n // 2)
    labels = fcluster(Z, t=nc, criterion='maxclust')
    clusters = {}
    for i, lab in enumerate(labels):
        clusters.setdefault(lab, []).append(i)
    cluster_list = list(clusters.values())
    rng = np.random.default_rng(seed + 7)
    order = rng.permutation(len(cluster_list))
    fold_members = [[] for _ in range(k)]
    fold_sizes = np.zeros(k, int)
    for oi in order:
        c = cluster_list[oi]
        j = int(np.argmin(fold_sizes))
        fold_members[j].extend(c)
        fold_sizes[j] += len(c)
    out = []
    for i in range(k):
        test = np.sort(np.asarray(fold_members[i], int))
        train = np.sort(np.concatenate([np.asarray(fold_members[j], int) for j in range(k) if j != i]))
        out.append((train, test))
    return out


# ---------------------------------------------------- feature selection --

def feature_state(X, kind='tmm_log2'):
    """Verbatim from atlas_biology.feature_state (tmm_log2 branch): z-score standardise,
    keep a feature only if it has training-fold variance and is 'expressed'
    (value > 1 in the log2(x+1) scale) in at least half the training rows.
    """
    x = np.asarray(X, float)
    mean, sd = x.mean(0), x.std(0)
    return dict(mean=mean, scale=np.where(sd > 1e-6, sd, 1), keep=(sd > 1e-6) & ((x > 1).mean(0) >= .5))


def feature_matrix(X, rows, st, cols):
    x = np.asarray(X[np.ix_(rows, cols)], float)
    mu, sd = st['mean'][cols], st['scale'][cols]
    x = np.where(np.isfinite(x), x, mu)
    return (x - mu) / sd
