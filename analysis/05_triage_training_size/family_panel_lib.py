"""family_panel_lib.py -- core statistical functions for Track P (light model panel +
inner-vs-outer optimism), three species (CUBIC leaf / Rice210 maize+rice; HZAU rice; IPK canola).

LIN (G=GBLUP, T=ridge-on-atlas-grid, GT=NNLS stack) is a faithful reimplementation of the
documented atlas methodology, following the precedent of ipk_lib.py (same
algebra: REML-eigendecomposition GBLUP, eigendecomposition dual-ridge path, NNLS-intercept
stacking) -- not a literal re-execution of the locked atlas/cv_core dependency chain,
which has intrusive process-level side effects (hard memory caps, forced single-BLAS-thread,
priority throttling) unsuited to a from-scratch parallel grid search. See deviations.json.

New families (ENET, KRR) run on the native standardised feature matrix as specified.
RF and GBM are, additionally, run on the top-q PCA scores of the standardised feature matrix
(q = min(200, n_train-10)): literal raw-feature fits were benchmarked infeasible (two 500-tree
RF fits at CUBIC-leaf SNP scale, p=90256, n_jobs=-1 on 20 cores, max_features in {0.1, 0.33},
together used 3403 CPU-s over 292s wall (105.05s and 186.28s respectively); apportioning that
combined CPU time by each fit's wall-time share gives roughly 1.2e3-2.2e3 CPU-s per single fit --
the two fits were not profiled separately. Required grid x inner-fold x target x outer-fold
count would need on the order of 1e4 CPU-core-hours per dataset-layer at this per-fit cost.
PCA-reduction is applied uniformly across all four datasets for cross-species comparability
(the stated purpose of this analysis), reusing the same Gram-trick PCA already specified for MLP.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import nnls

# ---------------------------------------------------------------- genomics --

def grm(G):
    """VanRaden method-1 additive genomic relationship matrix. G: n x m, coded 0/1/2 (nan allowed -> mean-imputed)."""
    G = np.asarray(G, float)
    col_mean = np.nanmean(G, axis=0)
    inds = np.where(np.isnan(G))
    if len(inds[0]):
        G = G.copy()
        G[inds] = np.take(col_mean, inds[1])
    p = col_mean / 2.0
    p = np.clip(p, 1e-6, 1 - 1e-6)
    Z = G - 2 * p
    denom = 2.0 * np.sum(p * (1 - p))
    K = (Z @ Z.T) / denom
    return K


# ------------------------------------------------------------- REML GBLUP --

class REMLEigen:
    """Shared eigendecomposition of a training K submatrix for fast per-trait REML
    (EMMA-style restricted ML with an intercept-only fixed effect)."""

    def __init__(self, K_train, grid=None):
        K_train = np.asarray(K_train, float)
        n = K_train.shape[0]
        d, U = eigh(K_train)
        d = np.clip(d, 0, None)
        self.n = n
        self.d = d
        self.U = U
        self.it = U.sum(axis=0)
        if grid is None:
            grid = np.concatenate([[0.0], np.logspace(-4, 4, 161)])
        self.grid = grid

    def fit_many(self, Y_train):
        U, d, it, grid = self.U, self.d, self.it, self.grid
        Yt = U.T @ Y_train
        n, k = Yt.shape
        best_nll = np.full(k, np.inf)
        best_delta = np.zeros(k)
        for delta in grid:
            w = 1.0 / (d + delta + 1e-12)
            wit2 = float(np.sum(w * it * it))
            beta0 = (w * it) @ Yt / wit2
            resid = Yt - np.outer(it, beta0)
            wrss = np.sum((w[:, None]) * resid * resid, axis=0)
            sigma2 = wrss / max(n - 1, 1)
            sigma2 = np.maximum(sigma2, 1e-12)
            nll = 0.5 * (np.sum(np.log(d + delta + 1e-12)) + (n - 1) * np.log(sigma2) + np.log(wit2))
            better = nll < best_nll
            best_nll[better] = nll[better]
            best_delta[better] = delta
        w = 1.0 / (d[:, None] + best_delta[None, :] + 1e-12)
        wit2 = np.sum(w * it[:, None] * it[:, None], axis=0)
        beta0 = np.sum(w * it[:, None] * Yt, axis=0) / wit2
        resid = Yt - it[:, None] * beta0[None, :]
        wrss = np.sum(w * resid * resid, axis=0)
        sigma_g2 = np.maximum(wrss / max(n - 1, 1), 1e-12)
        alpha = U @ (w * resid)
        return dict(delta=best_delta, sigma_g2=sigma_g2, beta0=beta0, alpha=alpha)


def gblup_predict(K_cross, alpha, beta0):
    return beta0[None, :] + K_cross @ alpha


def gblup_heritability(delta):
    return 1.0 / (1.0 + delta)


def gblup_fit_predict_inner_and_outer(K, y, levels):
    """GBLUP (G arm) over `levels` = [(inner_a,inner_b), ..., (outer_train,outer_test)].
    Returns dict(pred=outer test pred, oof=inner OOF vector aligned to outer_train, inner_mse)."""
    oof = np.full(len(levels[-1][0]), np.nan)
    pos = {int(r): i for i, r in enumerate(levels[-1][0])}
    sse, cnt = 0.0, 0
    for a, b in levels[:-1]:
        ma = np.isfinite(y[a])
        a_obs = a[ma]
        if len(a_obs) < 3:
            continue
        reml = REMLEigen(K[np.ix_(a_obs, a_obs)])
        fit = reml.fit_many(y[a_obs][:, None])
        pred = gblup_predict(K[np.ix_(b, a_obs)], fit['alpha'], fit['beta0'])[:, 0]
        mb = np.isfinite(y[b])
        sse += float(np.sum((pred[mb] - y[b][mb]) ** 2))
        cnt += int(mb.sum())
        oof[[pos[int(r)] for r in b]] = pred
    a, b = levels[-1]
    ma = np.isfinite(y[a])
    a_obs = a[ma]
    reml = REMLEigen(K[np.ix_(a_obs, a_obs)])
    fit = reml.fit_many(y[a_obs][:, None])
    pred_test = gblup_predict(K[np.ix_(b, a_obs)], fit['alpha'], fit['beta0'])[:, 0]
    h2 = float(gblup_heritability(fit['delta'][0]))
    return dict(pred=pred_test, oof=oof, inner_mse=float(sse / max(cnt, 1)), h2=h2, grid_point=None)


# ---------------------------------------------------------- ridge / KRR path --

class DualRidgePath:
    """Centred, trace-normalised dual ridge regression path: one eigendecomposition gives the
    ridge solution for an entire grid of regularisation fractions at once."""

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
        return (mean + self.cross @ (proj[:, None] / denom)).T


def tune_predict_ridge(levels, lf, feature_of, grid, want_oof=True):
    """levels: [(a,b), ...] last = (outer_train, outer_test). lf(a,b)->(ya,yb). feature_of(li)->(Xa,Xb)."""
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
    result = dict(pred=pred, frac=frac, inner_mse=float(loss[j] / max(count, 1)))
    if want_oof:
        index = {int(row): i for i, row in enumerate(a)}
        oof = np.full(len(a), np.nan)
        for P, rows in items:
            oof[[index[int(r)] for r in rows]] = P[j]
        result['oof'] = oof
    return result


# ------------------------------------------------------------ stacking --

def nnls_intercept_stack(y, preds_oof, intercept=True):
    """preds_oof: list of OOF prediction vectors (same length as y). Non-negative-weight linear
    stack with (optionally) an intercept. Returns (weights, b0, fitted_fn)."""
    preds_oof = [np.asarray(p, float) for p in preds_oof]
    m = np.isfinite(y)
    for p in preds_oof:
        m &= np.isfinite(p)
    yc = y[m]
    Fc = np.column_stack([p[m] for p in preds_oof])
    if intercept:
        ybar = yc.mean()
        means = Fc.mean(axis=0)
        A = Fc - means[None, :]
        w, _ = nnls(A, yc - ybar)
        b0 = ybar - float(np.dot(w, means))
    else:
        w, _ = nnls(Fc, yc)
        b0 = 0.0

    def apply(preds_list):
        P = np.column_stack([np.asarray(p, float) for p in preds_list])
        return b0 + P @ w

    return w, b0, apply


# ----------------------------------------------------------- PCA (Gram trick) --

def pca_fit(Xtr_std, qmax=256):
    """Xtr_std: n x p already-standardised training features. Returns (S_tr (n x q), U, d, project_fn)."""
    G = Xtr_std @ Xtr_std.T
    d, U = np.linalg.eigh(0.5 * (G + G.T))
    o = np.argsort(d)[::-1][:qmax]
    d, U = np.clip(d[o], 1e-12, None), U[:, o]
    s = np.sqrt(d)
    S_tr = U * s[None, :]
    return S_tr, U, s, d


def pca_project(Xev_std, Xtr_std, U, s):
    return (Xev_std @ Xtr_std.T) @ U / s[None, :]


def pca_scaled(S_tr, S_ev_list, d, q):
    c = np.sqrt(np.mean(d[:q]) / len(S_tr))
    return S_tr[:, :q] / c, [S[:, :q] / c for S in S_ev_list]


# ----------------------------------------------------------- feature prep --

SD_FLOOR = 1e-3   # BUG A FIX (see deviations.json): absolute training-fold SD floor below which a
                   # column is dropped entirely, not merely kept-with-tiny-scale. The previous floor
                   # (1e-8) let columns with real-but-tiny training SD (e.g. near-constant genes with
                   # a few outlier individuals) through: dividing held-out rows by that tiny SD produced
                   # |z| up to ~1e8 on CUBIC_leaf's T layer, dominating every non-LIN family's fit and a
                   # ridge-based LIN-T fit on the same standardized features. 1e-3 was chosen because it
                   # was the exact value independently verified against raw CUBIC_leaf.npz (SD-floor-only
                   # ridge regression recovers the expected positive-R2 regime; see deviations D1b).


def feature_state(X, min_frac_variance=True, sd_floor=SD_FLOOR):
    """Z-score standardisation state from TRAINING rows only. Keeps columns with training-fold SD
    strictly above `sd_floor`; others are dropped entirely from every downstream feature matrix
    (feature_matrix() only emits columns in np.flatnonzero(keep))."""
    x = np.asarray(X, float)
    mean = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0)
    keep = sd > sd_floor
    return dict(mean=mean, scale=np.where(keep, sd, 1.0), keep=keep)


def standardize(Xa, Xb):
    """Z-score standardise Xa/Xb (fit on Xa only), MEAN-IMPUTING any non-finite entries in both
    (missing genotype calls, etc.) before returning -- the single path every family must use,
    since several real datasets (e.g. HZAU raw SNP dosage) carry missing values."""
    st = feature_state(Xa)
    Xa_s, cols = feature_matrix(Xa, np.arange(Xa.shape[0]), st)
    Xb_s, _ = feature_matrix(Xb, np.arange(Xb.shape[0]), st, cols)
    return Xa_s, Xb_s


def feature_matrix(X, rows, st, cols=None):
    if cols is None:
        cols = np.flatnonzero(st['keep'])
        if len(cols) == 0:
            cols = np.arange(X.shape[1])
    x = np.asarray(X[np.ix_(rows, cols)], float)
    mu, sd = st['mean'][cols], st['scale'][cols]
    x = np.where(np.isfinite(x), x, mu)
    return (x - mu) / sd, cols


def block_energy(X):
    mean = X.mean(axis=0)
    c = X - mean
    return float(np.mean(np.sum(c * c, axis=1)))


def make_gt_feature_of(G, T):
    """Returns feature_of(a, b) -> concatenated [G_std | T_std_rescaled] with each standardised
    block (fit on `a`=training rows of this level) scaled to equal total (per-row) variance before
    concatenation. Non-LIN-family GT layer, per protocol."""

    def feature_of(a, b):
        stG = feature_state(G[a])
        Xa_g, colsG = feature_matrix(G, a, stG)
        Xb_g, _ = feature_matrix(G, b, stG, colsG)
        stT = feature_state(T[a])
        Xa_t, colsT = feature_matrix(T, a, stT)
        Xb_t, _ = feature_matrix(T, b, stT, colsT)
        eg = block_energy(Xa_g)
        et = block_energy(Xa_t)
        eg = eg if eg > 1e-12 else 1.0
        et = et if et > 1e-12 else 1.0
        sg, st_ = 1.0 / np.sqrt(eg), 1.0 / np.sqrt(et)
        Xa = np.concatenate([Xa_g * sg, Xa_t * st_], axis=1)
        Xb = np.concatenate([Xb_g * sg, Xb_t * st_], axis=1)
        return Xa, Xb

    return feature_of


# ----------------------------------------------------------------- metrics --

def r2_score(y_true, y_pred):
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() < 3:
        return np.nan
    yt, yp = y_true[m], y_pred[m]
    ss_tot = np.sum((yt - yt.mean()) ** 2)
    if ss_tot < 1e-12:
        return np.nan
    return float(1 - np.sum((yt - yp) ** 2) / ss_tot)


def mse_score(y_true, y_pred):
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() < 1:
        return np.nan
    return float(np.mean((y_true[m] - y_pred[m]) ** 2))


# ----------------------------------------------------------------- folds --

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


def inner_folds(train_idx, k=5, seed=20261130, fold_offset=0):
    train_idx = np.asarray(train_idx)
    rng = np.random.default_rng([seed, int(fold_offset) + 1])
    order = rng.permutation(len(train_idx))
    sub = np.array_split(order, k)
    out = []
    for i in range(k):
        te = np.sort(train_idx[sub[i]])
        tr = np.sort(np.concatenate([train_idx[sub[j]] for j in range(k) if j != i]))
        out.append((tr, te))
    return out


# ----------------------------------------------------------------- bootstrap --

def paired_bootstrap_ci(values, B=2000, seed=20261130, alpha=0.05):
    """values: 1-D array (e.g. per-line or per-target statistic). Returns (point, lo, hi)."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return np.nan, np.nan, np.nan
    point = float(np.median(values))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    boots = np.median(values[idx], axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)
