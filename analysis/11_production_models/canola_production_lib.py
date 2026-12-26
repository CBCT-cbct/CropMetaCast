"""canola_production_lib.py -- core statistical functions for canola production models.

Reimplements (same algorithms as, not a literal import of) the inherited atlas methodology
from ipk_lib.py (IPK canola) and family_panel_lib.py (three-species panel):
VanRaden GRM, EMMA-style spectral REML GBLUP, centred/trace-normalised dual-ridge path,
NNLS-intercept G+T stacking, random/inner/genetic(Ward-cluster) folds. Those modules live
under other analyses' output directories (read-only reference, not a code
dependency) -- see deviations.json item 'code_reuse'.

New additions (per protocol_production_rice_canola_models_v1.md):
  ENET  -- elastic net on concatenated standardised G+T (previously used grid: l1_ratio=0.5,
           6 log-spaced alphas from the all-zero alpha down to 1e-3x it).
  WK    -- weighted-kernel GBLUP: K = w*K_G + (1-w)*K_T, w in {0,.1,.25,.5,.75,.9,1}. Both
           K_G and K_T are GLOBAL (all-line) kernels -- K_G is the standard GRM; K_T is a
           linear kernel on a global z-score standardisation of T (mean/sd/keep-mask from
           ALL lines), built the same way GRM is global, so both kernel inputs to WK follow
           one consistent 'kernel method' convention. This is a specified engineering choice
           for a family the protocol names only by formula; documented in deviations.json.
  BLEND -- convex blend of the inner-best G-ONLY family's prediction and inner-best T-ONLY
           family's prediction, weight in {0,.25,.5,.75,1}. Under the 'Always' candidate set
           (no non-linear families included yet -- panel analysis pending) the only G-only
           family is LIN-G and the only T-only family is LIN-T, so this reduces to blending
           those two; the code is written to generalise if more G-only/T-only candidates are
           added later.
  LIN-GT -- unchanged 'atlas' definition: NNLS-intercept stack of LIN-G's and LIN-T's pooled
           inner-OOF predictions, applied to their outer-test predictions (exactly ipk_run.py
           _one_target's gt_pred construction).

Model selection: per target, every family's hyperparameter(s) and the choice AMONG families
are both read off ONE inner 5-fold CV pass (summed squared error over the inner test folds).
No nested-nested CV. This matches the architecture already used in family_panel_models.py.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import nnls
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

WK_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
BLEND_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
ENET_L1_RATIO = 0.5
ENET_N_ALPHA = 6

# ============================================================ genomics / kernels ==


def grm(G):
    """VanRaden method-1 additive genomic relationship matrix. G: n x m, coded 0/1/2 (NaN -> mean-imputed)."""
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
    return (Z @ Z.T) / denom


def linear_kernel_global(X, min_sd=1e-8):
    """Global (all-lines) z-score standardised linear kernel: K = Z Z' / p_kept. Used only for
    WK's T-side kernel; ridge/ENET's T treatment is unchanged (per-fold standardisation)."""
    X = np.asarray(X, float)
    mean = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    keep = sd > min_sd
    Xk = X[:, keep]
    mu, sc = mean[keep], sd[keep]
    Z = (np.where(np.isfinite(Xk), Xk, mu) - mu) / sc
    p = Z.shape[1]
    K = (Z @ Z.T) / p
    return K, dict(keep=keep, mean=mean, scale=sd, n_kept=int(p))


# ============================================================ REML GBLUP (shared) ==


class REMLEigen:
    """Shared eigendecomposition of a training K submatrix for fast per-trait REML
    (EMMA-style restricted ML, intercept-only fixed effect)."""

    def __init__(self, K_train, grid=None):
        K_train = np.asarray(K_train, float)
        d, U = eigh(K_train)
        d = np.clip(d, 0, None)
        self.n = K_train.shape[0]
        self.d = d
        self.U = U
        self.it = U.sum(axis=0)
        self.grid = grid if grid is not None else np.concatenate([[0.0], np.logspace(-4, 4, 161)])

    def fit_many(self, Y_train):
        """Y_train: n x k, must have NO missing values (caller passes only fully-observed rows)."""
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
            sigma2 = np.maximum(wrss / max(n - 1, 1), 1e-12)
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


def lin_g_fit(K, y, levels):
    """GBLUP on a fixed global kernel K. levels = [(a,b), ...], last = (outer_train, outer_test)."""
    train_full = levels[-1][0]
    oof = np.full(len(train_full), np.nan)
    pos = {int(r): i for i, r in enumerate(train_full)}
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
    return dict(pred=pred_test, oof=oof, inner_mse=float(sse / max(cnt, 1)), h2=h2,
                alpha=fit['alpha'], beta0=float(fit['beta0'][0]), train_rows=a_obs)


def wk_fit(K_G, K_T, y, levels, grid=WK_GRID):
    """Weighted-kernel GBLUP: K(w) = w*K_G + (1-w)*K_T, w chosen by inner CV (same criterion)."""
    train_full = levels[-1][0]
    n_g = len(grid)
    oof_all = np.full((n_g, len(train_full)), np.nan)
    pos = {int(r): i for i, r in enumerate(train_full)}
    sse = np.zeros(n_g)
    cnt = 0
    for a, b in levels[:-1]:
        ma = np.isfinite(y[a])
        a_obs = a[ma]
        if len(a_obs) < 3:
            continue
        mb = np.isfinite(y[b])
        for gi, w in enumerate(grid):
            K = w * K_G + (1 - w) * K_T
            reml = REMLEigen(K[np.ix_(a_obs, a_obs)])
            fit = reml.fit_many(y[a_obs][:, None])
            pred = gblup_predict(K[np.ix_(b, a_obs)], fit['alpha'], fit['beta0'])[:, 0]
            sse[gi] += float(np.sum((pred[mb] - y[b][mb]) ** 2))
            oof_all[gi, [pos[int(r)] for r in b]] = pred
        cnt += int(mb.sum())
    j = int(np.argmin(sse))
    w = grid[j]
    a, b = levels[-1]
    ma = np.isfinite(y[a])
    a_obs = a[ma]
    K = w * K_G + (1 - w) * K_T
    reml = REMLEigen(K[np.ix_(a_obs, a_obs)])
    fit = reml.fit_many(y[a_obs][:, None])
    pred_test = gblup_predict(K[np.ix_(b, a_obs)], fit['alpha'], fit['beta0'])[:, 0]
    return dict(pred=pred_test, oof=oof_all[j], inner_mse=float(sse[j] / max(cnt, 1)), w=float(w),
                alpha=fit['alpha'], beta0=float(fit['beta0'][0]), train_rows=a_obs)


# ============================================================ ridge (T arm) ==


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


RIDGE_GRID_FRACTIONS = np.logspace(-3, 3, 41)


def feature_state(X, min_sd=1e-8):
    x = np.asarray(X, float)
    mean = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0)
    keep = sd > min_sd
    return dict(mean=mean, scale=np.where(keep, sd, 1.0), keep=keep)


def feature_matrix(X, rows, st, cols=None):
    if cols is None:
        cols = np.flatnonzero(st['keep'])
        if len(cols) == 0:
            cols = np.arange(X.shape[1])
    x = np.asarray(X[np.ix_(rows, cols)], float)
    mu, sd = st['mean'][cols], st['scale'][cols]
    x = np.where(np.isfinite(x), x, mu)
    return (x - mu) / sd, cols


def lin_t_fit(T, y, levels, grid=RIDGE_GRID_FRACTIONS):
    """Ridge on per-fold-standardised T features (expressed & variable columns kept)."""
    items, loss, count = [], np.zeros(len(grid)), 0
    for a, b in levels[:-1]:
        ya, yb = y[a], y[b]
        ma, mb = np.isfinite(ya), np.isfinite(yb)
        if ma.sum() < 3 or not mb.any():
            continue
        st = feature_state(T[a])
        Xa, cols = feature_matrix(T, a, st)
        Xb, _ = feature_matrix(T, b, st, cols)
        path = DualRidgePath(Xa, Xb, ma)
        P = path.path(ya[ma], grid)
        loss += np.sum((P[:, mb] - yb[mb]) ** 2, axis=1)
        count += int(mb.sum())
        items.append((P, b))
    j = int(np.argmin(loss))
    frac = float(grid[j])
    a, b = levels[-1]
    ya = y[a]
    ma = np.isfinite(ya)
    st = feature_state(T[a])
    Xa, cols = feature_matrix(T, a, st)
    Xb, _ = feature_matrix(T, b, st, cols)
    path = DualRidgePath(Xa, Xb, ma)
    pred = path.path(ya[ma], [frac])[0]
    index = {int(row): i for i, row in enumerate(a)}
    oof = np.full(len(a), np.nan)
    for P, rows in items:
        oof[[index[int(r)] for r in rows]] = P[j]
    return dict(pred=pred, oof=oof, inner_mse=float(loss[j] / max(count, 1)), frac=frac,
                feature_cols=cols, train_rows=a)


# ============================================================ GT combinations ==


def lin_gt_fit(oof_g, pred_g, oof_t, pred_t, y, train_idx):
    """Inherited 'atlas' GT arm: NNLS-intercept stack of G's and T's pooled inner-OOF
    predictions (fit once on the pooled inner-OOF set, as ipk_run.py does), applied to the
    G/T outer-test predictions. inner_mse is scored on the SAME pooled set used to fit the
    2-3 stack parameters (w1, w2, intercept) -- a mild, documented asymmetry versus the
    genuinely held-out inner_mse of the grid-tuned families; see deviations.json."""
    yt = y[train_idx]
    m = np.isfinite(yt) & np.isfinite(oof_g) & np.isfinite(oof_t)
    yc, f1c, f2c = yt[m], oof_g[m], oof_t[m]
    ybar, m1, m2 = yc.mean(), f1c.mean(), f2c.mean()
    A = np.column_stack([f1c - m1, f2c - m2])
    w, _ = nnls(A, yc - ybar)
    w1, w2 = float(w[0]), float(w[1])
    b0 = float(ybar - w1 * m1 - w2 * m2)
    fitted_oof = b0 + w1 * oof_g + w2 * oof_t
    e = fitted_oof[m] - yc
    inner_mse = float(np.sum(e * e) / max(int(m.sum()), 1))
    pred_test = b0 + w1 * pred_g + w2 * pred_t
    return dict(pred=pred_test, oof=fitted_oof, inner_mse=inner_mse, w1=w1, w2=w2, b0=b0)


def blend_fit(oof_g, pred_g, oof_t, pred_t, y, train_idx, grid=BLEND_GRID):
    """Convex blend of the (currently: LIN-G, LIN-T) best G-only / T-only predictions, weight
    chosen on the same pooled inner-OOF criterion as the grid-tuned families."""
    yt = y[train_idx]
    m = np.isfinite(yt) & np.isfinite(oof_g) & np.isfinite(oof_t)
    sse = []
    for w in grid:
        e = (w * oof_g + (1 - w) * oof_t)[m] - yt[m]
        sse.append(float(np.sum(e * e)))
    j = int(np.argmin(sse))
    w = grid[j]
    pred_test = w * pred_g + (1 - w) * pred_t
    oof = w * oof_g + (1 - w) * oof_t
    return dict(pred=pred_test, oof=oof, inner_mse=float(sse[j] / max(int(m.sum()), 1)), w=float(w))


# ============================================================ ENET (G+T concatenated) ==


def block_energy(X):
    c = X - X.mean(axis=0)
    return float(np.mean(np.sum(c * c, axis=1)))


def gt_concat_feature_of(G, T, a, b):
    """Per-fold standardised G and T blocks, each rescaled to equal total training variance,
    then concatenated. Same recipe as family_panel_lib.make_gt_feature_of (non-LIN families' GT
    layer)."""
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


def _enet_path_fit(Xobs, yobs, grid_desc, l1_ratio, max_iter=600, tol=1e-2):
    from sklearn.linear_model import ElasticNet
    models = []
    coef = None
    for al in grid_desc:
        m = ElasticNet(alpha=float(al), l1_ratio=l1_ratio, max_iter=max_iter, tol=tol, warm_start=True)
        if coef is not None:
            m.coef_ = coef.copy()
            m.intercept_ = 0.0
        m.fit(Xobs, yobs)
        coef = m.coef_
        models.append(m)
    return models


def enet_fit(G, T, y, levels, n_alpha=ENET_N_ALPHA, l1_ratio=ENET_L1_RATIO):
    a, b = levels[-1]
    ya, yb = y[a], y[b]
    ma = np.isfinite(ya)
    Xa_full, Xb_full = gt_concat_feature_of(G, T, a, b)
    Xa_obs = Xa_full[ma]
    yobs = ya[ma] - ya[ma].mean()
    alpha_max = np.max(np.abs(Xa_obs.T @ yobs)) / (max(len(yobs), 1) * l1_ratio)
    alpha_max = max(alpha_max, 1e-8)
    grid = np.geomspace(alpha_max, alpha_max * 1e-3, n_alpha)
    loss, count = np.zeros(n_alpha), 0
    items = []
    for ai, bi in levels[:-1]:
        yai, ybi = y[ai], y[bi]
        mai, mbi = np.isfinite(yai), np.isfinite(ybi)
        if mai.sum() < 3 or not mbi.any():
            continue
        Xai, Xbi = gt_concat_feature_of(G, T, ai, bi)
        models = _enet_path_fit(Xai[mai], yai[mai], grid, l1_ratio)
        preds = np.vstack([m.predict(Xbi) for m in models])
        loss += np.sum((preds[:, mbi] - ybi[mbi]) ** 2, axis=1)
        count += int(mbi.sum())
        items.append((preds, bi))
    j = int(np.argmin(loss))
    best_alpha = float(grid[j])
    final_models = _enet_path_fit(Xa_obs, ya[ma], grid, l1_ratio)
    pred_test = final_models[j].predict(Xb_full)
    oof = np.full(len(a), np.nan)
    index = {int(r): i for i, r in enumerate(a)}
    for preds, bi in items:
        oof[[index[int(r)] for r in bi]] = preds[j]
    return dict(pred=pred_test, oof=oof, inner_mse=float(loss[j] / max(count, 1)), alpha=best_alpha,
                model=final_models[j])


# ============================================================ per-target driver ==

FAMILIES = ('LIN-G', 'LIN-T', 'LIN-GT', 'ENET', 'WK', 'BLEND')


ENET_WIDE_THRESHOLD = 60000  # G_cols + T_cols above this -> PCA-reduce ENET (see enet_fit_pca)
ENET_PCA_Q = 300


def fit_target(y, G, T, K_G, K_T_global, levels, enet_pca_q_max=None, include_krr=False):
    """Fit all candidate families for one target over one outer-split's levels. Returns
    (results dict keyed by family name, name of the selected family). enet_pca_q_max: None ->
    auto (PCA-reduce only if G_cols+T_cols > ENET_WIDE_THRESHOLD); 0 -> never; >0 -> always
    PCA-reduce to that many PCs per block. include_krr: adds the previously admitted RBF
    KRR (G layer only) as a 7th candidate -- only for units where the panel admitted it (IPK
    canola G); False everywhere else (default), including RIPR."""
    results = {}
    g = lin_g_fit(K_G, y, levels)
    results['LIN-G'] = g
    t = lin_t_fit(T, y, levels)
    results['LIN-T'] = t
    train_idx = levels[-1][0]
    results['LIN-GT'] = lin_gt_fit(g['oof'], g['pred'], t['oof'], t['pred'], y, train_idx)
    use_pca = (enet_pca_q_max != 0) and (enet_pca_q_max or (G.shape[1] + T.shape[1] > ENET_WIDE_THRESHOLD))
    if use_pca:
        results['ENET'] = enet_fit_pca(G, T, y, levels, q_max=(enet_pca_q_max or ENET_PCA_Q))
    else:
        results['ENET'] = enet_fit(G, T, y, levels)
    results['WK'] = wk_fit(K_G, K_T_global, y, levels)
    results['BLEND'] = blend_fit(g['oof'], g['pred'], t['oof'], t['pred'], y, train_idx)
    if include_krr:
        results['KRR'] = krr_fit(G, y, levels)
    finite_mse = {k: (v['inner_mse'] if np.isfinite(v.get('inner_mse', np.nan)) else np.inf)
                  for k, v in results.items()}
    best_name = min(finite_mse, key=finite_mse.get)
    return results, best_name


# ============================================================ folds ==


def random_folds(n, k=5, seed=20261133):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    folds = np.array_split(order, k)
    out = []
    for i in range(k):
        test = np.sort(folds[i])
        train = np.sort(np.concatenate([folds[j] for j in range(k) if j != i]))
        out.append((train, test))
    return out


def inner_folds(train_idx, k=5, seed=20261133, fold_offset=0):
    train_idx = np.asarray(train_idx)
    rng = np.random.default_rng([int(seed), int(fold_offset) + 1])
    order = rng.permutation(len(train_idx))
    sub = np.array_split(order, k)
    out = []
    for i in range(k):
        te = np.sort(train_idx[sub[i]])
        tr = np.sort(np.concatenate([train_idx[sub[j]] for j in range(k) if j != i]))
        out.append((tr, te))
    return out


def genetic_folds(K, k=5, seed=20261133, n_clusters=25):
    """Ward-style (average-linkage) kinship-cluster folds: cluster lines by genomic distance,
    then greedily bin-pack whole clusters into k roughly-balanced folds."""
    n = K.shape[0]
    d = 1.0 - K / np.sqrt(np.outer(np.diag(K), np.diag(K)))
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0.0)
    d[d < 0] = 0.0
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
        cl = cluster_list[oi]
        j = int(np.argmin(fold_sizes))
        fold_members[j].extend(cl)
        fold_sizes[j] += len(cl)
    out = []
    for i in range(k):
        test = np.sort(np.asarray(fold_members[i], int))
        train = np.sort(np.concatenate([np.asarray(fold_members[j], int) for j in range(k) if j != i]))
        out.append((train, test))
    return out


# ============================================================ metrics / conformal ==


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


def bootstrap_r2_r_ci(y_true, y_pred, B=2000, seed=20261133, alpha=0.05):
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[m], y_pred[m]
    n = len(yt)
    if n < 5:
        return dict(R2=np.nan, R2_lo=np.nan, R2_hi=np.nan, r=np.nan, r_lo=np.nan, r_hi=np.nan, n=n)
    r2_pt, r_pt = pooled_r2_r(yt, yp)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    r2b = np.full(B, np.nan)
    rb = np.full(B, np.nan)
    for i in range(B):
        ytb, ypb = yt[idx[i]], yp[idx[i]]
        ss_tot = np.sum((ytb - ytb.mean()) ** 2)
        if ss_tot > 1e-12 and np.std(ytb) > 1e-12:
            r2b[i] = 1 - np.sum((ytb - ypb) ** 2) / ss_tot
            rb[i] = np.corrcoef(ytb, ypb)[0, 1]
    r2_lo, r2_hi = np.nanpercentile(r2b, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    r_lo, r_hi = np.nanpercentile(rb, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(R2=r2_pt, R2_lo=float(r2_lo), R2_hi=float(r2_hi), r=r_pt, r_lo=float(r_lo), r_hi=float(r_hi), n=n)


def finite_sample_quantile(residuals, level=0.9):
    values = np.asarray(residuals, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values) or not 0 < level < 1:
        raise ValueError("empty residual set or invalid level")
    rank = min(len(values), math.ceil((len(values) + 1) * level))
    return float(np.partition(values, rank - 1)[rank - 1])


def cv_plus_calibrate(pred, y_true, fold_labels, level=0.9):
    """CV+-style calibration pooled over however many outer folds are supplied (here: the 10
    folds of the 5-fold x2-repeat honest-accuracy CV, each excluded from its own quantile)."""
    pred = np.asarray(pred, float)
    y_true = np.asarray(y_true, float)
    fold_labels = np.asarray(fold_labels)
    m = np.isfinite(pred) & np.isfinite(y_true)
    pred, y_true, fold_labels = pred[m], y_true[m], fold_labels[m]
    residual = np.abs(y_true - pred)
    folds_u = sorted(np.unique(fold_labels).tolist())
    if len(folds_u) < 2:
        raise ValueError("CV+ calibration needs >=2 folds")
    covered = np.zeros(len(pred), bool)
    fold_reports = []
    for f in folds_u:
        testing = fold_labels == f
        radius = finite_sample_quantile(residual[~testing], level)
        covered[testing] = residual[testing] <= radius
        fold_reports.append(dict(fold=f, n_test=int(testing.sum()), n_calibration=int((~testing).sum()),
                                  q90=radius, coverage=float(covered[testing].mean())))
    q = finite_sample_quantile(residual, level)
    return dict(level=level, q90=q, n=int(len(pred)), coverage=float(covered.mean()), folds=fold_reports,
                calibration_coverage=float((residual <= q).mean()),
                method="pooled_outer_CV_plus_absolute_residual_order_statistic")


# ============================================================ ENET, PCA-reduced (wide data) ==
# For datasets where G+T concatenated width makes native-feature ENET infeasible (RIPR: G
# 353955 cols + T 116098 cols >> IPK's 12546+19479), reduce each block to its top q PCs before
# concatenating -- the SAME documented adaptation previously applied to RF/GBM at wide scale
# (family_panel_lib.py docstring: 'literal raw-feature fits were benchmarked infeasible ... PCA-reduction
# is applied uniformly ... reusing the same Gram-trick PCA already specified for MLP'). The panel
# did not PCA-reduce ENET (their widest layer, CUBIC leaf T, was only p=39756), but RIPR's width
# is a new, wider regime introduced here; this mirrors their own precedent rather than
# inventing a new one. See deviations.json.

def _pca_fit(Xtr_std, qmax=300):
    G = Xtr_std @ Xtr_std.T
    d, U = np.linalg.eigh(0.5 * (G + G.T))
    o = np.argsort(d)[::-1][:qmax]
    d, U = np.clip(d[o], 1e-12, None), U[:, o]
    s = np.sqrt(d)
    S_tr = U * s[None, :]
    return S_tr, U, s


def _pca_project(Xev_std, Xtr_std, U, s):
    return (Xev_std @ Xtr_std.T) @ U / s[None, :]


def gt_concat_feature_of_pca(G, T, a, b, q_max=300):
    """Like gt_concat_feature_of, but each of G/T is first reduced to its top q PCs (fit on
    fold-training rows) before the equal-variance concatenation. q = min(q_max, n_train-10)."""
    stG = feature_state(G[a])
    Xa_g, colsG = feature_matrix(G, a, stG)
    Xb_g, _ = feature_matrix(G, b, stG, colsG)
    stT = feature_state(T[a])
    Xa_t, colsT = feature_matrix(T, a, stT)
    Xb_t, _ = feature_matrix(T, b, stT, colsT)
    q = max(min(q_max, Xa_g.shape[0] - 10), 2)
    Sg_tr, Ug, sg_ = _pca_fit(Xa_g, qmax=q)
    Sg_ev = _pca_project(Xb_g, Xa_g, Ug, sg_)
    St_tr, Ut, st_s = _pca_fit(Xa_t, qmax=q)
    St_ev = _pca_project(Xb_t, Xa_t, Ut, st_s)
    eg = block_energy(Sg_tr)
    et = block_energy(St_tr)
    eg = eg if eg > 1e-12 else 1.0
    et = et if et > 1e-12 else 1.0
    sg, stt = 1.0 / np.sqrt(eg), 1.0 / np.sqrt(et)
    Xa = np.concatenate([Sg_tr * sg, St_tr * stt], axis=1)
    Xb = np.concatenate([Sg_ev * sg, St_ev * stt], axis=1)
    return Xa, Xb


def enet_fit_pca(G, T, y, levels, n_alpha=ENET_N_ALPHA, l1_ratio=ENET_L1_RATIO, q_max=300):
    a, b = levels[-1]
    ya, yb = y[a], y[b]
    ma = np.isfinite(ya)
    Xa_full, Xb_full = gt_concat_feature_of_pca(G, T, a, b, q_max)
    Xa_obs = Xa_full[ma]
    yobs = ya[ma] - ya[ma].mean()
    alpha_max = np.max(np.abs(Xa_obs.T @ yobs)) / (max(len(yobs), 1) * l1_ratio)
    alpha_max = max(alpha_max, 1e-8)
    grid = np.geomspace(alpha_max, alpha_max * 1e-3, n_alpha)
    loss, count = np.zeros(n_alpha), 0
    items = []
    for ai, bi in levels[:-1]:
        yai, ybi = y[ai], y[bi]
        mai, mbi = np.isfinite(yai), np.isfinite(ybi)
        if mai.sum() < 3 or not mbi.any():
            continue
        Xai, Xbi = gt_concat_feature_of_pca(G, T, ai, bi, q_max)
        models = _enet_path_fit(Xai[mai], yai[mai], grid, l1_ratio)
        preds = np.vstack([m.predict(Xbi) for m in models])
        loss += np.sum((preds[:, mbi] - ybi[mbi]) ** 2, axis=1)
        count += int(mbi.sum())
        items.append((preds, bi))
    j = int(np.argmin(loss))
    best_alpha = float(grid[j])
    final_models = _enet_path_fit(Xa_obs, ya[ma], grid, l1_ratio)
    pred_test = final_models[j].predict(Xb_full)
    oof = np.full(len(a), np.nan)
    index = {int(r): i for i, r in enumerate(a)}
    for preds, bi in items:
        oof[[index[int(r)] for r in bi]] = preds[j]
    return dict(pred=pred_test, oof=oof, inner_mse=float(loss[j] / max(count, 1)), alpha=best_alpha,
                model=final_models[j], q_max=q_max, pca_reduced=True)


# ============================================================ KRR (RBF, G layer only) ==
# Admitted by the panel (post-bugfix) for the G layer only, in specific units
# including IPK canola G (best-of-7 fraction 20.3%, median delta R2 vs linear -0.0038).
# Not admitted for RIPR (not evaluated by the panel) or for T/G+T layers anywhere.

KRR_GAMMA_MULTS = (0.5, 1.0, 2.0)
KRR_ALPHA_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
KRR_MIN_SD = 1e-3


def _rbf_kernel(Xa, Xb, gamma):
    """K(Xa, Xb) = exp(-gamma * ||x_i - x_j||^2), manual (no sklearn.metrics dependency)."""
    aa = np.sum(Xa * Xa, axis=1)[:, None]
    bb = np.sum(Xb * Xb, axis=1)[None, :]
    sq = aa + bb - 2.0 * (Xa @ Xb.T)
    sq = np.maximum(sq, 0.0)
    return np.exp(-gamma * sq)


def _krr_solve(Xtr_std, ytr_c, gamma, alpha):
    """Dual solution of kernel ridge: dual_coef = (K + alpha*I)^-1 @ y_centred."""
    K = _rbf_kernel(Xtr_std, Xtr_std, gamma)
    n = K.shape[0]
    dual_coef = np.linalg.solve(K + alpha * np.eye(n), ytr_c)
    return dual_coef


def krr_fit(G, y, levels, gamma_mults=KRR_GAMMA_MULTS, alpha_grid=KRR_ALPHA_GRID, min_sd=KRR_MIN_SD):
    """RBF kernel ridge on G only. Standardised with training-fold stats + a variance floor
    (drop columns with training SD <= min_sd, looser than the other families' 1e-8 floor, per
    the panel's admitted recipe). gamma grid = {0.5,1,2}/p (p = n kept columns), alpha
    grid as given; selected by the same pooled-inner-fold SSE criterion as the other families.
    y is centred on the training-fold mean before fitting and added back after predicting
    (sklearn KernelRidge has no intercept term)."""
    a, b = levels[-1]
    grid = [(gm, al) for gm in gamma_mults for al in alpha_grid]
    loss, count = np.zeros(len(grid)), 0
    items = []
    for ai, bi in levels[:-1]:
        yai, ybi = y[ai], y[bi]
        mai, mbi = np.isfinite(yai), np.isfinite(ybi)
        if mai.sum() < 3 or not mbi.any():
            continue
        st_i = feature_state(G[ai], min_sd=min_sd)
        Xai_full, cols_i = feature_matrix(G, ai, st_i)
        Xbi_full, _ = feature_matrix(G, bi, st_i, cols_i)
        Xai_obs = Xai_full[mai]
        p_i = max(len(cols_i), 1)
        ymean_i = float(yai[mai].mean())
        yc_i = yai[mai] - ymean_i
        preds = np.zeros((len(grid), len(bi)))
        for gi, (gm, al) in enumerate(grid):
            gamma = gm / p_i
            dual_coef = _krr_solve(Xai_obs, yc_i, gamma, al)
            Kcross = _rbf_kernel(Xbi_full, Xai_obs, gamma)
            preds[gi] = Kcross @ dual_coef + ymean_i
        loss += np.sum((preds[:, mbi] - ybi[mbi][None, :]) ** 2, axis=1)
        count += int(mbi.sum())
        items.append((preds, bi))
    j = int(np.argmin(loss))
    gamma_mult_sel, alpha_sel = grid[j]

    ya = y[a]
    ma = np.isfinite(ya)
    st = feature_state(G[a], min_sd=min_sd)
    Xa_full, cols = feature_matrix(G, a, st)
    Xb_full, _ = feature_matrix(G, b, st, cols)
    Xa_obs = Xa_full[ma]
    p = max(len(cols), 1)
    gamma_sel = gamma_mult_sel / p
    ymean = float(ya[ma].mean())
    yc = ya[ma] - ymean
    dual_coef_final = _krr_solve(Xa_obs, yc, gamma_sel, alpha_sel)
    Kcross_final = _rbf_kernel(Xb_full, Xa_obs, gamma_sel)
    pred_test = Kcross_final @ dual_coef_final + ymean

    oof = np.full(len(a), np.nan)
    index = {int(r): i for i, r in enumerate(a)}
    for preds, bi in items:
        oof[[index[int(r)] for r in bi]] = preds[j]

    return dict(pred=pred_test, oof=oof, inner_mse=float(loss[j] / max(count, 1)),
                gamma=float(gamma_sel), alpha=float(alpha_sel), gamma_mult=float(gamma_mult_sel),
                dual_coef=np.asarray(dual_coef_final, dtype=np.float64), mean_y=ymean,
                train_rows_used=np.asarray(a[ma], dtype=np.int64),
                feature_cols=np.asarray(cols, dtype=np.int64),
                feature_mean=np.asarray(st['mean'][cols], dtype=np.float64),
                feature_scale=np.asarray(st['scale'][cols], dtype=np.float64))


def krr_recompute_from_bundle(scalars, G_shared, eval_rows):
    """Disk-safe recompute: rebuilds the RBF cross-kernel from nothing but the bundle's own
    stored fields (dual_coef, train_rows_used, feature_cols/mean/scale, gamma, mean_y) + the
    shared G reference -- mirrors sklearn KernelRidge.predict()'s own K(X_new, X_fit) @ dual_coef_."""
    cols = np.asarray(scalars['feature_cols'], dtype=np.int64)
    mu, sd = np.asarray(scalars['feature_mean'], dtype=np.float64), np.asarray(scalars['feature_scale'], dtype=np.float64)
    train_rows_used = np.asarray(scalars['train_rows_used'], dtype=np.int64)
    eval_rows = np.asarray(eval_rows, dtype=np.int64)
    Xtr = (np.where(np.isfinite(G_shared[np.ix_(train_rows_used, cols)]), G_shared[np.ix_(train_rows_used, cols)], mu) - mu) / sd
    Xev = (np.where(np.isfinite(G_shared[np.ix_(eval_rows, cols)]), G_shared[np.ix_(eval_rows, cols)], mu) - mu) / sd
    K = _rbf_kernel(Xev, Xtr, float(scalars['gamma']))
    return K @ np.asarray(scalars['dual_coef'], dtype=np.float64) + float(scalars['mean_y'])



# ============================================================ grid configurations ==
# "v1.0" = the grids of the v1.0 release (the defaults of the single-grid functions above, which other
# analyses importing this module keep using unchanged). "v1.1" = the corrected production grids: every
# grid whose v1.0 selections reached an end point is extended by two steps beyond it. Natural limits are
# not extended: REML delta = 0 (h2 = 1), the WK/BLEND weights in [0, 1], and the ENET upper end
# alpha_max (all coefficients zero). Each v1.1 grid contains its v1.0 grid unchanged and in the same
# order, so one pass also yields the exact v1.0 result (built-in regression check of the driver).
REML_GRID_V10 = np.concatenate([[0.0], np.logspace(-4, 4, 161)])
GRID_CONFIGS = {
    'v1.0': dict(reml=REML_GRID_V10, ridge=np.asarray(RIDGE_GRID_FRACTIONS, float), enet_extra_low=0,
                 krr_gamma_mult=tuple(float(g) for g in KRR_GAMMA_MULTS), krr_alpha=tuple(float(a) for a in KRR_ALPHA_GRID)),
}
GRID_CONFIGS['v1.1'] = dict(
    reml=np.concatenate([REML_GRID_V10, 10.0 ** np.array([4.05, 4.1])]),
    ridge=np.concatenate([10.0 ** np.array([-3.3, -3.15]), RIDGE_GRID_FRACTIONS, 10.0 ** np.array([3.15, 3.3])]),
    enet_extra_low=2,
    krr_gamma_mult=(0.125, 0.25) + tuple(float(g) for g in KRR_GAMMA_MULTS) + (4.0, 8.0),
    krr_alpha=(1e-4, 1e-3) + tuple(float(a) for a in KRR_ALPHA_GRID) + (1e3, 1e4))
# "v1.2a" / "v1.2b" = v1.1 plus the second correction of the remaining genuine edges of v1.1: the ridge
# fraction continues on the same log spacing (0.15) down to 10^-7.2, where moving further towards the
# ridge-free fit changes no outer-test or final prediction by more than 1e-3 trait SD (checked for every
# target and outer split of IPK and RIPR); the KRR gamma multiplier is extended at both ends by two (a) or
# four (b) further factor-2 steps. Both contain v1.1 (and therefore v1.0) unchanged and in the same order.
_RIDGE_LOW_V12 = 10.0 ** np.round(-3.3 - 0.15 * np.arange(26, 0, -1), 10)
GRID_CONFIGS['v1.2a'] = dict(
    reml=GRID_CONFIGS['v1.1']['reml'],
    ridge=np.concatenate([_RIDGE_LOW_V12, GRID_CONFIGS['v1.1']['ridge']]),
    enet_extra_low=2,
    krr_gamma_mult=(0.03125, 0.0625) + GRID_CONFIGS['v1.1']['krr_gamma_mult'] + (16.0, 32.0),
    krr_alpha=GRID_CONFIGS['v1.1']['krr_alpha'])
GRID_CONFIGS['v1.2b'] = dict(
    reml=GRID_CONFIGS['v1.1']['reml'],
    ridge=GRID_CONFIGS['v1.2a']['ridge'],
    enet_extra_low=2,
    krr_gamma_mult=(0.0078125, 0.015625) + GRID_CONFIGS['v1.2a']['krr_gamma_mult'] + (64.0, 128.0),
    krr_alpha=GRID_CONFIGS['v1.1']['krr_alpha'])
# "v1.3a" / "v1.3b" = v1.2b with the ENET alpha path continued by two (a) or four (b) further points of the same
# log spacing (x 10^-0.6 per point) below its v1.2 lower end (IPK: a genuine smallest-alpha edge of the v1.2b
# run). The first points of the warm-started descending path are unchanged, so v1.2b is nested.
GRID_CONFIGS['v1.3a'] = dict(GRID_CONFIGS['v1.2b'], enet_extra_low=4)
GRID_CONFIGS['v1.3b'] = dict(GRID_CONFIGS['v1.2b'], enet_extra_low=6)


def _subset_positions(primary, subset):
    primary = list(primary)
    pos = []
    for v in subset:
        hits = [i for i, u in enumerate(primary) if u == v]
        if len(hits) != 1:
            raise ValueError(f'grid value {v!r} is not uniquely contained in the primary grid')
        pos.append(hits[0])
    if any(b <= a for a, b in zip(pos, pos[1:])):
        raise ValueError('nested grid is not in the order of the primary grid')
    return np.asarray(pos, int)


class GridPlan:
    """Grid configurations evaluated in one pass; names[0] is the primary configuration (model selection),
    further names must be nested in it. Points of the v1.0 grid are always computed in calls of their own
    with exactly the array shapes of a v1.0 run, so the restricted result is the v1.0 result itself."""

    def __init__(self, names=('v1.1',)):
        self.names = tuple(names)
        self.primary = self.names[0]
        P = GRID_CONFIGS[self.primary]
        self.reml = np.asarray(P['reml'], float)
        self.ridge = np.asarray(P['ridge'], float)
        self.enet_extra_low = int(P['enet_extra_low'])
        self.krr_gamma_mult = tuple(float(g) for g in P['krr_gamma_mult'])
        self.krr_alpha = tuple(float(a) for a in P['krr_alpha'])
        self.krr_combos = [(g, a) for g in self.krr_gamma_mult for a in self.krr_alpha]
        self.idx = {}
        for nm in self.names:
            C = GRID_CONFIGS[nm]
            if int(C['enet_extra_low']) > self.enet_extra_low:
                raise ValueError('ENET grids are not nested')
            self.idx[nm] = dict(reml=_subset_positions(self.reml, np.asarray(C['reml'], float)),
                                ridge=_subset_positions(self.ridge, np.asarray(C['ridge'], float)),
                                enet=np.arange(ENET_N_ALPHA + int(C['enet_extra_low'])),
                                krr=_subset_positions(self.krr_combos, [(float(g), float(a)) for g in C['krr_gamma_mult']
                                                                         for a in C['krr_alpha']]))
        # ridge path blocks: the points of every earlier configuration that is nested in the primary grid
        # (v1.0, then v1.1, ...) are computed in a call of their own, with exactly the array shapes of a run of
        # that configuration, so each restricted result equals the result of that configuration's own run
        V = GRID_CONFIGS['v1.0']
        try:
            core = _subset_positions(self.ridge, np.asarray(V['ridge'], float))
        except ValueError:
            core = np.arange(len(self.ridge))
        blocks, seen = [core], np.zeros(len(self.ridge), bool)
        seen[core] = True
        for nm in [k for k in GRID_CONFIGS if k != 'v1.0']:
            try:
                pos = _subset_positions(self.ridge, np.asarray(GRID_CONFIGS[nm]['ridge'], float))
            except ValueError:
                continue
            new = np.asarray([q for q in pos if not seen[q]], int)
            if len(new):
                blocks.append(new)
                seen[new] = True
        rest = np.flatnonzero(~seen)
        if len(rest):
            blocks.append(rest)
        self.ridge_blocks = [b for b in blocks if len(b)]

    def describe(self):
        return dict(primary=self.primary, names=list(self.names), reml_delta=[float(v) for v in self.reml],
                    ridge_frac=[float(v) for v in self.ridge], enet_n_alpha=ENET_N_ALPHA, enet_min_ratio=1e-3,
                    enet_extra_low=self.enet_extra_low, krr_gamma_mult=list(self.krr_gamma_mult),
                    krr_alpha=list(self.krr_alpha), wk_w=list(WK_GRID), blend_w=list(BLEND_GRID))


def reml_fit_many_multi(reml, Y_train, plan):
    """REMLEigen.fit_many for every configuration of `plan` from one likelihood sweep (same arithmetic;
    per configuration the first strict minimum in its own grid order)."""
    U, d, it = reml.U, reml.d, reml.it
    Yt = U.T @ Y_train
    n, k = Yt.shape
    grid = plan.reml
    nll_all = np.empty((len(grid), k))
    for gi, delta in enumerate(grid):
        w = 1.0 / (d + delta + 1e-12)
        wit2 = float(np.sum(w * it * it))
        beta0 = (w * it) @ Yt / wit2
        resid = Yt - np.outer(it, beta0)
        wrss = np.sum((w[:, None]) * resid * resid, axis=0)
        sigma2 = np.maximum(wrss / max(n - 1, 1), 1e-12)
        nll_all[gi] = 0.5 * (np.sum(np.log(d + delta + 1e-12)) + (n - 1) * np.log(sigma2) + np.log(wit2))
    out = {}
    for nm in plan.names:
        best_nll = np.full(k, np.inf)
        best_delta = np.zeros(k)
        for gi in plan.idx[nm]['reml']:
            nll = nll_all[gi]
            better = nll < best_nll
            best_nll[better] = nll[better]
            best_delta[better] = grid[gi]
        w = 1.0 / (d[:, None] + best_delta[None, :] + 1e-12)
        wit2 = np.sum(w * it[:, None] * it[:, None], axis=0)
        beta0 = np.sum(w * it[:, None] * Yt, axis=0) / wit2
        resid = Yt - it[:, None] * beta0[None, :]
        wrss = np.sum(w * resid * resid, axis=0)
        sigma_g2 = np.maximum(wrss / max(n - 1, 1), 1e-12)
        alpha = U @ (w * resid)
        out[nm] = dict(delta=best_delta, sigma_g2=sigma_g2, beta0=beta0, alpha=alpha)
    return out


def lin_g_fit_multi(K, y, levels, plan):
    train_full = levels[-1][0]
    pos = {int(r): i for i, r in enumerate(train_full)}
    names = plan.names
    oof = {nm: np.full(len(train_full), np.nan) for nm in names}
    sse = {nm: 0.0 for nm in names}
    cnt = {nm: 0 for nm in names}
    for a, b in levels[:-1]:
        ma = np.isfinite(y[a])
        a_obs = a[ma]
        if len(a_obs) < 3:
            continue
        fits = reml_fit_many_multi(REMLEigen(K[np.ix_(a_obs, a_obs)]), y[a_obs][:, None], plan)
        Kb = K[np.ix_(b, a_obs)]
        mb = np.isfinite(y[b])
        rows = [pos[int(r)] for r in b]
        for nm in names:
            pred = gblup_predict(Kb, fits[nm]['alpha'], fits[nm]['beta0'])[:, 0]
            sse[nm] += float(np.sum((pred[mb] - y[b][mb]) ** 2))
            cnt[nm] += int(mb.sum())
            oof[nm][rows] = pred
    a, b = levels[-1]
    ma = np.isfinite(y[a])
    a_obs = a[ma]
    fits = reml_fit_many_multi(REMLEigen(K[np.ix_(a_obs, a_obs)]), y[a_obs][:, None], plan)
    Kt = K[np.ix_(b, a_obs)]
    out = {}
    for nm in names:
        fit = fits[nm]
        out[nm] = dict(pred=gblup_predict(Kt, fit['alpha'], fit['beta0'])[:, 0], oof=oof[nm],
                       inner_mse=float(sse[nm] / max(cnt[nm], 1)), h2=float(gblup_heritability(fit['delta'][0])),
                       delta=float(fit['delta'][0]), alpha=fit['alpha'], beta0=float(fit['beta0'][0]), train_rows=a_obs)
    return out


def wk_fit_multi(K_G, K_T, y, levels, plan, grid=WK_GRID):
    train_full = levels[-1][0]
    n_g = len(grid)
    names = plan.names
    pos = {int(r): i for i, r in enumerate(train_full)}
    oof_all = {nm: np.full((n_g, len(train_full)), np.nan) for nm in names}
    sse = {nm: np.zeros(n_g) for nm in names}
    cnt = 0
    for a, b in levels[:-1]:
        ma = np.isfinite(y[a])
        a_obs = a[ma]
        if len(a_obs) < 3:
            continue
        mb = np.isfinite(y[b])
        rows = [pos[int(r)] for r in b]
        for gi, w in enumerate(grid):
            K = w * K_G + (1 - w) * K_T
            fits = reml_fit_many_multi(REMLEigen(K[np.ix_(a_obs, a_obs)]), y[a_obs][:, None], plan)
            Kb = K[np.ix_(b, a_obs)]
            for nm in names:
                pred = gblup_predict(Kb, fits[nm]['alpha'], fits[nm]['beta0'])[:, 0]
                sse[nm][gi] += float(np.sum((pred[mb] - y[b][mb]) ** 2))
                oof_all[nm][gi, rows] = pred
        cnt += int(mb.sum())
    a, b = levels[-1]
    ma = np.isfinite(y[a])
    a_obs = a[ma]
    out, final_cache = {}, {}
    for nm in names:
        j = int(np.argmin(sse[nm]))
        w = grid[j]
        if j not in final_cache:
            K = w * K_G + (1 - w) * K_T
            final_cache[j] = (K, REMLEigen(K[np.ix_(a_obs, a_obs)]))
        K, reml = final_cache[j]
        fit = reml_fit_many_multi(reml, y[a_obs][:, None], plan)[nm]
        out[nm] = dict(pred=gblup_predict(K[np.ix_(b, a_obs)], fit['alpha'], fit['beta0'])[:, 0], oof=oof_all[nm][j],
                       inner_mse=float(sse[nm][j] / max(cnt, 1)), w=float(w), delta=float(fit['delta'][0]),
                       alpha=fit['alpha'], beta0=float(fit['beta0'][0]), train_rows=a_obs)
    return out


def lin_t_fit_multi(T, y, levels, plan):
    grid = plan.ridge
    items, loss, count = [], np.zeros(len(grid)), 0
    for a, b in levels[:-1]:
        ya, yb = y[a], y[b]
        ma, mb = np.isfinite(ya), np.isfinite(yb)
        if ma.sum() < 3 or not mb.any():
            continue
        st = feature_state(T[a])
        Xa, cols = feature_matrix(T, a, st)
        Xb, _ = feature_matrix(T, b, st, cols)
        path = DualRidgePath(Xa, Xb, ma)
        P = np.empty((len(grid), len(b)))
        for blk in plan.ridge_blocks:
            P[blk] = path.path(ya[ma], grid[blk])
        loss += np.sum((P[:, mb] - yb[mb]) ** 2, axis=1)
        count += int(mb.sum())
        items.append((P, b))
    a, b = levels[-1]
    ya = y[a]
    ma = np.isfinite(ya)
    st = feature_state(T[a])
    Xa, cols = feature_matrix(T, a, st)
    Xb, _ = feature_matrix(T, b, st, cols)
    path = DualRidgePath(Xa, Xb, ma)
    index = {int(row): i for i, row in enumerate(a)}
    out = {}
    for nm in plan.names:
        ii = plan.idx[nm]['ridge']
        j = int(ii[int(np.argmin(loss[ii]))])
        frac = float(grid[j])
        oof = np.full(len(a), np.nan)
        for P, rows in items:
            oof[[index[int(r)] for r in rows]] = P[j]
        out[nm] = dict(pred=path.path(ya[ma], [frac])[0], oof=oof, inner_mse=float(loss[j] / max(count, 1)),
                       frac=frac, feature_cols=cols, train_rows=a)
    return out


def _enet_multi_core(feature_of, y, levels, plan, l1_ratio, extra=None):
    a, b = levels[-1]
    ya = y[a]
    ma = np.isfinite(ya)
    Xa_full, Xb_full = feature_of(a, b)
    Xa_obs = Xa_full[ma]
    yobs = ya[ma] - ya[ma].mean()
    alpha_max = np.max(np.abs(Xa_obs.T @ yobs)) / (max(len(yobs), 1) * l1_ratio)
    alpha_max = max(alpha_max, 1e-8)
    grid = np.geomspace(alpha_max, alpha_max * 1e-3, ENET_N_ALPHA)
    if plan.enet_extra_low:
        step = 1e-3 ** (1.0 / (ENET_N_ALPHA - 1))
        grid = np.concatenate([grid, grid[-1] * step ** np.arange(1, plan.enet_extra_low + 1)])
    n_alpha = len(grid)
    loss, count, items = np.zeros(n_alpha), 0, []
    for ai, bi in levels[:-1]:
        yai, ybi = y[ai], y[bi]
        mai, mbi = np.isfinite(yai), np.isfinite(ybi)
        if mai.sum() < 3 or not mbi.any():
            continue
        Xai, Xbi = feature_of(ai, bi)
        models = _enet_path_fit(Xai[mai], yai[mai], grid, l1_ratio)
        preds = np.vstack([m.predict(Xbi) for m in models])
        loss += np.sum((preds[:, mbi] - ybi[mbi]) ** 2, axis=1)
        count += int(mbi.sum())
        items.append((preds, bi))
    final_models = _enet_path_fit(Xa_obs, ya[ma], grid, l1_ratio)
    index = {int(r): i for i, r in enumerate(a)}
    out = {}
    for nm in plan.names:
        ii = plan.idx[nm]['enet']
        j = int(ii[int(np.argmin(loss[ii]))])
        oof = np.full(len(a), np.nan)
        for preds, bi in items:
            oof[[index[int(r)] for r in bi]] = preds[j]
        res = dict(pred=final_models[j].predict(Xb_full), oof=oof, inner_mse=float(loss[j] / max(count, 1)),
                   alpha=float(grid[j]), alpha_index=j, model=final_models[j])
        if extra:
            res.update(extra)
        out[nm] = res
    return out


def enet_fit_multi(G, T, y, levels, plan, l1_ratio=ENET_L1_RATIO):
    return _enet_multi_core(lambda a, b: gt_concat_feature_of(G, T, a, b), y, levels, plan, l1_ratio)


def enet_fit_pca_multi(G, T, y, levels, plan, l1_ratio=ENET_L1_RATIO, q_max=300):
    return _enet_multi_core(lambda a, b: gt_concat_feature_of_pca(G, T, a, b, q_max), y, levels, plan, l1_ratio,
                            extra=dict(q_max=q_max, pca_reduced=True))


def _rbf_sq(Xa, Xb):
    """The clipped squared distances _rbf_kernel computes internally (same expression), shared by
    every gamma of the grid; np.exp(-gamma * sq) then equals _rbf_kernel(Xa, Xb, gamma) exactly."""
    aa = np.sum(Xa * Xa, axis=1)[:, None]
    bb = np.sum(Xb * Xb, axis=1)[None, :]
    sq = aa + bb - 2.0 * (Xa @ Xb.T)
    return np.maximum(sq, 0.0)


def krr_fit_multi(G, y, levels, plan, min_sd=KRR_MIN_SD):
    a, b = levels[-1]
    combos = plan.krr_combos
    loss, count, items = np.zeros(len(combos)), 0, []
    for ai, bi in levels[:-1]:
        yai, ybi = y[ai], y[bi]
        mai, mbi = np.isfinite(yai), np.isfinite(ybi)
        if mai.sum() < 3 or not mbi.any():
            continue
        st_i = feature_state(G[ai], min_sd=min_sd)
        Xai_full, cols_i = feature_matrix(G, ai, st_i)
        Xbi_full, _ = feature_matrix(G, bi, st_i, cols_i)
        Xai_obs = Xai_full[mai]
        p_i = max(len(cols_i), 1)
        ymean_i = float(yai[mai].mean())
        yc_i = yai[mai] - ymean_i
        sq_tr, sq_cr = _rbf_sq(Xai_obs, Xai_obs), _rbf_sq(Xbi_full, Xai_obs)
        n_tr = sq_tr.shape[0]
        preds = np.zeros((len(combos), len(bi)))
        kernels = {}
        for gi, (gm, al) in enumerate(combos):
            gamma = gm / p_i
            if gm not in kernels:
                kernels = {gm: (np.exp(-gamma * sq_tr), np.exp(-gamma * sq_cr))}
            K, Kcross = kernels[gm]
            dual_coef = np.linalg.solve(K + al * np.eye(n_tr), yc_i)
            preds[gi] = Kcross @ dual_coef + ymean_i
        loss += np.sum((preds[:, mbi] - ybi[mbi][None, :]) ** 2, axis=1)
        count += int(mbi.sum())
        items.append((preds, bi))
    ya = y[a]
    ma = np.isfinite(ya)
    st = feature_state(G[a], min_sd=min_sd)
    Xa_full, cols = feature_matrix(G, a, st)
    Xb_full, _ = feature_matrix(G, b, st, cols)
    Xa_obs = Xa_full[ma]
    p = max(len(cols), 1)
    ymean = float(ya[ma].mean())
    yc = ya[ma] - ymean
    sq_tr, sq_cr = _rbf_sq(Xa_obs, Xa_obs), _rbf_sq(Xb_full, Xa_obs)
    index = {int(r): i for i, r in enumerate(a)}
    out = {}
    for nm in plan.names:
        ii = plan.idx[nm]['krr']
        j = int(ii[int(np.argmin(loss[ii]))])
        gm_sel, al_sel = combos[j]
        gamma_sel = gm_sel / p
        K = np.exp(-gamma_sel * sq_tr)
        dual_coef_final = np.linalg.solve(K + al_sel * np.eye(K.shape[0]), yc)
        pred_test = np.exp(-gamma_sel * sq_cr) @ dual_coef_final + ymean
        oof = np.full(len(a), np.nan)
        for preds, bi in items:
            oof[[index[int(r)] for r in bi]] = preds[j]
        out[nm] = dict(pred=pred_test, oof=oof, inner_mse=float(loss[j] / max(count, 1)),
                       gamma=float(gamma_sel), alpha=float(al_sel), gamma_mult=float(gm_sel),
                       dual_coef=np.asarray(dual_coef_final, dtype=np.float64), mean_y=ymean,
                       train_rows_used=np.asarray(a[ma], dtype=np.int64),
                       feature_cols=np.asarray(cols, dtype=np.int64),
                       feature_mean=np.asarray(st['mean'][cols], dtype=np.float64),
                       feature_scale=np.asarray(st['scale'][cols], dtype=np.float64))
    return out


def fit_target_multi(y, G, T, K_G, K_T_global, levels, plan, enet_pca_q_max=None, include_krr=False):
    """fit_target for every configuration of `plan` in one pass; returns {configuration: (results, best)}
    with the candidate order and selection rule of fit_target."""
    names = plan.names
    res = {nm: {} for nm in names}
    g = lin_g_fit_multi(K_G, y, levels, plan)
    t = lin_t_fit_multi(T, y, levels, plan)
    train_idx = levels[-1][0]
    use_pca = (enet_pca_q_max != 0) and (enet_pca_q_max or (G.shape[1] + T.shape[1] > ENET_WIDE_THRESHOLD))
    e = (enet_fit_pca_multi(G, T, y, levels, plan, q_max=(enet_pca_q_max or ENET_PCA_Q)) if use_pca
         else enet_fit_multi(G, T, y, levels, plan))
    wk = wk_fit_multi(K_G, K_T_global, y, levels, plan)
    kr = krr_fit_multi(G, y, levels, plan) if include_krr else None
    out = {}
    for nm in names:
        r = res[nm]
        r['LIN-G'] = g[nm]
        r['LIN-T'] = t[nm]
        r['LIN-GT'] = lin_gt_fit(g[nm]['oof'], g[nm]['pred'], t[nm]['oof'], t[nm]['pred'], y, train_idx)
        r['ENET'] = e[nm]
        r['WK'] = wk[nm]
        r['BLEND'] = blend_fit(g[nm]['oof'], g[nm]['pred'], t[nm]['oof'], t[nm]['pred'], y, train_idx)
        if include_krr:
            r['KRR'] = kr[nm]
        finite_mse = {k: (v['inner_mse'] if np.isfinite(v.get('inner_mse', np.nan)) else np.inf) for k, v in r.items()}
        out[nm] = (r, min(finite_mse, key=finite_mse.get))
    return out


def candidate_hyperparameters(family, res):
    keys = {'LIN-G': ('delta', 'h2'), 'LIN-T': ('frac',), 'LIN-GT': ('w1', 'w2', 'b0'), 'ENET': ('alpha', 'alpha_index'),
            'WK': ('w', 'delta'), 'BLEND': ('w',), 'KRR': ('gamma_mult', 'gamma', 'alpha')}[family]
    return {k: float(res[k]) for k in keys if k in res and np.isscalar(res[k])}
