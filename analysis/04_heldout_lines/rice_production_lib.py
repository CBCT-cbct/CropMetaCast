"""rice_production_lib.py -- production metabolite-prediction models: per-target candidate-family
fitting and nested cross-validation, for rice (Rice210 RIL; HZAU 529 panel).

Self-contained (numpy / scipy / sklearn only) so it runs unchanged on the remote lane container
(no dependency on this project's Windows-only locked modules). Algorithms follow the project's
established conventions, as documented in:
  - work/atlas/out/scripts/atlas_models.py and atlas_common.py (the "atlas" G/T/GT arms)
  - maize_metabolome_prediction/reports/step17_20261104/replication/scripts/cv_core.py, cv_linear.py
  - work/panel_three_species_parallel/out/P/scripts/family_panel_lib.py, family_panel_models.py (
    Track P panel: this module itself documents that it is "a faithful reimplementation of the
    documented atlas methodology ... not a literal re-execution of the locked atlas/cv_core
    dependency chain, which has intrusive process-level side effects ... unsuited to a from-scratch
    parallel grid search" -- the same reasoning applies here, with the same consequence: numerically
    equivalent algorithms, fresh code).

Candidate families per protocol (vce2a634b_protocol_production_rice_canola_models_v1.md):
  LIN-G   : GBLUP (REML-eigendecomposition genomic best linear unbiased prediction).
  LIN-T   : ridge regression on standardised T features (dual/eigen ridge path, atlas alpha grid).
  LIN-GT  : "atlas" G+T arm = NNLS-with-intercept stack of the LIN-G and LIN-T inner-CV OOF predictions.
  ENET    : elastic net (l1_ratio=0.5, 6 log-spaced alphas, standardised features; GT = concatenation
            of standardised G and T blocks each rescaled to equal total variance, per Track P).
  WK      : weighted-kernel GBLUP, K_w = w*K_G + (1-w)*K_T (both Gower/trace-normalised on the same
            scale), w in {0, .1, .25, .5, .75, .9, 1}, selected by inner CV like every other hyper-
            parameter. K_G and K_T are each computed ONCE from the full input population (label-free,
            exactly as the fixed genomic kinship K_G is always computed -- this is not label leakage).
  BLEND   : convex blend of the inner-best G model and inner-best T model, weight in {0,.25,.5,.75,1}.
  No unconstrained/free-weight stacking beyond the above (an earlier finding, carried forward:
  "stacking over-fits through optimistic inner scores").

Nested CV contract shared by every *_fit function: `levels` = [(inner_train_1, inner_test_1), ...,
(inner_train_5, inner_test_5), (outer_train, outer_test)] ; every function tunes its own
hyperparameter(s) by minimising pooled inner (out-of-fold) MSE over levels[:-1], then refits with the
selected hyperparameter on levels[-1] = (outer_train, outer_test) and returns at least
{pred, oof, inner_mse}, where `pred` is the outer_test prediction and `oof` is the inner
out-of-fold prediction aligned to outer_train (used by LIN-GT / BLEND and for diagnostics).
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import nnls
from sklearn.linear_model import ElasticNet
from sklearn.metrics.pairwise import rbf_kernel

# ------------------------------------------------------------- regularisation grids (fixed, pre-specified)
RIDGE_FRAC_GRID = 10.0 ** np.round(np.arange(-11, 7.0001, 0.25), 2)   # "the atlas alpha grid" (cv_linear.WIDE)
REML_LOG_DELTA_GRID = np.round(np.linspace(-3.0, 3.0, 121), 10)        # r15_core / cv_core REML grid
WK_W_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
BLEND_W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
ENET_L1_RATIO = 0.5
ENET_N_ALPHA = 6
ENET_ALPHA_MIN_RATIO = 1e-3

# Track P admission result (relayed 2026-11-13, after the panel's KRR
# re-run with centred y): KRR (RBF, G layer only) admitted for Rice210 G, HZAU_leaf G, HZAU_grain G.
# Recipe as specified: RBF kernel on G standardised with TRAINING-FOLD statistics and a variance
# floor of 1e-3 (stricter than the general 1e-8 floor used elsewhere -- specified for this family),
# y centred on the training mean and added back (sklearn.KernelRidge has no intercept), grid
# gamma = {0.5, 1, 2}/p x alpha = {0.01, 0.1, 1, 10, 100}, selected by the same inner-CV rule.
KRR_GAMMA_MULT = (0.5, 1.0, 2.0)
KRR_ALPHA_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
KRR_VAR_FLOOR = 1e-3


# =============================================================================================== utilities
def mse(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if not m.any():
        return np.nan, 0
    d = y_true[m] - y_pred[m]
    return float(np.mean(d * d)), int(m.sum())


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() < 3:
        return np.nan
    yt = y_true[m]
    sst = np.sum((yt - yt.mean()) ** 2)
    if sst < 1e-12:
        return np.nan
    return float(1.0 - np.sum((yt - y_pred[m]) ** 2) / sst)


def pearson_r(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() < 3:
        return np.nan
    yt, yp = y_true[m], y_pred[m]
    if yt.std() < 1e-12:
        return np.nan
    if yp.std() < 1e-12:
        return 0.0                      # constant prediction: r = 0 (Methods; release v1.1)
    return float(np.corrcoef(yt, yp)[0, 1])


# =============================================================================================== folds
def random_folds(n, k=5, seed=0):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    chunks = np.array_split(order, k)
    out = []
    for i in range(k):
        test = np.sort(chunks[i])
        train = np.sort(np.concatenate([chunks[j] for j in range(k) if j != i]))
        out.append((train, test))
    return out


def inner_folds(train_idx, k=5, seed=0):
    train_idx = np.asarray(train_idx)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train_idx))
    chunks = np.array_split(order, k)
    out = []
    for i in range(k):
        te = np.sort(train_idx[chunks[i]])
        tr = np.sort(np.concatenate([train_idx[chunks[j]] for j in range(k) if j != i]))
        out.append((tr, te))
    return out


def build_levels(train_idx, test_idx, inner_seed, k_inner=5):
    """Standard nested-CV levels list: 5 inner folds of `train_idx`, then the outer (train,test)."""
    inner = inner_folds(train_idx, k=k_inner, seed=inner_seed)
    return inner + [(np.asarray(train_idx), np.asarray(test_idx))]


def ward_kinship_folds(K, n_lines, k=5, n_pcs=10, n_clusters=30, seed=0):
    """Kinship-cluster k-fold partition: Ward clustering on the top PCs of K, then balanced
    assignment of whole clusters to folds (largest clusters first, each to the lightest-loaded
    fold) -- same construction as the project's existing "genetic" partitions (cv_core.ward_clusters
    + make_partitions(groups=...)), reimplemented here free of that module's global state."""
    from scipy.cluster.hierarchy import fcluster, linkage
    d, U = np.linalg.eigh(K)
    idx = np.argsort(d)[::-1][:n_pcs]
    pcs = U[:, idx] * np.sqrt(np.clip(d[idx], 0, None))
    n_clusters = min(n_clusters, n_lines - 1)
    Z = linkage(pcs, method="ward")
    clusters = fcluster(Z, n_clusters, criterion="maxclust")
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(clusters))
    sizes = {u: int((clusters == u).sum()) for u in uniq}
    order = sorted(uniq, key=lambda u: -sizes[u])
    load = np.zeros(k)
    assign = {}
    for u in order:
        j = int(np.argmin(load))
        assign[u] = j
        load[j] += sizes[u]
    out = []
    all_idx = np.arange(n_lines)
    for j in range(k):
        test = np.sort(all_idx[np.isin(clusters, [u for u in uniq if assign[u] == j])])
        train = np.sort(np.setdiff1d(all_idx, test))
        out.append((train, test))
    return out, clusters


# =============================================================================================== feature prep
def feature_state(X, floor=1e-8):
    x = np.asarray(X, float)
    mean = np.nanmean(x, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    sd = np.nanstd(x, axis=0)
    keep = np.isfinite(sd) & (sd > floor)
    return dict(mean=mean, scale=np.where(keep, sd, 1.0), keep=keep)


def feature_matrix(X, rows, st, cols=None):
    if cols is None:
        cols = np.flatnonzero(st["keep"])
        if len(cols) == 0:
            cols = np.arange(X.shape[1])
    x = np.asarray(X[np.ix_(rows, cols)], float)
    mu, sd = st["mean"][cols], st["scale"][cols]
    x = np.where(np.isfinite(x), x, mu)
    return (x - mu) / sd, cols


def standardize_pair(Xraw, rows_a, rows_b):
    """Fit the standardisation on rows_a (training) only; apply to both. Returns (Xa_std, Xb_std, cols)."""
    st = feature_state(Xraw[rows_a])
    Xa, cols = feature_matrix(Xraw, rows_a, st)
    Xb, _ = feature_matrix(Xraw, rows_b, st, cols)
    return Xa, Xb, cols


def block_energy(X):
    c = X - X.mean(axis=0)
    return float(np.mean(np.sum(c * c, axis=1)))


# =============================================================================================== genomics / kernels
def grm_from_dosage(G):
    """VanRaden method-1 additive genomic relationship matrix. G: n x m, coded 0/1/2 (NaN = missing,
    mean-imputed by marker). Label-free."""
    G = np.asarray(G, float)
    col_mean = np.nanmean(G, axis=0)
    bad = ~np.isfinite(G)
    if bad.any():
        G = G.copy()
        ii, jj = np.where(bad)
        G[ii, jj] = col_mean[jj]
    p = np.clip(col_mean / 2.0, 1e-6, 1 - 1e-6)
    Z = G - 2 * p
    denom = 2.0 * np.sum(p * (1 - p))
    return (Z @ Z.T) / denom


def gower_normalize(K):
    """Centre K and rescale so that trace(P K P)/(n-1) == 1 (the project's standard kinship scale)."""
    n = len(K)
    P = np.eye(n) - 1.0 / n
    scale = np.trace(P @ K @ P) / (n - 1)
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("Degenerate kernel: cannot Gower-normalise")
    return K / scale


def linear_kernel_from_raw(Xraw):
    """Label-free linear kernel from a raw feature matrix: standardise over ALL rows (population-level,
    exactly as allele frequencies for K_G use all genotyped rows), then Gower-normalise. Used only for
    the WK candidate, where a single fixed K_T is required on the same basis as the fixed K_G."""
    st = feature_state(Xraw)
    X, _ = feature_matrix(Xraw, np.arange(Xraw.shape[0]), st)
    K = (X @ X.T) / X.shape[1]
    return gower_normalize(K)


# =============================================================================================== REML GBLUP (G arm)
class REMLEigen:
    """Shared eigendecomposition of a training-K submatrix; EMMA-style restricted ML, intercept-only
    fixed effect, vectorised over multiple traits sharing the same training rows."""

    def __init__(self, K_train, grid=REML_LOG_DELTA_GRID):
        K_train = np.asarray(K_train, float)
        d, U = eigh(K_train)
        self.n = K_train.shape[0]
        self.d = np.clip(d, 0, None)
        self.U = U
        self.it = U.sum(axis=0)
        self.grid = 10.0 ** np.asarray(grid, float)

    def fit(self, y):
        y = np.asarray(y, float)
        U, d, it, grid = self.U, self.d, self.it, self.grid
        yt = U.T @ y
        n = self.n
        best_nll, best_delta = np.inf, grid[0]
        for delta in grid:
            w = 1.0 / (d + delta + 1e-12)
            wit2 = float(np.sum(w * it * it))
            beta0 = float(np.sum(w * it * yt) / wit2)
            resid = yt - it * beta0
            wrss = float(np.sum(w * resid * resid))
            sigma2 = max(wrss / max(n - 1, 1), 1e-12)
            nll = 0.5 * (np.sum(np.log(d + delta + 1e-12)) + (n - 1) * np.log(sigma2) + np.log(wit2))
            if nll < best_nll:
                best_nll, best_delta = nll, delta
        w = 1.0 / (d + best_delta + 1e-12)
        wit2 = float(np.sum(w * it * it))
        beta0 = float(np.sum(w * it * yt) / wit2)
        resid = yt - it * beta0
        sigma_g2 = max(float(np.sum(w * resid * resid)) / max(n - 1, 1), 1e-12)
        alpha = U @ (w * resid)
        return dict(delta=float(best_delta), beta0=beta0, alpha=alpha, sigma_g2=sigma_g2,
                    h2=float(1.0 / (1.0 + best_delta)), loglik=float(-best_nll))


def gblup_predict(K_cross, fit):
    return fit["beta0"] + K_cross @ fit["alpha"]


def gblup_fit(K, y, levels):
    """LIN-G / WK core: GBLUP over nested `levels`. Returns pred (outer test), oof (inner, aligned to
    outer train), inner_mse, and the final (outer-train) REML fit for serialisation."""
    y = np.asarray(y, float)
    outer_train, outer_test = levels[-1]
    pos = {int(r): i for i, r in enumerate(outer_train)}
    oof = np.full(len(outer_train), np.nan)
    sse, cnt = 0.0, 0
    for a, b in levels[:-1]:
        ma = np.isfinite(y[a])
        a_obs = a[ma]
        if len(a_obs) < 3:
            continue
        reml = REMLEigen(K[np.ix_(a_obs, a_obs)])
        fit = reml.fit(y[a_obs])
        pred_b = gblup_predict(K[np.ix_(b, a_obs)], fit)
        mb = np.isfinite(y[b])
        d = pred_b[mb] - y[b][mb]
        sse += float(np.sum(d * d))
        cnt += int(mb.sum())
        oof[[pos[int(r)] for r in b]] = pred_b
    ma = np.isfinite(y[outer_train])
    a_obs = outer_train[ma]
    reml = REMLEigen(K[np.ix_(a_obs, a_obs)])
    final_fit = reml.fit(y[a_obs])
    pred_test = gblup_predict(K[np.ix_(outer_test, a_obs)], final_fit)
    return dict(pred=pred_test, oof=oof, inner_mse=float(sse / max(cnt, 1)),
                final_fit=final_fit, final_train_rows=a_obs, family="GBLUP")


# =============================================================================================== dual ridge path (T arm)
class DualRidgePath:
    """Centred, trace-normalised dual ridge regression path (one eigendecomposition gives the ridge
    solution for an entire grid of regularisation fractions at once); identical algebra to
    atlas_models.FastRidge / family_panel_lib.DualRidgePath."""

    def __init__(self, Xa, Xb, mask):
        Xa = np.asarray(Xa, float)
        Xb = np.asarray(Xb, float)
        mean = Xa.mean(axis=0)
        a, b = Xa - mean, Xb - mean
        energy = np.mean(np.sum(a * a, axis=1))
        if not energy > 1e-12:
            raise ValueError("Degenerate feature energy")
        a, b = a / np.sqrt(energy), b / np.sqrt(energy)
        a = a[mask]
        m = a.mean(axis=0)
        a, b = a - m, b - m
        self.N = a.shape[0]
        if a.shape[1] < a.shape[0]:
            v, U = eigh(a.T @ a)
            self.project, self.cross = U.T @ a.T, b @ U
        else:
            v, U = eigh(a @ a.T)
            self.project, self.cross = U.T, (b @ a.T) @ U
        self.v = np.maximum(v, 0)

    def path(self, y, fracs):
        mean = float(np.mean(y))
        proj = self.project @ (y - mean)
        denom = self.v[:, None] + self.N * np.asarray(fracs)[None, :]
        return (mean + self.cross @ (proj[:, None] / denom)).T


def ridge_fit(Xraw, y, levels, grid=RIDGE_FRAC_GRID):
    """LIN-T core: ridge regression on standardised raw features (fold-specific standardisation fit
    on each level's training rows only -- no leakage)."""
    y = np.asarray(y, float)
    outer_train, outer_test = levels[-1]
    items, loss, count = [], np.zeros(len(grid)), 0
    for a, b in levels[:-1]:
        ya, yb = y[a], y[b]
        ma, mb = np.isfinite(ya), np.isfinite(yb)
        if ma.sum() < 3 or not mb.any():
            continue
        Xa, Xb, _ = standardize_pair(Xraw, a, b)
        path = DualRidgePath(Xa, Xb, ma)
        P = path.path(ya[ma], grid)
        loss += np.sum((P[:, mb] - yb[mb][None, :]) ** 2, axis=1)
        count += int(mb.sum())
        items.append((P, b))
    j = int(np.argmin(loss)) if count > 0 else len(grid) // 2
    frac = float(grid[j])
    pos = {int(r): i for i, r in enumerate(outer_train)}
    oof = np.full(len(outer_train), np.nan)
    for P, b in items:
        oof[[pos[int(r)] for r in b]] = P[j]
    ma = np.isfinite(y[outer_train])
    Xa, Xb, cols = standardize_pair(Xraw, outer_train, outer_test)
    path = DualRidgePath(Xa, Xb, ma)
    pred_test = path.path(y[outer_train][ma], [frac])[0]
    st_final = feature_state(Xraw[outer_train])
    return dict(pred=pred_test, oof=oof, inner_mse=float(loss[j] / count) if count else np.nan,
                frac=frac, final_state=st_final, final_cols=cols, final_train_mask=ma,
                final_train_rows=outer_train, family="RIDGE")


# =============================================================================================== kernel ridge (G layer only; Track P admission)
class KernelRidgePath:
    """Shared eigendecomposition of an RBF training-kernel submatrix; gives the ridge solution for an
    entire alpha grid from one eigendecomposition (same trick as DualRidgePath, but over a precomputed
    kernel instead of raw features). dual = U @ (proj / (d + alpha)); pred = K_cross @ dual (+ y_mean,
    added by the caller since y is centred before this class ever sees it). Algebraically identical to
    sklearn.kernel_ridge.KernelRidge(kernel='rbf').fit on centred y -- verified by direct comparison
    (see production KRR smoke test) -- but computes the whole alpha grid from one eigendecomposition instead
    of refitting per alpha, and exposes the dual coefficients directly for bundle serialisation."""

    def __init__(self, K_train, K_cross):
        d, U = eigh(np.asarray(K_train, float))
        self.d = np.clip(d, 0, None)
        self.U = U
        self.K_cross = np.asarray(K_cross, float)

    def path(self, y_centered, alphas):
        proj = self.U.T @ np.asarray(y_centered, float)
        denom = self.d[:, None] + np.asarray(alphas, float)[None, :]
        dual = self.U @ (proj[:, None] / denom)          # (n_train, n_alpha)
        return (self.K_cross @ dual).T, dual              # preds (n_alpha, n_eval); dual (n_train, n_alpha)


def krr_fit(Graw, y, levels, gamma_mult=KRR_GAMMA_MULT, alpha_grid=KRR_ALPHA_GRID, var_floor=KRR_VAR_FLOOR):
    """KRR-G: RBF kernel ridge on G only (Track P admission; G layer only, all three rice
    datasets). G standardised on TRAINING-FOLD statistics with a variance floor of `var_floor`
    (1e-3, stricter than the general 1e-8 floor used by the other families -- per the admission
    instructions). y is centred on the training mean per level and added back after prediction
    (sklearn.KernelRidge has no intercept). Grid: gamma = gamma_mult / p (p = post-floor feature
    count) x alpha_grid, selected by the same inner-CV total-SSE rule as every other candidate.
    The RBF kernel itself only depends on gamma, not alpha, so it is built once per (level, gamma)
    and KernelRidgePath sweeps the whole alpha grid from one eigendecomposition -- 3 kernel builds
    per level instead of 15 separate sklearn.fit() calls."""
    y = np.asarray(y, float)
    outer_train, outer_test = levels[-1]
    combos = [(gm, al) for gm in gamma_mult for al in alpha_grid]
    n_combo = len(combos)
    n_alpha = len(alpha_grid)
    loss = np.zeros(n_combo)
    count = 0
    items = []
    for a, b in levels[:-1]:
        ya, yb = y[a], y[b]
        ma, mb = np.isfinite(ya), np.isfinite(yb)
        if ma.sum() < 3 or not mb.any():
            continue
        st = feature_state(Graw[a], floor=var_floor)
        Xa, cols = feature_matrix(Graw, a, st)
        Xb, _ = feature_matrix(Graw, b, st, cols)
        p = max(Xa.shape[1], 1)
        a_obs = a[ma]
        Xa_obs = Xa[ma]
        y_mean = float(np.mean(ya[ma]))
        yc = ya[ma] - y_mean
        preds = np.full((n_combo, len(b)), np.nan)
        for gi, gm in enumerate(gamma_mult):
            gamma = gm / p
            K_train = rbf_kernel(Xa_obs, Xa_obs, gamma=gamma)
            K_cross = rbf_kernel(Xb, Xa_obs, gamma=gamma)
            pr, _ = KernelRidgePath(K_train, K_cross).path(yc, alpha_grid)
            preds[gi * n_alpha:(gi + 1) * n_alpha] = pr + y_mean
        loss += np.sum((preds[:, mb] - yb[mb][None, :]) ** 2, axis=1)
        count += int(mb.sum())
        items.append((preds, b))
    if count == 0 or not items:
        return dict(pred=np.full(len(outer_test), np.nan), oof=np.full(len(outer_train), np.nan),
                    inner_mse=np.nan, family="KRR")
    j = int(np.argmin(loss))
    gm_sel, al_sel = combos[j]
    pos = {int(r): i for i, r in enumerate(outer_train)}
    oof = np.full(len(outer_train), np.nan)
    for preds, b in items:
        oof[[pos[int(r)] for r in b]] = preds[j]
    ma = np.isfinite(y[outer_train])
    a_obs = outer_train[ma]
    st_final = feature_state(Graw[outer_train], floor=var_floor)
    Xa_final, cols_final = feature_matrix(Graw, outer_train, st_final)
    Xb_final, _ = feature_matrix(Graw, outer_test, st_final, cols_final)
    p_final = max(Xa_final.shape[1], 1)
    Xa_final_obs = Xa_final[ma]
    y_mean_final = float(np.mean(y[outer_train][ma]))
    gamma_final = gm_sel / p_final
    K_train_f = rbf_kernel(Xa_final_obs, Xa_final_obs, gamma=gamma_final)
    K_cross_f = rbf_kernel(Xb_final, Xa_final_obs, gamma=gamma_final)
    pr_f, dual_f = KernelRidgePath(K_train_f, K_cross_f).path(y[outer_train][ma] - y_mean_final, [al_sel])
    pred_test = pr_f[0] + y_mean_final
    return dict(pred=pred_test, oof=oof, inner_mse=float(loss[j] / count),
                gamma_mult=float(gm_sel), alpha=float(al_sel), gamma=float(gamma_final),
                y_train_mean=y_mean_final, dual_coef=dual_f[:, 0],
                final_state=st_final, final_cols=cols_final, final_train_rows=a_obs, family="KRR")


# =============================================================================================== elastic net
def _enet_alpha_grid(Xa_std, yobs, l1_ratio=ENET_L1_RATIO, n_alpha=ENET_N_ALPHA, min_ratio=ENET_ALPHA_MIN_RATIO):
    yc = yobs - yobs.mean()
    alpha_max = np.max(np.abs(Xa_std.T @ yc)) / (max(len(yc), 1) * l1_ratio)
    alpha_max = max(alpha_max, 1e-8)
    return np.geomspace(alpha_max, alpha_max * min_ratio, n_alpha)  # descending


def _enet_path_fit(Xobs, yobs, grid_desc, l1_ratio=ENET_L1_RATIO, max_iter=600, tol=5e-2):
    models, coef = [], None
    for al in grid_desc:
        m = ElasticNet(alpha=float(al), l1_ratio=l1_ratio, max_iter=max_iter, tol=tol, warm_start=True)
        if coef is not None:
            m.coef_ = coef.copy()
            m.intercept_ = 0.0
        m.fit(Xobs, yobs)
        coef = m.coef_
        models.append(m)
    return models


def enet_fit(feature_of, y, levels, l1_ratio=ENET_L1_RATIO, n_alpha=ENET_N_ALPHA):
    """ENET core. `feature_of(rows_a, rows_b) -> (Xa_std, Xb_std)` supplies the (already fold-
    standardised) feature matrix for a given (train, eval) row pair -- G-only, or G+T concatenated
    with each block rescaled to equal total variance (Track P convention), depending on the
    caller. 6 log-spaced alphas from the data-driven alpha_max down to 1e-3x it, descending path with
    warm starts."""
    y = np.asarray(y, float)
    outer_train, outer_test = levels[-1]
    Xa_full, Xb_full = feature_of(outer_train, outer_test)
    ma_full = np.isfinite(y[outer_train])
    grid = _enet_alpha_grid(Xa_full[ma_full], y[outer_train][ma_full], l1_ratio, n_alpha)

    items, loss, count = [], np.zeros(n_alpha), 0
    for a, b in levels[:-1]:
        ya, yb = y[a], y[b]
        ma, mb = np.isfinite(ya), np.isfinite(yb)
        if ma.sum() < 3 or not mb.any():
            continue
        Xa, Xb = feature_of(a, b)
        models = _enet_path_fit(Xa[ma], ya[ma], grid, l1_ratio)
        preds = np.vstack([m.predict(Xb) for m in models])
        loss += np.sum((preds[:, mb] - yb[mb][None, :]) ** 2, axis=1)
        count += int(mb.sum())
        items.append((preds, a, b))
    j = int(np.argmin(loss)) if count > 0 else n_alpha // 2
    best_alpha = float(grid[j])
    pos = {int(r): i for i, r in enumerate(outer_train)}
    oof = np.full(len(outer_train), np.nan)
    for preds, a, b in items:
        oof[[pos[int(r)] for r in b]] = preds[j]
    final_models = _enet_path_fit(Xa_full[ma_full], y[outer_train][ma_full], grid, l1_ratio)
    pred_test = final_models[j].predict(Xb_full)
    return dict(pred=pred_test, oof=oof, inner_mse=float(loss[j] / count) if count else np.nan,
                alpha=best_alpha, l1_ratio=l1_ratio, final_model=final_models[j], family="ENET")


def make_feature_of_single(Xraw):
    def feature_of(a, b):
        Xa, Xb, _ = standardize_pair(Xraw, a, b)
        return Xa, Xb
    return feature_of


def make_feature_of_gt(Graw, Traw):
    """Concatenation of standardised G and T, each block rescaled to equal total variance (
    Track P convention: `family_panel_lib.make_gt_feature_of`)."""
    def feature_of(a, b):
        Xa_g, Xb_g, _ = standardize_pair(Graw, a, b)
        Xa_t, Xb_t, _ = standardize_pair(Traw, a, b)
        eg, et = block_energy(Xa_g), block_energy(Xa_t)
        eg = eg if eg > 1e-12 else 1.0
        et = et if et > 1e-12 else 1.0
        sg, st_ = 1.0 / np.sqrt(eg), 1.0 / np.sqrt(et)
        Xa = np.concatenate([Xa_g * sg, Xa_t * st_], axis=1)
        Xb = np.concatenate([Xb_g * sg, Xb_t * st_], axis=1)
        return Xa, Xb
    return feature_of


# =============================================================================================== WK (weighted kernel)
def wk_fit(K_G, K_T, y, levels, w_grid=WK_W_GRID):
    """WK core: for each w, K_w = w*K_G + (1-w)*K_T (both already Gower-normalised on the same scale,
    fixed/label-free), GBLUP via gblup_fit; w chosen by inner CV OOF MSE like every other hyperparameter."""
    results = []
    for w in w_grid:
        Kw = w * K_G + (1.0 - w) * K_T
        r = gblup_fit(Kw, y, levels)
        results.append((w, r))
    best_w, best_r = min(results, key=lambda wr: (wr[1]["inner_mse"] if np.isfinite(wr[1]["inner_mse"]) else np.inf))
    return dict(pred=best_r["pred"], oof=best_r["oof"], inner_mse=best_r["inner_mse"], w=best_w,
                final_fit=best_r["final_fit"], final_train_rows=best_r["final_train_rows"],
                grid=[(w, r["inner_mse"]) for w, r in results], family="WK")


# =============================================================================================== LIN-GT (NNLS stack)
def nnls_intercept_stack(y, preds_oof, min_rel_sd=1e-4):
    """preds_oof: list of OOF vectors aligned to the same rows as y. Non-negative-weight linear stack
    with an intercept (step6_common._nnls_intercept / cv_linear.stack convention); a component whose
    inner OOF predictions are numerically ~constant gets weight 0 (erratum 2)."""
    y = np.asarray(y, float)
    preds_oof = [np.asarray(p, float) for p in preds_oof]
    m = np.isfinite(y)
    for p in preds_oof:
        m &= np.isfinite(p)
    if m.sum() < 3:
        b0 = float(np.nanmean(y))
        return np.zeros(len(preds_oof)), b0, m
    yc = y[m]
    Z = np.column_stack([p[m] for p in preds_oof])
    sd_y = float(np.std(yc)) or 1.0
    rel_sd = Z.std(0) / sd_y
    keep = rel_sd > min_rel_sd
    w = np.zeros(len(preds_oof))
    b0 = float(np.mean(yc))
    if keep.any():
        means = Z[:, keep].mean(0)
        wk, _ = nnls(Z[:, keep] - means[None, :], yc - b0)
        b0 = float(np.mean(yc) - means @ wk)
        w[keep] = wk
    return w, b0, m


def stack_fit(rG, rT, y, outer_train):
    """LIN-GT core: combine the already-fitted LIN-G and LIN-T results via nnls_intercept_stack on
    their inner-CV OOF predictions (aligned to outer_train); apply the same weights to the outer-test
    predictions."""
    y_train = np.asarray(y, float)[outer_train]
    w, b0, used = nnls_intercept_stack(y_train, [rT["oof"], rG["oof"]])
    pred = b0 + w[0] * rT["pred"] + w[1] * rG["pred"]
    oof_fit = b0 + w[0] * np.nan_to_num(rT["oof"], nan=0.0) + w[1] * np.nan_to_num(rG["oof"], nan=0.0)
    oof_fit[~used] = np.nan
    inner_mse, _ = mse(y_train, oof_fit)
    return dict(pred=pred, oof=oof_fit, inner_mse=inner_mse, wT=float(w[0]), wG=float(w[1]), b0=b0,
                family="LIN-GT")


# =============================================================================================== BLEND
def blend_fit(rG, rT, y, outer_train, w_grid=BLEND_W_GRID):
    """BLEND core: convex blend of the (already inner-CV-chosen) best G model and best T model;
    blend weight itself chosen by inner CV OOF MSE, same selection rule as everything else."""
    y_train = np.asarray(y, float)[outer_train]
    best = None
    grid_mse = []
    for w in w_grid:
        oof_blend = w * rG["oof"] + (1 - w) * rT["oof"]
        m, _ = mse(y_train, oof_blend)
        grid_mse.append((w, m))
        if best is None or (np.isfinite(m) and m < best[1]):
            best = (w, m)
    w_best = best[0] if best is not None else 0.5
    pred = w_best * rG["pred"] + (1 - w_best) * rT["pred"]
    oof = w_best * rG["oof"] + (1 - w_best) * rT["oof"]
    inner_mse = best[1] if best is not None else np.nan
    return dict(pred=pred, oof=oof, inner_mse=inner_mse, w=w_best, grid=grid_mse, family="BLEND")


# =============================================================================================== orchestration
def fit_all_candidates(y, levels, K_G, K_T=None, Traw=None, Graw=None):
    """Fit every candidate applicable given the available layers, for one target and one outer fold.
    Returns (results dict keyed by candidate name, name of the inner-CV-selected candidate)."""
    outer_train, outer_test = levels[-1]
    results = {}
    rG = gblup_fit(K_G, y, levels)
    results["LIN-G"] = rG
    if K_T is not None and Traw is not None:
        rT = ridge_fit(Traw, y, levels)
        results["LIN-T"] = rT
        results["LIN-GT"] = stack_fit(rG, rT, y, outer_train)
        results["WK"] = wk_fit(K_G, K_T, y, levels)
        results["BLEND"] = blend_fit(rG, rT, y, outer_train)
        if Graw is not None:
            results["ENET"] = enet_fit(make_feature_of_gt(Graw, Traw), y, levels)
    elif Graw is not None:
        results["ENET"] = enet_fit(make_feature_of_single(Graw), y, levels)
    if Graw is not None:
        # Track P admission (2026-11-13): KRR (RBF, G layer only) admitted in Rice210,
        # HZAU_leaf, HZAU_grain. Joins the race as one more candidate; still uses G only even when
        # T is available (Rice210) -- there is no KRR-on-T or KRR-on-G+T variant.
        results["KRR"] = krr_fit(Graw, y, levels)
    valid = {k: v for k, v in results.items() if np.isfinite(v.get("inner_mse", np.nan))}
    if not valid:
        best_name = "LIN-G"
    else:
        best_name = min(valid, key=lambda k: valid[k]["inner_mse"])
    return results, best_name

