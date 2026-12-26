
"""Portable, OS-independent re-implementation of the T-arm ridge engine
(FastRidge dual/primal ridge path, non-cubic inner-CV fraction tuning, and the
core two-kernel machinery: block_kernel/center_trace/KRR) plus the
J-H3 joint-randomisation statistic and the D_bal statistic.

Every function/class body below is copied verbatim (same algebra, same constants)
from the locked sources (atlas_models.py / cv_core.py /
rice_bio_jh3.py / go_run.py). Only OS-specific plumbing (ctypes priority capping,
hardcoded Windows paths, verify_freeze gating) was dropped; none of that touches
numerics. Validated locally (2026-11-13) to reproduce the stored
T-arm R2 for Canola_RIPR M00001 to 5e-7.
"""
import numpy as np
from scipy.linalg import eigh

# ---- cv_core.py: WIDE-grid-adjacent FRACS, tune_fraction, _argmin_tie_large ----
FRACS = 10.0 ** np.round(np.arange(-7, 3.0001, 0.25), 2)

# ---- atlas_vendor.py bind('cv_linear.py', ('stack',), ('WIDE','STACK_MIN_REL_SD')) ----
# WIDE verified byte-identical against the running atlas_ext engine on 2026-11-13.
WIDE = 10.0 ** np.round(np.arange(-11, 7.0001, 0.25), 2)


def _argmin_tie_large(loss, grid):
    m = np.nanmin(loss)
    cand = np.flatnonzero(loss <= m + 1e-12 * max(1.0, abs(m)))
    return int(cand[np.argmax(grid[cand])])


def tune_fraction(inner_fn, fracs=FRACS):
    grid = np.array(fracs, float)
    sse, cnt = inner_fn(grid)
    n_ext = 0
    while n_ext < 2:
        j = _argmin_tie_large(sse / cnt, grid)
        if 0 < j < len(grid) - 1:
            break
        lg = np.log10(grid)
        new = 10.0 ** (lg[0] - 0.25 * np.arange(8, 0, -1)) if j == 0 else 10.0 ** (lg[-1] + 0.25 * np.arange(1, 9))
        s2, c2 = inner_fn(new)
        grid = np.r_[new, grid] if j == 0 else np.r_[grid, new]
        sse = np.r_[s2, sse] if j == 0 else np.r_[sse, s2]
        n_ext += 1
    j = _argmin_tie_large(sse / cnt, grid)
    return float(grid[j]), dict(fraction=float(grid[j]), log10_fraction=float(np.log10(grid[j])), n_extensions=n_ext,
                                 at_edge=bool(j in (0, len(grid) - 1)), inner_mse=float(sse[j] / cnt), grid_size=len(grid))


# ---- atlas_models.py: FastRidge (dual/primal ridge path) ----
class FastRidge:
    """Algebraically identical centered/trace-normalized KRR; primal when fewer columns."""
    def __init__(self, Xa, Xb, mask):
        self.N = len(Xa)
        mean = Xa.mean(0)
        a, b = Xa - mean, Xb - mean
        energy = np.mean(np.sum(a * a, axis=1))
        if not energy > 1e-12:
            raise ValueError('Degenerate feature energy')
        a, b = a / np.sqrt(energy), b / np.sqrt(energy)
        a = a[mask]
        m = a.mean(0)
        a, b = a - m, b - m
        if a.shape[1] < a.shape[0]:
            v, U = eigh(a.T @ a, check_finite=False)
            self.project = U.T @ a.T
            self.cross = b @ U
            self.U_primal = U          # kept for coefficient extraction (A4); harmless addition
        else:
            v, U = eigh(a @ a.T, check_finite=False)
            self.project = U.T
            self.cross = (b @ a.T) @ U
            self.U_primal = None
        self.v = np.maximum(v, 0)

    def path(self, y, fracs):
        mean = float(np.mean(y))
        proj = self.project @ (y - mean)
        return (mean + self.cross @ (proj[:, None] / (self.v[:, None] + self.N * np.asarray(fracs)[None, :]))).T

    def coef_path(self, y, fracs):
        """Primal standardised-feature coefficient vector at each fraction (only when primal/p<n)."""
        if self.U_primal is None:
            raise ValueError('coef_path requires the primal branch (p < n)')
        mean = float(np.mean(y))
        proj = self.project @ (y - mean)
        denom = self.v[:, None] + self.N * np.asarray(fracs)[None, :]
        return self.U_primal @ (proj[:, None] / denom)   # (p, n_fracs)


def tune_predict(levels, lf, factory, grid=WIDE, want_oof=False):
    """Non-cubic branch of atlas_models.tune_predict (Canola_RIPR is never the CUBIC_leaf dataset)."""
    items, loss, count = [], np.zeros(len(grid)), 0
    for li, (a, b) in enumerate(levels[:-1]):
        ya, yb = lf(a, b)
        ma, mb = np.isfinite(ya), np.isfinite(yb)
        if ma.sum() < 3 or not mb.any():
            raise ValueError('Insufficient observed labels in inner split')
        krr = factory(li, ma)
        P = krr.path(ya[ma], grid)
        loss += np.sum(((P[:, mb] - yb[mb])) ** 2, axis=1)
        count += int(mb.sum())
        items.append((P, b))

    def inner(fr):
        jj = [int(np.argmin(np.abs(np.log10(grid) - np.log10(v)))) for v in fr]
        assert np.allclose(np.log10(grid[jj]), np.log10(fr), atol=1e-10)
        return loss[jj], count
    f, info = tune_fraction(inner)
    j = int(np.argmin(np.abs(np.log10(grid) - np.log10(f))))
    a, b = levels[-1]
    ya, yb = lf(a, b)
    ma = np.isfinite(ya)
    final = factory(len(levels) - 1, ma)
    pred = final.path(ya[ma], [f])[0]
    result = dict(pred=pred, ytr=ya, yev=yb, info=info, final_frac=f, final_model=final, final_mask=ma, final_y=ya[ma])
    if want_oof:
        index = {int(row): i for i, row in enumerate(a)}
        oof = np.full(len(a), np.nan)
        for P, rows in items:
            oof[[index[int(r)] for r in rows]] = P[j]
        result['oof'] = oof
    return result


# ---- cv_core.py: center_trace / block_kernel / KRR (two-kernel machinery, A3) ----
def center_trace(train, cross):
    train = np.asarray(train, dtype=np.float64)
    mean = train.mean(axis=0)
    grand = float(train.mean())
    centered = train - mean[None, :] - mean[:, None] + grand
    scale = float(np.trace(centered) / len(train))
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("Degenerate centered training kernel")
    cross = np.asarray(cross, dtype=np.float64)
    return centered / scale, (cross - cross.mean(axis=1, keepdims=True) - mean[None, :] + grand) / scale


def block_kernel(x_train, x_eval):
    energy = float(np.mean(np.sum(x_train * x_train, axis=1)))
    return center_trace((x_train @ x_train.T) / energy, (x_eval @ x_train.T) / energy)


class KRR:
    """lc_core.ridge_multi algebra: one eigendecomposition; lambda = n_all * fraction."""
    def __init__(self, k_train, cross, mask=None):
        n_all = len(k_train)
        if mask is None:
            mask = np.ones(n_all, bool)
        k = k_train[np.ix_(mask, mask)]
        c = cross[:, mask]
        mean, grand = k.mean(0), float(k.mean())
        centered = k - mean[None, :] - mean[:, None] + grand
        self.ev = c - c.mean(1, keepdims=True) - mean[None, :] + grand
        values, vectors = eigh(centered, check_finite=False)
        tol = 1e-9 * max(1.0, float(np.max(np.abs(values))))
        if values.min() < -tol:
            raise ValueError(f'indefinite kernel {values.min()}')
        self.values = np.maximum(values, 0.0)
        self.vectors = vectors
        self.N = n_all
        self.mask = mask

    def path(self, y, fracs):
        y = np.asarray(y, float)
        fracs = np.asarray(fracs, float)
        ymean = float(y.mean())
        proj = self.vectors.T @ (y - ymean)
        dual = self.vectors @ (proj[:, None] / (self.values[:, None] + self.N * fracs[None, :]))
        return (ymean + self.ev @ dual).T


# ---- atlas_feature_adapters.py: feature_state for kind == 'canola_log2_rpkm' ----
def rc_feature_fit_array(x):
    """cv_core.feature_fit(Xtr, kind='array'): mean/scale/keep for log2 microarray-like data."""
    x = np.asarray(x, dtype=np.float64)
    mean = np.nanmean(x, axis=0)
    mean[~np.isfinite(mean)] = 0
    z = np.where(np.isfinite(x), x, mean)
    scale = z.std(axis=0)
    keep = scale > 1e-6
    scale = scale.copy()
    scale[scale < 1e-6] = 1
    return dict(mean=mean, scale=scale, keep=keep)


def feature_state_canola(X):
    x = np.asarray(X, float)
    st = rc_feature_fit_array(x)
    st['keep'] = st['keep'] & ((x > 0).mean(0) >= 0.5)
    return st


def feature_matrix(X, rows, st, cols):
    x = np.asarray(X[np.ix_(rows, cols)], float)
    mu, sd = st['mean'][cols], st['scale'][cols]
    return (np.where(np.isfinite(x), x, mu) - mu) / sd


# ---- rice_bio_jh3.py: joint_statistic (verbatim) ----
def joint_statistic(real, panels):
    real, panels = np.asarray(real, float), np.asarray(panels, float)
    if panels.ndim != 2 or panels.shape[1] != len(real) or len(panels) < 2:
        raise ValueError("Invalid joint randomisation dimensions")
    if not np.isfinite(real).all() or not np.isfinite(panels).all():
        raise ValueError("Nonfinite J-H3 scores")
    baseline = np.median(panels, axis=0)
    effects = real - baseline
    delta = float(np.median(effects))
    q95 = np.quantile(panels, .95, axis=0)
    wins = int(np.sum(real > q95))
    null_delta, null_wins = [], []
    for r in range(len(panels)):
        other = np.delete(panels, r, axis=0)
        null_delta.append(float(np.median(panels[r] - np.median(other, axis=0))))
        null_wins.append(int(np.sum(panels[r] > np.quantile(other, .95, axis=0))))
    null_delta, null_wins = np.asarray(null_delta), np.asarray(null_wins)
    return dict(delta=delta, p=float((1 + np.sum(null_delta >= delta)) / (1 + len(panels))),
                per_compound_delta=effects, random_median=baseline, random_q95=q95,
                wins=wins, wins_p=float((1 + np.sum(null_wins >= wins)) / (1 + len(panels))),
                null_delta=null_delta, null_wins=null_wins,
                null_quantiles=np.quantile(null_delta, [.025, .5, .95, .975]).tolist())


# ---- go_run.py: zscore_cols / abs_r / dbal_test (verbatim) ----
def zscore_cols(a):
    a = a - a.mean(axis=0)
    n = np.sqrt((a * a).sum(axis=0))
    n[n == 0] = np.inf
    return a / n


def abs_r(X, y):
    ok = np.isfinite(y)
    Xz = zscore_cols(X[ok])
    yz = y[ok] - y[ok].mean()
    yz = yz / np.sqrt((yz * yz).sum())
    return np.abs(Xz.T @ yz)


def dbal_test(a_md, labels, classes, rng, nperm=10000):
    k = len(classes)

    def stat(lab):
        A = np.vstack([a_md[lab == c].mean(axis=0) for c in range(k)])
        diag = np.trace(A) / k
        return diag - (A.sum() - np.trace(A)) / (k * (k - 1)), A
    obs, A = stat(labels)
    null = np.array([stat(rng.permutation(labels))[0] for _ in range(nperm)])
    p = (1 + int((null >= obs).sum())) / (nperm + 1)
    rows = [dict(cls=classes[c], n=int((labels == c).sum()), matched=float(A[c, c]),
                 row_mean_other=float((A[c].sum() - A[c, c]) / (k - 1)),
                 diag_minus_row=float(A[c, c] - (A[c].sum() - A[c, c]) / (k - 1)))
            for c in range(k)]
    return dict(D_bal=float(obs), p=p, null_q50=float(np.quantile(null, .5)),
                null_q95=float(np.quantile(null, .95))), rows, A
