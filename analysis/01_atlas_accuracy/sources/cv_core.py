"""Track B: cross-dataset replication of the CUBIC small-sample strategy conclusions.

New models are built from scratch inside WiDiv, Rice210 and Wheat182; no CUBIC model, parameter or label is read.
Generic algebra is copied from locked project modules (source named at each block; copy fidelity is tested in
segment_tests.py against the original source files):
  cubic_core.py (data/cubic/meta): grm, ward_clusters, make_partitions, fold_vector, make_weights, order_basis
  kernel_ridge_core.py: center_trace (inside block_kernel)
  lc_core.ridge_multi / mlp_core.KRRCache: kernel ridge path
  r15_core.py: REMLX, tune_fraction, _argmin_tie_large, r2, wr2, pboot, holm
  mlp_core.py: NoiseGram assembly, f_kernel_regime, gblup_fixed, pca_inputs, scaled
  mlp_model.py: imported unchanged (byte-identical copy in this folder)
  targeted tool select_training_lines.choose: imported unchanged (cdmean / maxrel / meanrel)
  step6_common._nnls_intercept: stacking
  step3_common.ols_residual_labels: WiDiv L1 labels
  modeling.FeatureTransform: T (TPM > 0.1 in >= 50% of training rows) and G (MAF/call) feature rules
  mt_engine.restricted_state: multi-trait REML likelihood (plus an analytic-gradient L-BFGS-B polish)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import nnls, minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SETUP = ROOT / 'setup'
OUT = ROOT / 'out'
LOGS = ROOT / 'logs'
MZ = Path(r'maize_project')
BIG = Path('data/cubic/external/step17/replication')
TOOL6 = MZ / 'reports' / 'step6_20261018' / 'targeted' / 'tool'
for p in (HERE, TOOL6):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import mlp_model as mm  # noqa: E402
import select_training_lines as stl  # noqa: E402  (locked selection algorithms)

PROTOCOL_JSON = ROOT / 'protocol' / 'protocol_segment_replication.json'

# ----------------------------------------------------------------------------- constants (written into the protocol)
SEED = 20261104
DATASETS = ('WiDiv', 'Rice210', 'Wheat182')
DS_ID = {'WiDiv': 1, 'Rice210': 2, 'Wheat182': 3}
SCHEMES = ('random', 'genetic')
SCHEME_ID = {'random': 0, 'genetic': 1}
N_OUTER, N_INNER = 5, 3
WARD_PCS, WARD_FOLD_K, WARD_BOOT_K = 10, 25, 50
B_BOOT = 10000
FRACS = 10.0 ** np.round(np.arange(-7, 3.0001, 0.25), 2)           # r15 ridge fraction grid (41 values)
LOG_DELTA = np.round(np.linspace(-3.0, 3.0, 121), 10)              # r15 REML grid; edge extension below
DELTA_EXT_STEPS, DELTA_EXT_MAX = 40, 2                              # +-2 log10 units per extension, at most twice
I1_FRACS = {0.25: 3, 0.5: 5, 0.75: 3}                               # training fraction -> number of fixed repeats
I2_PRIMARY = ('cdmean', 0.5)
I2_SECONDARY = (('cdmean', 0.25), ('maxrel', 0.5), ('meanrel', 0.5))
CD_LAMBDA = 1.0
I3_N_PERM = 5
MIN_BATCH_N = 5
NOISE_SIGMA = (0.1, 0.3, 1.0, 3.0)
NOISE_COPIES = (1, 2, 4, 8)
NOISE_CHUNK = 2000
MLP_Q = (32, 128)
MLP_H = (16, 64)
MLP_WD = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
MLP_LR = (1e-3, 1e-2)
MLP_EXT = ((0.3, 1e-2), (1.0, 1e-2), (1e-2, 3e-2), (1e-1, 3e-2), (0.3, 3e-2), (1.0, 3e-2))   # mlp S1, q = 128
MLP_SEEDS = (0, 1, 2)
MLP_EPOCHS, MLP_CKPT, MLP_BATCH = 150, 10, 32
MIX_ALPHA = (0.1, 0.4, 1.0)
MIX_ALPHA_EXT = 2.0                                                 # mlp S1: q = 128 fixed and extension configs
ST_BETA = (0.1, 0.3, 1.0)
ST_RHO = (0.5, 1.0)
MT_M = (0, 2, 5)
MT_MIN_FINITE = 0.98
MT_EM_ITER, MT_EM_TOL = 200, 1e-8
A5_W = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
A5_MIN_GENES = 20
FINE_LOG10_FRACS = np.round(np.arange(-13.0, 9.0001, 0.01), 2)
THRESH_DR2 = 0.02
ALPHA_HOLM = 0.05


def log(path, msg):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a', encoding='utf-8') as fh:
        fh.write(time.strftime('%Y-%m-%dT%H:%M:%S ') + f'[{os.getpid()}] ' + msg + '\n')


def sha256f(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for ch in iter(lambda: fh.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, np.generic):
        return clean(v.item())
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(clean(value), ensure_ascii=False, indent=1), encoding='utf-8')


def rng_for(*parts):
    return np.random.default_rng([SEED] + [int(p) for p in parts])


# ----------------------------------------------------------------------------- structure (cubic_core copies)
def grm(G):
    """VanRaden GRM (call >= 0.9, MAF >= 0.05, standardised markers, Gower-scaled). Label-free. cubic_core.grm."""
    call = np.isfinite(G).mean(0)
    p = np.nanmean(G, 0) / 2
    keep = (call >= 0.9) & (np.minimum(p, 1 - p) >= 0.05)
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


def ward_clusters(K, n_pcs=10, ks=(25, 50)):
    """cubic_core.ward_clusters."""
    from scipy.cluster.hierarchy import fcluster, linkage
    s, U = np.linalg.eigh(K)
    idx = np.argsort(s)[::-1][:n_pcs]
    pcs = U[:, idx] * np.sqrt(np.clip(s[idx], 0, None))
    Z = linkage(pcs, method="ward")
    return {k: fcluster(Z, k, criterion="maxclust") for k in ks}, pcs


def make_partitions(n, seed, groups=None, n_outer=5, n_inner=3):
    """cubic_core.make_partitions: shuffled KFold (groups=None) or size-balanced group folds."""
    rng = np.random.default_rng(seed)

    def folds(rows, k):
        rows = np.asarray(rows)
        if groups is None:
            perm = rng.permutation(rows)
            return [np.sort(part) for part in np.array_split(perm, k)]
        g = groups[rows]
        uniq = rng.permutation(np.unique(g))
        sizes = {u: int((g == u).sum()) for u in uniq}
        order = sorted(uniq, key=lambda u: -sizes[u])
        load = np.zeros(k)
        assign = {}
        for u in order:
            j = int(np.argmin(load))
            assign[u] = j
            load[j] += sizes[u]
        return [np.sort(rows[np.isin(g, [u for u in uniq if assign[u] == j])]) for j in range(k)]

    out = []
    for k, test in enumerate(folds(np.arange(n), n_outer)):
        train = np.setdiff1d(np.arange(n), test)
        inner = [(np.setdiff1d(train, val), val) for val in folds(train, n_inner)]
        out.append(dict(outer=k, train=train, test=test, inner=inner))
    return out


def fold_vector(partitions, n):
    f = np.full(n, -1)
    for p in partitions:
        f[p["test"]] = p["outer"]
    return f


def make_weights(clusters, B, seed):
    """cubic_core.make_weights: cluster-bootstrap count weights (B x n), unstratified."""
    rng = np.random.default_rng(seed)
    ucl = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in ucl]
    draws = rng.integers(0, len(ucl), size=(B, len(ucl)))
    counts = np.zeros((B, len(ucl)))
    np.add.at(counts, (np.repeat(np.arange(B), len(ucl)), draws.ravel()), 1.0)
    W = np.zeros((B, len(clusters)))
    for j, mem in enumerate(members):
        W[:, mem] += counts[:, [j]]
    return W


def order_basis(x_train, x_eval):
    """cubic_core.order_basis: cubic truncated-power basis, knots at training quantiles 0.2/0.4/0.6/0.8."""
    x_train = np.asarray(x_train, dtype=np.float64)
    x_eval = np.asarray(x_eval, dtype=np.float64)
    lo, hi = float(x_train.min()), float(x_train.max())
    span = hi - lo if hi > lo else 1.0
    knots = (np.quantile(x_train, [0.2, 0.4, 0.6, 0.8]) - lo) / span

    def basis(x):
        u = (np.clip(x, lo, hi) - lo) / span
        return np.column_stack([u, u ** 2, u ** 3] + [np.clip(u - k, 0, None) ** 3 for k in knots])
    return basis(x_train), basis(x_eval)


def seeded_inner(rows, groups, seed):
    """Three inner splits of a training subset; genetic scheme keeps whole Ward-25 groups (lc_core.seeded_inner rule)."""
    rows = np.asarray(rows)
    if groups is not None:
        parts = make_partitions(len(rows), seed, groups=np.asarray(groups)[rows], n_outer=3, n_inner=3)
        return [(rows[p['train']], rows[p['test']]) for p in parts]
    splits = np.array_split(np.random.default_rng(seed).permutation(len(rows)), 3)
    return [(np.sort(rows[np.setdiff1d(np.arange(len(rows)), s)]), np.sort(rows[s])) for s in splits]


# ----------------------------------------------------------------------------- features
LOG1P_01 = float(np.log1p(0.1))


def feature_fit(Xtr, kind):
    """modeling.FeatureTransform rules. kind: 'tpm' (log1p TPM, TPM > 0.1 in >= 50% of training rows),
    'array' (log2 microarray, non-constant probes), 'snp' (0/1/2 dosage, MAF >= 0.05, call >= 0.9, 2p(1-p) scale)."""
    x = np.asarray(Xtr, dtype=np.float64)
    mean = np.nanmean(x, axis=0)
    mean[~np.isfinite(mean)] = 0
    z = np.where(np.isfinite(x), x, mean)
    scale = z.std(axis=0)
    keep = scale > 1e-6
    if kind == 'snp':
        freq = mean / 2
        keep &= (np.minimum(freq, 1 - freq) >= .05) & (np.isfinite(x).mean(axis=0) >= .9)
        scale = np.sqrt(np.maximum(2 * freq * (1 - freq), 1e-12))
    elif kind == 'tpm':
        keep &= (z > LOG1P_01).mean(axis=0) >= .5
    elif kind != 'array':
        raise ValueError(kind)
    scale = scale.copy()
    scale[scale < 1e-6] = 1
    return dict(mean=mean, scale=scale, keep=keep)


def feature_apply(X, st):
    z = np.asarray(X, dtype=np.float64)[:, st['keep']]
    mean = st['mean'][st['keep']]
    return (np.where(np.isfinite(z), z, mean) - mean) / st['scale'][st['keep']]


def features(D, tr, ev):
    st = feature_fit(D['X'][tr], D['x_kind'])
    return feature_apply(D['X'][tr], st), feature_apply(D['X'][ev], st), st['keep']


# ----------------------------------------------------------------------------- kernel ridge
def center_trace(train, cross):
    """kernel_ridge_core.center_trace (returns centred/trace-scaled train and cross kernels)."""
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
    """cubic_core.block_kernel."""
    energy = float(np.mean(np.sum(x_train * x_train, axis=1)))
    return center_trace((x_train @ x_train.T) / energy, (x_eval @ x_train.T) / energy)


class KRR:
    """lc_core.ridge_multi algebra for one finite-label mask: centre the masked training kernel, one eigendecomposition,
    lambda = n_all * fraction where n_all is the number of covariate training rows (missing labels included)."""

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
        """y: labels of the masked training rows. Returns (len(fracs), n_eval)."""
        y = np.asarray(y, float)
        fracs = np.asarray(fracs, float)
        ymean = float(y.mean())
        proj = self.vectors.T @ (y - ymean)
        dual = self.vectors @ (proj[:, None] / (self.values[:, None] + self.N * fracs[None, :]))
        return (ymean + self.ev @ dual).T


def _argmin_tie_large(loss, grid):
    m = np.nanmin(loss)
    cand = np.flatnonzero(loss <= m + 1e-12 * max(1.0, abs(m)))
    return int(cand[np.argmax(grid[cand])])


def tune_fraction(inner_fn, fracs=FRACS):
    """r15_core.tune_fraction: inner_fn(fracs) -> (sse array, count). Edge extension: 8 steps of 0.25 log10, at most twice."""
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


# ----------------------------------------------------------------------------- REML GBLUP (r15_core.REMLX + edge extension)
class REMLX:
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
        sigma_e2 = Q / nq * 10.0 ** ld          # with V = sg (K + delta I): sg = Q/nq, se = sg*delta
        sigma_g2 = Q / nq
        return dict(loglik=float(ll), log_delta=float(ld), beta=beta, alpha=self.U @ (w * r), n_extensions=n_ext,
                    edge=bool(j in (0, len(res) - 1)), sigma_g2=float(sigma_g2), sigma_e2=float(sigma_e2))


def h2_from_fit(fit, K_tr):
    """Heritability on the GRM scale: sg * mean diag(K) / (sg * mean diag(K) + se)."""
    vg = fit['sigma_g2'] * float(np.mean(np.diag(K_tr)))
    return vg / (vg + fit['sigma_e2'])


def gblup_fixed(K, tr, te, y_tr, log_delta):
    """mlp_core.gblup_fixed: GBLUP at a fixed variance ratio delta (GLS intercept)."""
    delta = 10.0 ** log_delta
    Ktr = K[np.ix_(tr, tr)]
    d, U = np.linalg.eigh(Ktr)
    d = np.clip(d, 0.0, None)
    w = 1.0 / (d + delta)
    one_t, y_t = U.T @ np.ones(len(tr)), U.T @ y_tr
    mu = float(np.sum(one_t * y_t * w) / np.sum(one_t * one_t * w))
    alpha = U @ (w * (y_t - mu * one_t))
    return mu + K[np.ix_(te, tr)] @ alpha, mu


# ----------------------------------------------------------------------------- stacking (step6_common._nnls_intercept)
def nnls_intercept(Z, y):
    zm, ym = Z.mean(0), y.mean()
    w, _ = nnls(Z - zm, y - ym)
    return ym - zm @ w, w


# ----------------------------------------------------------------------------- labels
def ols_residual_labels(y, X):
    """step3_common.ols_residual_labels: residualise y on intercept + training-standardised X (finite training labels)."""
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)

    def fn(tr, ev):
        xtr, xev = X[tr], X[ev]
        mu, sd = xtr.mean(0), xtr.std(0)
        keep = sd > 1e-12
        ztr = np.column_stack([np.ones(len(tr)), (xtr[:, keep] - mu[keep]) / sd[keep]])
        zev = np.column_stack([np.ones(len(ev)), (xev[:, keep] - mu[keep]) / sd[keep]])
        m = np.isfinite(y[tr])
        coef, *_ = np.linalg.lstsq(ztr[m], y[tr][m], rcond=None)
        out_tr = np.full(len(y), np.nan)
        out_ev = np.full(len(y), np.nan)
        out_tr[tr] = y[tr] - ztr @ coef
        out_ev[ev] = y[ev] - zev @ coef
        return out_tr, out_ev
    return fn


def l2_design(D, rows_tr, rows_ev, perm):
    """Line-level technical design for I3 (WiDiv): MS-batch dummies (reference = largest training batch; batches with
    < MIN_BATCH_N training lines pooled with the reference), cubic order_basis of within-batch MS run order and of
    field collection order. Bases are evaluated per MS record (knots from the training lines' records) and averaged
    over each line's records. perm = 0 -> true orders; perm = k -> fixed within-batch permutation k of the
    (run order, collection order) pairs."""
    tech = D['tech']
    rec_line, batch = tech['rec_line'], tech['rec_batch']
    run, col = (tech['rec_run'], tech['rec_col']) if perm == 0 else (tech['perm_run'][perm - 1], tech['perm_col'][perm - 1])
    pos_tr = np.isin(rec_line, rows_tr)
    # batch levels from the training lines' records (line counts)
    bt = pd.Series(batch[pos_tr]).groupby(rec_line[pos_tr]).first()
    counts = bt.value_counts()
    ref = int(counts.index[np.argmax(counts.values)])
    levels = [int(b) for b in sorted(counts.index) if b != ref and counts[b] >= MIN_BATCH_N]
    btr_run, _ = order_basis(run[pos_tr], run[pos_tr])
    btr_col, _ = order_basis(col[pos_tr], col[pos_tr])

    def rec_basis(mask):
        _, br = order_basis(run[pos_tr], run[mask])
        _, bc = order_basis(col[pos_tr], col[mask])
        bd = np.column_stack([(batch[mask] == b).astype(float) for b in levels]) if levels else np.zeros((mask.sum(), 0))
        return np.column_stack([bd, br, bc])

    def line_design(rows):
        mask = np.isin(rec_line, rows)
        Brec = rec_basis(mask)
        df = pd.DataFrame(Brec)
        df['line'] = rec_line[mask]
        M = df.groupby('line').mean()
        return M.loc[list(rows)].to_numpy(float)
    return line_design(rows_tr), line_design(rows_ev), dict(reference_batch=ref, batch_levels=levels)


def label_fn(D, target, version='L1'):
    """Returns fn(tr, ev) -> (y_tr, y_ev) aligned with tr and ev (NaN where unobserved). Fitted on training rows only.
    Results are memoised per (tr, ev)."""
    raw = _label_fn(D, target, version)
    memo = {}

    def fn(tr, ev):
        tr, ev = np.asarray(tr), np.asarray(ev)
        key = (tr.tobytes(), ev.tobytes())
        if key not in memo:
            memo[key] = raw(tr, ev)
        return memo[key]
    return fn


def _label_fn(D, target, version='L1'):
    y = D['Y'][target].to_numpy(float) if isinstance(D['Y'], pd.DataFrame) else D['Y'][:, D['targets'].index(target)]
    if version == 'L1':
        if D['label_rule'] == 'identity':
            return lambda tr, ev: (y[tr], y[ev])
        f = ols_residual_labels(y, D['C'])

        def g(tr, ev):
            a, b = f(np.asarray(tr), np.asarray(ev))
            return a[tr], b[ev]
        return g
    if version.startswith('L2_'):
        perm = 0 if version == 'L2_true' else int(version.split('perm')[1])

        def h(tr, ev):
            tr, ev = np.asarray(tr), np.asarray(ev)
            Xtr, Xev, _ = l2_design(D, tr, ev, perm)
            m = np.isfinite(y[tr])
            trm = tr[m]
            Xd = np.column_stack([np.ones(m.sum()), Xtr[m]])
            fit = D['_reml_cache'](trm).fit(y[trm], Xd)
            beta_t = fit['beta'][1:]
            return y[tr] - Xtr @ beta_t, y[ev] - Xev @ beta_t
        return h
    raise ValueError(version)


# ----------------------------------------------------------------------------- training-set selection (fixed)
def select_targeted(K, test, train, m, method):
    """Locked choose(): targets = outer test lines, existing set = none, candidates = outer training lines."""
    chosen, scores, cum = stl.choose(K, test, np.array([], int), train, int(m), method, seed=SEED, lam=CD_LAMBDA)
    return np.asarray(chosen, int), scores, cum


# ----------------------------------------------------------------------------- noise-augmented ridge (mlp_core)
class NoiseGram:
    """Gram blocks of [X; Z_1..Z_Cmax] and of the evaluation rows; assembles X~ = [X; X+sZ_1; ...; X+sZ_C].
    Z is drawn column-chunk-wise (seed [SEED, ds, scheme, fold, split, copy, chunk]) and never materialised in full."""

    def __init__(self, X, Xev, seed_parts, cmax=max(NOISE_COPIES), chunk=NOISE_CHUNK):
        n, p = X.shape
        self.n, self.cmax = n, cmax
        N = n * (1 + cmax)
        G = np.zeros((N, N))
        E = np.zeros((len(Xev), N))
        G[:n, :n] = X @ X.T
        E[:, :n] = Xev @ X.T
        for c0 in range(0, p, chunk):
            c1 = min(p, c0 + chunk)
            Z = np.empty((cmax * n, c1 - c0))
            for c in range(cmax):
                Z[c * n:(c + 1) * n] = rng_for(*seed_parts, c + 1, c0 // chunk).standard_normal((n, c1 - c0))
            Xc = X[:, c0:c1]
            G[n:, :n] += Z @ Xc.T
            G[n:, n:] += Z @ Z.T
            E[:, n:] += Xev[:, c0:c1] @ Z.T
        G[:n, n:] = G[n:, :n].T
        self.G = 0.5 * (G + G.T)
        self.E = E

    def assemble(self, sigma, C):
        n = self.n
        N = n * (C + 1)
        Gt = np.empty((N, N))
        A = self.G[:n, :n]
        Zb = lambda c: slice(n * c, n * (c + 1))
        for a in range(C + 1):
            for b in range(C + 1):
                blk = A.copy()
                if b >= 1:
                    blk += sigma * self.G[:n, Zb(b)]
                if a >= 1:
                    blk += sigma * self.G[Zb(a), :n]
                if a >= 1 and b >= 1:
                    blk += sigma * sigma * self.G[Zb(a), Zb(b)]
                Gt[a * n:(a + 1) * n, b * n:(b + 1) * n] = blk
        Gt = 0.5 * (Gt + Gt.T)
        Et = np.empty((self.E.shape[0], N))
        for b in range(C + 1):
            Et[:, b * n:(b + 1) * n] = self.E[:, :n] + (sigma * self.E[:, Zb(b)] if b >= 1 else 0.0)
        return Gt, Et

    def krr(self, sigma, C):
        """Block-normalised augmented kernel ridge cache (labels repeated C+1 times)."""
        Gt, Et = self.assemble(sigma, C)
        energy = float(np.mean(np.diag(Gt)))
        k, c = center_trace(Gt / energy, Et / energy)
        return KRR(k, c)


def f_kernel_regime(sigma, C, f_aug, n, p, energy_aug, scale_aug, e0):
    """mlp_core.f_kernel_regime (descriptive)."""
    N = n * (C + 1)
    a = energy_aug * scale_aug
    Lam = N * f_aug
    gamma = 1.0 / Lam + C / (p * sigma ** 2 / a + Lam)
    return a / (e0 * n * gamma)


# ----------------------------------------------------------------------------- MLP inputs (mlp_core)
def pca_inputs(Xtr, Xev_list, qmax=max(MLP_Q)):
    G = Xtr @ Xtr.T
    d, U = np.linalg.eigh(0.5 * (G + G.T))
    o = np.argsort(d)[::-1][:qmax]
    d, U = np.clip(d[o], 1e-12, None), U[:, o]
    s = np.sqrt(d)
    S_tr = U * s[None, :]
    S_ev = [(Xe @ Xtr.T) @ U / s[None, :] for Xe in Xev_list]
    return S_tr, S_ev, d


def scaled(S_tr, S_ev, d, q):
    c = np.sqrt(np.mean(d[:q]) / len(S_tr))
    return S_tr[:, :q] / c, [S[:, :q] / c for S in S_ev]


def mlp_configs(arm):
    """B0 grid = mlp fixed grid U mlp S1 extension (q = 128). B1 adds mixup alpha as in mlp + S1."""
    out = []
    for q in MLP_Q:
        for h in MLP_H:
            for wd in MLP_WD:
                for lr in MLP_LR:
                    alphas = (0.0,) if arm == 'B0' else (MIX_ALPHA + ((MIX_ALPHA_EXT,) if q == 128 else ()))
                    for a in alphas:
                        out.append(dict(q=q, h=h, wd=wd, lr=lr, alpha=a, ext=False))
    for h in MLP_H:
        for wd, lr in MLP_EXT:
            alphas = (0.0,) if arm == 'B0' else MIX_ALPHA + (MIX_ALPHA_EXT,)
            for a in alphas:
                out.append(dict(q=128, h=h, wd=wd, lr=lr, alpha=a, ext=True))
    return out


def mlp_select(losses, cfgs, ckpts):
    """losses: (n_cfg, n_ckpt) pooled inner MSE of the seed ensemble. Ties -> fewer epochs, larger wd, smaller h,
    smaller q, smaller lr (mlp rule)."""
    best = None
    for i, c in enumerate(cfgs):
        for j, ep in enumerate(ckpts):
            key = (round(float(losses[i, j]), 12), ep, -c['wd'], c['h'], c['q'], c['lr'], c['alpha'])
            if best is None or key < best[0]:
                best = (key, i, j)
    return best[1], best[2]


# ----------------------------------------------------------------------------- multi-trait REML GBLUP
def mt_state(Z, h, ev, Sg, Se):
    """mt_engine.restricted_state (eigen-rotated REML with integrated intercepts)."""
    n, t = Z.shape
    V = ev[:, None, None] * Sg[None, :, :] + Se[None, :, :]
    signs, logdet = np.linalg.slogdet(V)
    if not np.all(signs > 0):
        raise ValueError('Non-positive observation covariance')
    inv = np.linalg.inv(V)
    A = np.einsum('i,ijk->jk', h * h, inv)
    Ainv = np.linalg.inv(A)
    b = np.einsum('i,ijk,ik->j', h, inv, Z)
    mu = Ainv @ b
    residual = Z - h[:, None] * mu
    w = np.einsum('ijk,ik->ij', inv, residual)
    sign, logdet_A = np.linalg.slogdet(A)
    ll = -.5 * (logdet.sum() + logdet_A + np.sum(residual * w) + (n * t - t) * np.log(2 * np.pi))
    Pdiag = inv - (h * h)[:, None, None] * ((inv @ Ainv) @ inv)
    return dict(loglik=float(ll), mu=mu, w=w, Pdiag=Pdiag)


def _cov_floor(M, factor=1e-6):
    M = 0.5 * (M + M.T)
    v, U = np.linalg.eigh(M)
    fl = factor * max(float(np.trace(M)), 0.0) / len(M)
    return (U * np.maximum(v, fl)) @ U.T


def mt_fit(evals, U, Y):
    """Multi-trait REML: EM (mt_engine updates, <= MT_EM_ITER) then L-BFGS-B on Cholesky factors with the
    analytic REML gradient dl/dSg = 0.5 sum_i lambda_i (w_i w_i' - P_ii), dl/dSe = 0.5 sum_i (w_i w_i' - P_ii)."""
    n, t = Y.shape
    Z, h = U.T @ Y, U.T @ np.ones(n)
    cov = np.atleast_2d(np.cov(Y, rowvar=False, ddof=1))
    Sg, Se = _cov_floor(.5 * cov), _cov_floor(.5 * cov)
    st = mt_state(Z, h, evals, Sg, Se)
    em_it = 0
    for em_it in range(1, MT_EM_ITER + 1):
        Q = st['w'][:, :, None] * st['w'][:, None, :] - st['Pdiag']
        Sg2 = _cov_floor(Sg + Sg @ (np.einsum('i,ijk->jk', evals, Q) / n) @ Sg)
        Se2 = _cov_floor(Se + Se @ Q.mean(axis=0) @ Se)
        st2 = mt_state(Z, h, evals, Sg2, Se2)
        ch = st2['loglik'] - st['loglik']
        Sg, Se, st = Sg2, Se2, st2
        if abs(ch) <= MT_EM_TOL:
            break
    il = np.tril_indices(t)

    def unpack(th):
        k = len(il[0])
        Lg = np.zeros((t, t)); Le = np.zeros((t, t))
        Lg[il] = th[:k]; Le[il] = th[k:]
        dg = np.diag_indices(t)
        Lg[dg] = np.exp(Lg[dg]); Le[dg] = np.exp(Le[dg])
        return Lg, Le

    def pack(Sg_, Se_):
        Lg = np.linalg.cholesky(Sg_); Le = np.linalg.cholesky(Se_)
        Lg[np.diag_indices(t)] = np.log(np.diag(Lg)); Le[np.diag_indices(t)] = np.log(np.diag(Le))
        return np.r_[Lg[il], Le[il]]

    def negll(th):
        Lg, Le = unpack(th)
        Sg_, Se_ = Lg @ Lg.T, Le @ Le.T
        try:
            s = mt_state(Z, h, evals, Sg_, Se_)
        except (ValueError, np.linalg.LinAlgError):
            return 1e30, np.zeros_like(th)
        Q = s['w'][:, :, None] * s['w'][:, None, :] - s['Pdiag']
        Gg = 0.5 * np.einsum('i,ijk->jk', evals, Q)
        Ge = 0.5 * Q.sum(0)
        dLg = 2 * Gg @ Lg
        dLe = 2 * Ge @ Le
        dLg[np.diag_indices(t)] *= np.diag(Lg)
        dLe[np.diag_indices(t)] *= np.diag(Le)
        return -s['loglik'], -np.r_[dLg[il], dLe[il]]

    th0 = pack(Sg, Se)
    res = minimize(negll, th0, jac=True, method='L-BFGS-B', options=dict(maxiter=2000, gtol=1e-6))
    if res.fun < -st['loglik']:
        Lg, Le = unpack(res.x)
        Sg, Se = Lg @ Lg.T, Le @ Le.T
        st = mt_state(Z, h, evals, Sg, Se)
    coef = U @ (st['w'] @ Sg)
    return dict(Sg=Sg, Se=Se, mu=st['mu'], coef=coef, loglik=st['loglik'], em_iter=em_it,
                polish_success=bool(res.success), polish_gain=float(-res.fun - (-negll(th0)[0])))


# ----------------------------------------------------------------------------- statistics (r15_core)
def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def wr2(W, y, p):
    sw = W.sum(1)
    ybar = (W @ y) / sw
    sst = W @ (y ** 2) - sw * ybar ** 2
    return 1.0 - (W @ ((y - p) ** 2)) / sst


def pboot(d):
    d = np.where(np.abs(d) < 1e-10, 0.0, d)
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def verdict(dr2, p_holm, folds_pos):
    if dr2 >= THRESH_DR2 and p_holm < ALPHA_HOLM and folds_pos >= 4:
        return 'improved'
    if dr2 <= -THRESH_DR2 and p_holm < ALPHA_HOLM:
        return 'worse'
    return 'none'
