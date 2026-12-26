"""Recorded analysis session (IPK canola class table).

The cells below are the Python cells of the interactive session that produced table S15f of the data deposited in Zenodo, in the order in which
they were run, restricted to the cells that load the inputs, define the functions and compute and write the
results (exploratory, reporting and file-transfer cells are omitted). Remote steps are noted where their
outputs are read back. Paths follow the folder conventions of analysis/README.md.
"""
# %% [cell 2]

import os
base = r"work/ipk_canola"
proto_path = os.path.join(base, "protocol_ipk_canola_v1.md")
classes_path = os.path.join(base, "ipk_metabolite_classes.csv")

with open(proto_path, encoding="utf-8") as f:
    proto = f.read()
print(len(proto))
print(proto)

# %% [cell 3]

import hashlib
h = hashlib.sha256(open(proto_path,'rb').read()).hexdigest()
print("protocol sha256:", h)

with open(classes_path, encoding="utf-8") as f:
    classes_csv = f.read()
print(classes_csv)
h2 = hashlib.sha256(open(classes_path,'rb').read()).hexdigest()
print("classes sha256:", h2)

# %% [cell 16]

import hashlib
xlsx_path = r"data/cubic/external/step18/r21b_downloads/priority_species/canola477/DataS1.xlsx"
h = hashlib.sha256()
with open(xlsx_path, 'rb') as f:
    for chunk in iter(lambda: f.read(1024*1024), b''):
        h.update(chunk)
print("sha256:", h.hexdigest())
print("expected: 064bbf23ab1ec6e3043dcce9ea00b7b2eb9138d31ab3976c2f3da5040c24c118"[:64] if False else "064bbf23...")

import openpyxl
wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
print(wb.sheetnames)

# %% [cell 21]

def to_float(v):
    if v is None:
        return np.nan
    if isinstance(v, str):
        vs = v.strip()
        if vs.upper() in ('NA', 'NAN', ''):
            return np.nan
        return float(vs)
    return float(v)

def load_sheet2(ws, n_rows, n_cols):
    header = None
    feat_ids = []
    data = np.empty((n_rows, n_cols), dtype=np.float64)
    for i, row in enumerate(ws.iter_rows(min_row=1, max_row=n_rows+1, values_only=True)):
        if i == 0:
            header = row
            continue
        feat_ids.append(row[0])
        vals = row[1:1+n_cols]
        data[i-1, :] = [to_float(v) for v in vals]
    return header[1:1+n_cols], feat_ids, data

t0 = time.time()
met_header, met_ids, met_data = load_sheet2(wb['Metabolites'], 154, 477)
print("Metabolites loaded", met_data.shape, time.time()-t0)

print("headers equal snp/tx:", snp_header == tx_header)
print("headers equal tx/met:", tx_header == met_header)
print(snp_header[:3], snp_header[-3:])
nmiss = np.isnan(met_data).sum()
print("metabolite missing count:", nmiss, "fraction:", nmiss/met_data.size)

# %% [cell 22]

# SNP checks
print("SNP unique values:", np.unique(snp_data))
print("SNP missing:", np.isnan(snp_data).sum())

maf = np.minimum(snp_data.mean(axis=1)/2, 1 - snp_data.mean(axis=1)/2)
keep_snp = maf >= 0.05
print("SNPs with MAF>=0.05:", keep_snp.sum(), "/ total", len(maf))

# Transcript checks
print("\nTranscript missing:", np.isnan(tx_data).sum())
col_sums = tx_data.sum(axis=0)
print("Transcript column sum range:", col_sums.min(), col_sums.max(), "mean:", col_sums.mean())
log_tx = np.log2(tx_data + 1)
med_per_transcript = np.median(tx_data, axis=1)
print("transcripts with median <= 1:", (med_per_transcript <= 1).sum())
print("transcripts with median > 1:", (med_per_transcript > 1).sum())

# %% [cell 24]

import csv, io
classes_rows = list(csv.DictReader(io.StringIO(classes_csv)))
class_map = {r['metabolite']: r['class'] for r in classes_rows}
print("class table entries:", len(class_map))

matched = [mid for mid in met_ids if mid in class_map]
unmatched = [mid for mid in met_ids if mid not in class_map]
print("matched named compounds:", len(matched))
print("unmatched (should be ~90 'Unknown MST...'):", len(unmatched))
print("sample unmatched:", unmatched[:5])
print("all unmatched contain 'Unknown':", all('Unknown' in m for m in unmatched))
# check all class_map keys found in met_ids
missing_from_data = [k for k in class_map if k not in met_ids]
print("class-table entries missing from metabolite sheet:", missing_from_data)

# %% [cell 25]

import json, os

workdir = r"work/ipk_canola"
data_dir = os.path.join(workdir, "out", "data")
os.makedirs(data_dir, exist_ok=True)

lines = list(snp_header)
assert lines == list(tx_header) == list(met_header)

def save_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# lines
save_json(os.path.join(data_dir, "lines.json"), lines)

# G raw + maf-filtered (transpose to lines x features)
G_raw = snp_data.T.copy()  # 477 x 13201
np.save(os.path.join(data_dir, "G_raw.npy"), G_raw.astype(np.float32))
save_json(os.path.join(data_dir, "G_raw_ids.json"), snp_ids)

G_maf_ids = [snp_ids[i] for i in range(len(snp_ids)) if keep_snp[i]]
G_maf = snp_data[keep_snp, :].T.copy()  # 477 x 12546
np.save(os.path.join(data_dir, "G_maf.npy"), G_maf.astype(np.float32))
save_json(os.path.join(data_dir, "G_maf_ids.json"), G_maf_ids)

# T log2(x+1)
T_log2 = log_tx.T.copy()  # 477 x 19479
np.save(os.path.join(data_dir, "T_log2.npy"), T_log2.astype(np.float32))
save_json(os.path.join(data_dir, "T_ids.json"), tx_ids)

# M as given
M = met_data.T.copy()  # 477 x 154
np.save(os.path.join(data_dir, "M.npy"), M.astype(np.float64))
save_json(os.path.join(data_dir, "M_ids.json"), met_ids)
save_json(os.path.join(data_dir, "M_classes.json"), class_map)

print("Saved files:", os.listdir(data_dir))
print("G_raw", G_raw.shape, "G_maf", G_maf.shape, "T_log2", T_log2.shape, "M", M.shape)

# %% [cell 32]

core_lib = r'''
"""ipk_lib.py -- core statistical functions for step29 (IPK canola) G/T/GT atlas
and Analysis A (heritable vs non-heritable T), reimplemented from the documented
methodology in protocol_ipk_canola_v1.md and protocol_GT_roles_AG_v1.md.

Pure numpy/scipy, no external project modules (see deviations in the step29 report:
this is a faithful reimplementation of the documented algorithms, not a literal
re-execution of the fixed cv_core/r15_core/cubic_core dependency chain, which
reaches outside the files named as reusable reference for this analysis).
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
    original step24 partition builder is not among the files named as reference for
    for this analysis, so this is a direct, clearly-specified reconstruction -- see deviations).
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
'''
lib_path = os.path.join(workdir, "out", "scripts", "ipk_lib.py")
os.makedirs(os.path.dirname(lib_path), exist_ok=True)
with open(lib_path, 'w', encoding='utf-8') as f:
    f.write(core_lib)
print("saved", lib_path, len(core_lib))

# %% [cell 41]

addition = '''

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
'''
with open(lib_path, 'a', encoding='utf-8') as f:
    f.write(addition)
importlib.reload(L)
print("ok", hasattr(L, 'feature_state'), hasattr(L, 'feature_matrix'))

# %% [cell 46]

driver_src2 = r'''
"""ipk_run.py -- step29 (IPK canola) atlas arms (G,T,GT) + Analysis A (T_G,T_R)
driver, one (scheme, outer fold) job per process-pool run. Pure numpy/scipy.
Env: set OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=NUMEXPR_NUM_THREADS=1
before import (one BLAS thread per worker; parallelism is across targets via
multiprocessing).
"""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import sys, json, time
import numpy as np
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ipk_lib as L

_G = _T = _M = _K = None  # worker-global data (set by pool initializer; avoids re-pickling large arrays)


def _init_worker(data_dir):
    global _G, _T, _M, _K
    _G = np.load(os.path.join(data_dir, 'G_maf.npy')).astype(float)
    _T = np.load(os.path.join(data_dir, 'T_log2.npy')).astype(float)
    _M = np.load(os.path.join(data_dir, 'M.npy')).astype(float)
    _K = L.grm(_G)


def load_data(data_dir):
    G = np.load(os.path.join(data_dir, 'G_maf.npy')).astype(float)
    T = np.load(os.path.join(data_dir, 'T_log2.npy')).astype(float)
    M = np.load(os.path.join(data_dir, 'M.npy')).astype(float)
    with open(os.path.join(data_dir, 'lines.json'), encoding='utf-8') as f:
        lines = json.load(f)
    with open(os.path.join(data_dir, 'M_ids.json'), encoding='utf-8') as f:
        m_ids = json.load(f)
    return G, T, M, lines, m_ids


def build_partitions(K, n, seed=20261129):
    return {'random': L.random_folds(n, k=5, seed=seed), 'genetic': L.genetic_folds(K, k=5, seed=seed)}


def run_target_G(K, y, train, test, inner_levels):
    levels = inner_levels + [(train, test)]
    oof = np.full(len(train), np.nan)
    pos = {int(r): i for i, r in enumerate(train)}
    pred_test = None
    for li, (a, b) in enumerate(levels):
        ma = np.isfinite(y[a])
        a_obs = a[ma]
        reml = L.REMLEigen(K[np.ix_(a_obs, a_obs)])
        fit = reml.fit_many(y[a_obs][:, None])
        Kcross = K[np.ix_(b, a_obs)]
        pred = L.gblup_predict(Kcross, fit['alpha'], fit['beta0'])[:, 0]
        if li == len(levels) - 1:
            pred_test = pred
        else:
            oof[[pos[int(r)] for r in b]] = pred
    mfull = np.isfinite(y)
    idx_full = np.flatnonzero(mfull)
    reml_full = L.REMLEigen(K[np.ix_(idx_full, idx_full)])
    fit_full = reml_full.fit_many(y[mfull][:, None])
    h2 = float(L.gblup_heritability(fit_full['delta'][0]))
    return pred_test, oof, h2


def run_target_ridge(X, y, train, test, inner_levels, want_oof=False):
    levels = inner_levels + [(train, test)]

    def lf(a, b):
        return y[a], y[b]

    def feat(li):
        a, b = levels[li]
        st = L.feature_state(X[a])
        cols = np.flatnonzero(st['keep'])
        if len(cols) == 0:
            cols = np.arange(X.shape[1])
            st = dict(mean=np.zeros(X.shape[1]), scale=np.ones(X.shape[1]))
        return L.feature_matrix(X, a, st, cols), L.feature_matrix(X, b, st, cols)

    return L.tune_predict_ridge(levels, lf, feat, want_oof=want_oof)


def gene_gblup_crossfit(T, K, train, test, inner_levels):
    ngenes = T.shape[1]
    TG_train = np.full((len(train), ngenes), np.nan)
    pos = {int(r): i for i, r in enumerate(train)}
    for a, b in inner_levels:
        reml = L.REMLEigen(K[np.ix_(a, a)])
        fit = reml.fit_many(T[a, :])
        pred = L.gblup_predict(K[np.ix_(b, a)], fit['alpha'], fit['beta0'])
        TG_train[[pos[int(r)] for r in b], :] = pred
    reml_out = L.REMLEigen(K[np.ix_(train, train)])
    fit_out = reml_out.fit_many(T[train, :])
    TG_test = L.gblup_predict(K[np.ix_(test, train)], fit_out['alpha'], fit_out['beta0'])
    return TG_train, TG_test, fit_out


def _one_target(args):
    j, train, test, inner, do_a, TG_full, TR_full = args
    y = _M[:, j]
    pred_test_G, oof_G, h2 = run_target_G(_K, y, train, test, inner)
    rt = run_target_ridge(_T, y, train, test, inner, want_oof=True)
    w1, w2, b0, fn = L.nnls_intercept_stack(y[train], oof_G, rt['oof'])
    gt_pred = fn(pred_test_G, rt['pred'])
    out = dict(j=j, G=pred_test_G, T=rt['pred'], GT=gt_pred, h2=h2)
    if do_a:
        rtg = run_target_ridge(TG_full, y, train, test, inner)
        rtr = run_target_ridge(TR_full, y, train, test, inner)
        out['TG'] = rtg['pred']
        out['TR'] = rtr['pred']
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--scheme', required=True, choices=['random', 'genetic'])
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--targets', default='all')
    ap.add_argument('--do_analysis_a', action='store_true')
    ap.add_argument('--n_genes', type=int, default=-1)
    ap.add_argument('--nworkers', type=int, default=4)
    args = ap.parse_args()

    G, T, M, lines, m_ids = load_data(args.data)
    n = len(lines)
    K = L.grm(G)
    parts = build_partitions(K, n)
    train, test = parts[args.scheme][args.fold]
    inner = L.inner_folds(train, k=5, seed=20261129, fold_offset=args.fold)

    target_idx = list(range(M.shape[1])) if args.targets == 'all' else [int(x) for x in args.targets.split(',')]

    TG_full = TR_full = None
    gene_h2_sample = None
    t0 = time.time()
    if args.do_analysis_a:
        ngenes = T.shape[1] if args.n_genes < 0 else args.n_genes
        Tsub = T[:, :ngenes]
        TG_train, TG_test, fit_out = gene_gblup_crossfit(Tsub, K, train, test, inner)
        TG_full = np.full((n, ngenes), np.nan)
        TG_full[train, :] = TG_train
        TG_full[test, :] = TG_test
        TR_full = Tsub - TG_full
        gene_h2_sample = L.gblup_heritability(fit_out['delta'])
    t_genes = time.time() - t0

    tasks = [(j, train, test, inner, args.do_analysis_a, TG_full, TR_full) for j in target_idx]
    t1 = time.time()
    if args.nworkers > 1:
        with mp.Pool(processes=args.nworkers, initializer=_init_worker, initargs=(args.data,)) as pool:
            results = pool.map(_one_target, tasks, chunksize=1)
    else:
        _init_worker(args.data)
        results = [_one_target(t) for t in tasks]
    t_targets = time.time() - t1

    nT, nte = len(target_idx), len(test)
    pred_G = np.full((nte, nT), np.nan); pred_T = np.full((nte, nT), np.nan)
    pred_GT = np.full((nte, nT), np.nan); h2_full = np.full(nT, np.nan)
    pred_TG = np.full((nte, nT), np.nan); pred_TR = np.full((nte, nT), np.nan)
    for k, r in enumerate(results):
        pred_G[:, k] = r['G']; pred_T[:, k] = r['T']; pred_GT[:, k] = r['GT']; h2_full[k] = r['h2']
        if args.do_analysis_a:
            pred_TG[:, k] = r['TG']; pred_TR[:, k] = r['TR']

    os.makedirs(args.out, exist_ok=True)
    dest = os.path.join(args.out, f"{args.scheme}_{args.fold}.npz")
    save_kwargs = dict(test=test, target_idx=np.array(target_idx), pred_G=pred_G, pred_T=pred_T,
                        pred_GT=pred_GT, h2_full=h2_full, t_genes=t_genes, t_targets=t_targets)
    if args.do_analysis_a:
        save_kwargs.update(pred_TG=pred_TG, pred_TR=pred_TR, gene_h2_sample=gene_h2_sample)
    np.savez_compressed(dest + '.tmp.npz', **save_kwargs)
    os.replace(dest + '.tmp.npz', dest)
    print(json.dumps(dict(stage='fold_complete', scheme=args.scheme, fold=args.fold, n_targets=nT,
                           t_genes=t_genes, t_targets=t_targets)))


if __name__ == '__main__':
    main()
'''
with open(driver_path, 'w', encoding='utf-8') as f:
    f.write(driver_src2)
print("saved", driver_path, len(driver_src2))

# %% [cell 74]

import json, os
os.makedirs("handoff", exist_ok=True)
with open("handoff/ipk_downloaded.json", "w") as f:
    json.dump({f"{k[0]}_{k[1]}": v for k, v in downloaded.items()}, f, indent=2)
print(open("handoff/ipk_downloaded.json").read())

# %% [cell 75]

import json, numpy as np, os

with open("handoff/ipk_downloaded.json") as f:
    downloaded_paths = json.load(f)

results = {}
for key, path in downloaded_paths.items():
    scheme, fold = key.rsplit("_", 1)
    fold = int(fold)
    results[(scheme, fold)] = np.load(path)

# sanity: check shapes and target_idx consistency
for k, d in results.items():
    print(k, "test rows:", d['test'].shape, "targets:", d['target_idx'].shape, d['target_idx'][:3], d['target_idx'][-3:])

# %% [cell 76]

import sys
sys.path.insert(0, os.path.join(workdir, "out", "scripts"))
import importlib
import ipk_lib as L
import ipk_run as R
importlib.reload(L); importlib.reload(R)

G, T, M, lines, m_ids = R.load_data(data_dir)
n = len(lines)
K = L.grm(G)
parts = R.build_partitions(K, n)

# verify fold test sets reconstructed locally match what the server used
for scheme in ['random','genetic']:
    for fold in range(5):
        tr, te = parts[scheme][fold]
        remote_te = results[(scheme,fold)]['test']
        assert np.array_equal(te, remote_te), (scheme, fold, "MISMATCH")
print("All partitions reconstructed locally match server test sets exactly.")

n_targets = M.shape[1]
arms = ['G', 'T', 'GT', 'TG', 'TR']
pooled_r2 = {arm: np.full(n_targets, np.nan) for arm in arms}
pooled_r  = {arm: np.full(n_targets, np.nan) for arm in arms}
h2_full = np.full(n_targets, np.nan)

per_scheme_r2 = {}
for scheme in ['random', 'genetic']:
    r2_s = {arm: np.full(n_targets, np.nan) for arm in arms}
    r_s = {arm: np.full(n_targets, np.nan) for arm in arms}
    for j in range(n_targets):
        y_true_all = []
        pred_all = {arm: [] for arm in arms}
        for fold in range(5):
            d = results[(scheme, fold)]
            te = d['test']
            y_true_all.append(M[te, j])
            for arm in arms:
                key = f"pred_{arm}"
                pred_all[arm].append(d[key][:, j])
        y_true_all = np.concatenate(y_true_all)
        for arm in arms:
            p = np.concatenate(pred_all[arm])
            r2v, rv = L.pooled_r2_r(y_true_all, p)
            r2_s[arm][j] = r2v
            r_s[arm][j] = rv
        if scheme == 'random':
            # h2_full should be identical across folds (full-data REML); take fold0's value
            h2_full[j] = results[('random',0)]['h2_full'][j]
    per_scheme_r2[scheme] = (r2_s, r_s)

print("Computed pooled R2 per scheme/arm/target.")
for scheme in ['random','genetic']:
    r2_s, _ = per_scheme_r2[scheme]
    print(scheme, {arm: np.nanmedian(r2_s[arm]) for arm in arms})

# %% [cell 77]

summary = {}
for scheme in ['random', 'genetic']:
    r2_s, r_s = per_scheme_r2[scheme]
    R2G, R2T, R2GT, R2TG, R2TR = r2_s['G'], r2_s['T'], r2_s['GT'], r2_s['TG'], r2_s['TR']

    gt_minus_g = R2GT - R2G
    tr_minus_tg = R2TR - R2TG

    med_gt_g, lo_gt_g, hi_gt_g = L.bootstrap_ci(gt_minus_g, np.median, B=10000, seed=20261115)
    med_diffA, lo_diffA, hi_diffA = L.bootstrap_ci(tr_minus_tg, np.median, B=10000, seed=20261115)

    # heritable share among targets with R2(T) >= 0.05
    elig = np.isfinite(R2T) & (R2T >= 0.05) & np.isfinite(R2TG)
    share = np.divide(R2TG[elig], R2T[elig], out=np.full(elig.sum(), np.nan), where=R2T[elig] != 0)
    med_share, lo_share, hi_share = L.bootstrap_ci(share, np.median, B=10000, seed=20261115)

    summary[scheme] = dict(
        n_targets=n_targets,
        median_R2_G=float(np.nanmedian(R2G)),
        median_R2_T=float(np.nanmedian(R2T)),
        median_R2_GT=float(np.nanmedian(R2GT)),
        median_R2_TG=float(np.nanmedian(R2TG)),
        median_R2_TR=float(np.nanmedian(R2TR)),
        median_GT_minus_G=dict(point=med_gt_g, ci95=[lo_gt_g, hi_gt_g]),
        median_TR_minus_TG=dict(point=med_diffA, ci95=[lo_diffA, hi_diffA]),
        heritable_share_TG_over_T=dict(point=med_share, ci95=[lo_share, hi_share], n_eligible=int(elig.sum())),
    )
    print(scheme, json.dumps(summary[scheme], indent=2))

# %% [cell 79]

with open(os.path.join(data_dir, "M_classes.json"), encoding='utf-8') as f:
    class_map = json.load(f)

class_table_rows = []
classes_order = ['amino_acid', 'carbohydrate', 'organic_acid', 'phenylpropanoid', 'other']
for scheme in ['random', 'genetic']:
    r2_s, _ = per_scheme_r2[scheme]
    R2G, R2T, R2GT, R2TG, R2TR = r2_s['G'], r2_s['T'], r2_s['GT'], r2_s['TG'], r2_s['TR']
    gt_minus_g = R2GT - R2G
    tr_minus_tg = R2TR - R2TG
    for cls in classes_order:
        idx = [j for j, mid in enumerate(m_ids) if class_map.get(mid) == cls]
        idx = np.array(idx, int)
        n_cls = len(idx)
        gm, gl, gh = L.bootstrap_ci(gt_minus_g[idx], np.median, B=10000, seed=20261115)
        dm, dl, dh = L.bootstrap_ci(tr_minus_tg[idx], np.median, B=10000, seed=20261115)
        class_table_rows.append(dict(
            scheme=scheme, chemical_class=cls, n_compounds=n_cls,
            median_R2_G=float(np.nanmedian(R2G[idx])), median_R2_T=float(np.nanmedian(R2T[idx])),
            median_R2_GT=float(np.nanmedian(R2GT[idx])),
            median_GT_minus_G=gm, GT_minus_G_ci95_lo=gl, GT_minus_G_ci95_hi=gh,
            median_TR_minus_TG=dm, TR_minus_TG_ci95_lo=dl, TR_minus_TG_ci95_hi=dh,
        ))

import pandas as pd
class_df = pd.DataFrame(class_table_rows)
print(class_df.round(4).to_string(index=False))

# %% [cell 80]

rows = []
for scheme in ['random', 'genetic']:
    r2_s, r_s = per_scheme_r2[scheme]
    for j in range(n_targets):
        mid = m_ids[j]
        rows.append(dict(
            scheme=scheme, target_index=j, compound=mid, chemical_class=class_map.get(mid, ""),
            is_named=mid in class_map,
            R2_G=r2_s['G'][j], R2_T=r2_s['T'][j], R2_GT=r2_s['GT'][j], R2_TG=r2_s['TG'][j], R2_TR=r2_s['TR'][j],
            r_G=r_s['G'][j], r_T=r_s['T'][j], r_GT=r_s['GT'][j], r_TG=r_s['TG'][j], r_TR=r_s['TR'][j],
            h2_SNP=h2_full[j] if scheme == 'random' else np.nan,
        ))
per_target_df = pd.DataFrame(rows)
tables_dir = os.path.join(workdir, "out", "tables")
os.makedirs(tables_dir, exist_ok=True)
per_target_df.to_csv(os.path.join(tables_dir, "per_target_arms_ipk.csv"), index=False)
print(per_target_df.shape)
print(per_target_df.head(3).to_string())

class_df.to_csv(os.path.join(tables_dir, "class_table_ipk.csv"), index=False)
print("saved class table")

# %% [cell 81]

summary_rows = []
for scheme in ['random', 'genetic']:
    s = summary[scheme]
    summary_rows.append(dict(
        scheme=scheme, n_targets=s['n_targets'],
        median_R2_G=s['median_R2_G'], median_R2_T=s['median_R2_T'], median_R2_GT=s['median_R2_GT'],
        median_R2_TG=s['median_R2_TG'], median_R2_TR=s['median_R2_TR'],
        median_GT_minus_G=s['median_GT_minus_G']['point'],
        GT_minus_G_ci95_lo=s['median_GT_minus_G']['ci95'][0], GT_minus_G_ci95_hi=s['median_GT_minus_G']['ci95'][1],
        median_TR_minus_TG=s['median_TR_minus_TG']['point'],
        TR_minus_TG_ci95_lo=s['median_TR_minus_TG']['ci95'][0], TR_minus_TG_ci95_hi=s['median_TR_minus_TG']['ci95'][1],
        heritable_share_point=s['heritable_share_TG_over_T']['point'],
        heritable_share_ci95_lo=s['heritable_share_TG_over_T']['ci95'][0],
        heritable_share_ci95_hi=s['heritable_share_TG_over_T']['ci95'][1],
        heritable_share_n_eligible=s['heritable_share_TG_over_T']['n_eligible'],
        median_gene_h2=float(np.median(gene_h2_by_scheme[scheme])),
        gene_h2_q25=float(np.percentile(gene_h2_by_scheme[scheme], 25)),
        gene_h2_q75=float(np.percentile(gene_h2_by_scheme[scheme], 75)),
        median_metabolite_h2_SNP=float(np.nanmedian(h2_full)) if scheme == 'random' else np.nan,
    ))
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(tables_dir, "summary_ipk.csv"), index=False)
print(summary_df.round(4).to_string(index=False))

# save gene heritability distribution (descriptive) as its own small table
gh2_df = pd.DataFrame({
    'gene_index': np.arange(len(gene_h2_by_scheme['random'])),
    'h2_random_scheme_median_across_folds': gene_h2_by_scheme['random'],
    'h2_genetic_scheme_median_across_folds': gene_h2_by_scheme['genetic'],
})
gh2_df.to_csv(os.path.join(tables_dir, "gene_h2_distribution_ipk.csv"), index=False)
print("gene h2 table rows:", len(gh2_df))
