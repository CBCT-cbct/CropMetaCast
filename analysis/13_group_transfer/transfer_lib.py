"""Shared library: relationship matrix, partitions/subsamples, G-arm (kernel ridge, unchanged
atlas_models/cv_core algebra per erratum point 2), PC-ridge baseline, per-fold estimator.
No design choices beyond protocol_rice_transfer_v1.md + erratum_transfer_E1_20261112.md."""
from __future__ import annotations
import os, sys, json
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np
from scipy.linalg import eigh

_HERE = os.path.dirname(os.path.abspath(__file__))
_R17_WIN = "maize_project/reports/step17_20261104/replication/scripts"
for _cand in (_HERE, _R17_WIN):  # portable: co-located copy (server deployment) first, PC path as fallback
    if os.path.exists(os.path.join(_cand, "cv_core.py")) and _cand not in sys.path:
        sys.path.insert(0, _cand)
import cv_core as rc  # unchanged fixed module (grm, KRR, tune_fraction, FRACS)

WIDE = 10.0 ** np.round(np.arange(-11, 7.0001, 0.25), 2)   # literal copy of cv_linear.WIDE ("rl.WIDE")
FRACS = rc.FRACS                                            # unchanged cv_core.FRACS (41 pts, -7..3 step .25)
BASE_SEED = 20261127                                        # protocol section 1/3; erratum point 2 (inner folds)

ROLE_OUTER, ROLE_INNER, ROLE_S0, ROLE_S2, ROLE_S3, ROLE_PCCV = 1, 2, 3, 4, 5, 6
ROLE_OUTER_BOOT, ROLE_COND_BOOT = 7, 8
BOOT_SEED = 20261129          # protocol section 5: refit-bootstrap line resampling
COND_SEED = 20261127          # protocol section 5: conditional paired bootstrap over target lines


def content_seed(role, *parts, idx=None):
    seq = [BASE_SEED, role] + [int(p) for p in parts]
    if idx is not None:
        seq += [int(x) for x in sorted(idx)]
    return np.random.default_rng(seq)


# ----------------------------------------------------------------------------- relationship matrix (unchanged rc.grm)
def build_K(dosage_int8, geno_rows):
    """dosage_int8: (n_total_geno, n_snp) int8 with -1=missing. geno_rows: indices into dosage for this tissue's lines."""
    G = dosage_int8[geno_rows].astype(np.float64)
    G[G < 0] = np.nan
    K, n_markers = rc.grm(G)
    return K, n_markers


# ----------------------------------------------------------------------------- G arm: kernel ridge + WIDE + tune_fraction
class KernelRidgeG:
    """Literal transcription of atlas_models.KernelRidge (verified bit-identical to the real module in
    out/gates/Gate_V.json); uses rc.KRR (cv_core, unchanged) for the masked/centered eigendecomposition."""
    __slots__ = ('project', 'cross', 'v', 'N')

    def __init__(self, k, c, mask):
        kr = rc.KRR(k, c, mask)
        self.project, self.cross = kr.vectors.T, kr.ev @ kr.vectors
        self.v, self.N = kr.values, kr.N

    def path(self, y, fracs):
        mean = float(np.mean(y))
        proj = self.project @ (y - mean)
        return (mean + self.cross @ (proj[:, None] / (self.v[:, None] + self.N * np.asarray(fracs)[None, :]))).T


def tune_predict_g(levels, lf, factory, want_oof=False):
    """Literal transcription of atlas_models.tune_predict with the dead CUBIC branch removed (D['name'] is never
    'CUBIC_leaf' for rice -> grid=WIDE, scale=1 unconditionally; verified bit-identical in out/gates/Gate_V.json)."""
    grid = WIDE
    items, loss, count = [], np.zeros(len(grid)), 0
    for li, (a, b) in enumerate(levels[:-1]):
        ya, yb = lf(a, b)
        ma, mb = np.isfinite(ya), np.isfinite(yb)
        if ma.sum() < 3 or not mb.any():
            raise ValueError('Insufficient observed labels in fixed inner split')
        krr = factory(li, ma)
        P = krr.path(ya[ma], grid)
        loss += np.sum((P[:, mb] - yb[mb]) ** 2, axis=1)
        count += int(mb.sum())
        items.append((P, b))

    def inner(fr):
        jj = [int(np.argmin(np.abs(np.log10(grid) - np.log10(v)))) for v in fr]
        assert np.allclose(np.log10(grid[jj]), np.log10(fr), atol=1e-10)
        return loss[jj], count
    f, info = rc.tune_fraction(inner)  # default fracs=FRACS; extends into WIDE via the inner() closure
    j = int(np.argmin(np.abs(np.log10(grid) - np.log10(f))))
    a, b = levels[-1]
    ya, yb = lf(a, b)
    ma = np.isfinite(ya)
    pred = factory(len(levels) - 1, ma).path(ya[ma], [f])[0]
    result = dict(pred=pred, ytr=ya, yev=yb, info=info)
    if want_oof:
        index = {int(row): i for i, row in enumerate(a)}
        oof = np.full(len(a), np.nan)
        for P, rows_ in items:
            oof[[index[int(r)] for r in rows_]] = P[j]
        result['oof'] = oof
    return result


class KernelCache:
    """Caches KernelRidgeG objects keyed by (level_id, mask) within ONE training-row-set instance so that the
    (expensive) eigendecomposition is built once and reused across the whole feature panel."""
    def __init__(self, K, levels):
        self.K, self.levels, self.cache = K, levels, {}

    def __call__(self, li, mask):
        key = (li, mask.tobytes())
        if key not in self.cache:
            a, b = self.levels[li]
            k = self.K[np.ix_(a, a)]
            c = self.K[np.ix_(b, a)]
            self.cache[key] = KernelRidgeG(k, c, mask)
        return self.cache[key]


def inner_levels(train_idx, n_inner=3, extra_role=0):
    """3 inner (sub_train, val) pairs from a training-row-set; content-seeded on the sorted actual training IDs
    (erratum point 2: inner folds seeded 20261127; 'inner_partition_implementation' rule: identical
    actual training IDs always give identical inner splits, independent of scheme/draw/fold).
    NOTE: uses np.setdiff1d, which treats train_idx as a SET -> only valid when train_idx has no repeated
    values. The refit bootstrap (protocol section 5) resamples lines WITH replacement, so repeated
    original-line indices are expected there -> use inner_levels_dupsafe for any bootstrap-resampled index."""
    rng = content_seed(ROLE_INNER, extra_role, idx=train_idx)
    perm = rng.permutation(np.asarray(train_idx))
    splits = np.array_split(perm, n_inner)
    return [(np.setdiff1d(train_idx, s), s) for s in splits]


def inner_levels_dupsafe(train_idx, n_inner=3, extra_role=0):
    """Duplicate-safe version of inner_levels: operates on POSITIONS (always unique, 0..len-1) rather than
    VALUES, so it is correct when train_idx contains repeated original-line indices (bootstrap resampling).
    Same content-seeding convention as inner_levels (content_seed(ROLE_INNER, extra_role, idx=train_idx);
    sorting a multiset for the seed hash is well-defined)."""
    train_idx = np.asarray(train_idx)
    rng = content_seed(ROLE_INNER, extra_role, idx=train_idx)
    perm_pos = rng.permutation(len(train_idx))
    splits_pos = np.array_split(perm_pos, n_inner)
    all_pos = np.arange(len(train_idx))
    out = []
    for s_pos in splits_pos:
        comp_pos = np.setdiff1d(all_pos, s_pos)  # positions are unique -> np.setdiff1d is safe here
        out.append((train_idx[comp_pos], train_idx[s_pos]))
    return out


# ----------------------------------------------------------------------------- PC baseline (secondary/conditional layer)
def pc_prepare(K, train_idx, test_idx, n_pc=5):
    """Label-independent part of the PC baseline (eigendecomposition of the training kernel + PC projection of
    the eval rows). Depends only on (K, train_idx, test_idx), NOT on y -> build once per fold instance and reuse
    across the whole feature panel (same caching principle as KernelCache for the G arm)."""
    train_idx = np.asarray(train_idx)
    Ktt = K[np.ix_(train_idx, train_idx)]
    d, U = eigh(Ktt)
    order = np.argsort(d)[::-1][:n_pc]
    d_top = np.clip(d[order], 1e-10, None)
    U_top = U[:, order]
    S_train = U_top * np.sqrt(d_top)[None, :]
    Kte = K[np.ix_(np.asarray(test_idx), train_idx)]
    S_test = (Kte @ U_top) / np.sqrt(d_top)[None, :]
    mu, sd = S_train.mean(0), S_train.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Str, Ste = (S_train - mu) / sd, (S_test - mu) / sd
    return dict(train_idx=train_idx, Str=Str, Ste=Ste)


def _pc_ridge_fit_predict(Xtr, ytr, Xev, alpha):
    xm, ym_ = Xtr.mean(0), float(ytr.mean())
    Xc, yc = Xtr - xm, ytr - ym_
    p = Xc.shape[1]
    A = Xc.T @ Xc + alpha * np.eye(p)
    w = np.linalg.solve(A, Xc.T @ yc)
    return ym_ + (Xev - xm) @ w


def pc_ridge_predict_prepared(prep, y, alpha_grid=FRACS, cv_folds=5):
    """Cheap, per-feature step given a cached pc_prepare() result: alpha by cv_folds-fold inner CV (
    grid = FRACS), closed-form ridge on 5 standardised PCs."""
    train_idx, Str, Ste = prep['train_idx'], prep['Str'], prep['Ste']
    y_tr_full = y[train_idx]
    mask = np.isfinite(y_tr_full)
    rows_masked = train_idx[mask]
    Xm, ym = Str[mask], y_tr_full[mask]

    rng = content_seed(ROLE_PCCV, idx=rows_masked)
    perm = rng.permutation(len(rows_masked))
    cv_splits = np.array_split(perm, cv_folds)
    best_alpha, best_mse = None, np.inf
    for alpha in alpha_grid:
        sse, cnt = 0.0, 0
        for val in cv_splits:
            trn = np.setdiff1d(np.arange(len(rows_masked)), val)
            if len(trn) < 3 or len(val) == 0:
                continue
            pred = _pc_ridge_fit_predict(Xm[trn], ym[trn], Xm[val], alpha)
            sse += float(np.sum((pred - ym[val]) ** 2))
            cnt += len(val)
        mse = sse / max(cnt, 1)
        if mse < best_mse - 1e-12:
            best_mse, best_alpha = mse, alpha
    pred_test = _pc_ridge_fit_predict(Xm, ym, Ste, best_alpha)
    return pred_test, dict(alpha=float(best_alpha), inner_mse=float(best_mse))


def pc_ridge_predict(K, train_idx, test_idx, y, n_pc=5, alpha_grid=FRACS, cv_folds=5):
    """One-shot convenience wrapper (prepare + predict); prefer pc_prepare()/pc_ridge_predict_prepared()
    directly when looping over many features on the same (train_idx, test_idx) to avoid redundant
    eigendecompositions (this is the SAME caching principle used for the G arm's KernelCache)."""
    prep = pc_prepare(K, train_idx, test_idx, n_pc=n_pc)
    return pc_ridge_predict_prepared(prep, y, alpha_grid=alpha_grid, cv_folds=cv_folds)


# ----------------------------------------------------------------------------- per-fold estimator (protocol sec. 4)
def pearson_r(pred, obs):
    if np.std(pred) == 0 or np.std(obs) == 0:
        return 0.0, True
    r = float(np.corrcoef(pred, obs)[0, 1])
    if not np.isfinite(r):
        return 0.0, True
    return r, False


def raw_r2(pred, obs):
    sst = np.sum((obs - obs.mean()) ** 2)
    if sst <= 0:
        return np.nan
    return float(1.0 - np.sum((obs - pred) ** 2) / sst)


def oracle_centered_r2(pred, obs):
    """Centre predictions to the target-group (here: fold test) mean; uses target labels -> not deployable."""
    pred_c = pred - pred.mean() + obs.mean()
    sst = np.sum((obs - obs.mean()) ** 2)
    if sst <= 0:
        return np.nan
    return float(1.0 - np.sum((obs - pred_c) ** 2) / sst)


def spearman_rho(pred, obs):
    if np.std(pred) == 0 or np.std(obs) == 0:
        return 0.0
    from scipy.stats import rankdata
    rp, ro = rankdata(pred), rankdata(obs)
    if np.std(rp) == 0 or np.std(ro) == 0:
        return 0.0
    return float(np.corrcoef(rp, ro)[0, 1])


def weighted_combine_over_folds(fold_values, fold_weights):
    """weights = number of test lines in that fold."""
    fold_values = np.asarray(fold_values, float)
    fold_weights = np.asarray(fold_weights, float)
    return float(np.sum(fold_values * fold_weights) / np.sum(fold_weights))
