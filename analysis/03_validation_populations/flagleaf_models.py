"""G-only production candidates (LIN-G GBLUP, ENET, KRR) under the 2:2:6 design.

Building blocks come unchanged from rice_production_lib.py (REMLEigen, feature_state / feature_matrix / standardize_pair, ENET path,
KernelRidgePath, grids, inner_folds, gblup_fit, enet_fit, krr_fit). This module adds only (1) the 2:2:6 fold design
(each fold once internal test, the next fold validation, three folds training), (2) one-pass fitting of all candidates and
hyperparameters on the 60 % training rows with selection on the 20 % validation fold, (3) the final refit on all
development lines with the inner 5-fold selection, (4) split-conformal 90 % intervals.
"""
import math
import numpy as np
import rice_production_lib as L
from sklearn.metrics.pairwise import rbf_kernel

CANDS = ('LIN-G', 'ENET', 'KRR')
SEED = 20261118


def grm_dev_freq(G, dev):
    """VanRaden K for all rows; allele frequency and missing-value imputation from the development rows only;
    Gower scale from the development block (so dev-dev K has trace(PKP)/(n-1) = 1)."""
    G = np.asarray(G, float)
    mu = np.nanmean(G[dev], axis=0)
    p = np.clip(mu / 2.0, 1e-6, 1 - 1e-6)
    Z = np.where(np.isfinite(G), G, mu[None, :]) - 2 * p
    K = (Z @ Z.T) / (2.0 * np.sum(p * (1 - p)))
    Kd = K[np.ix_(dev, dev)]
    n = len(dev)
    P = np.eye(n) - 1.0 / n
    return K / (np.trace(P @ Kd @ P) / (n - 1))


def folds_226(dev, rep, seed=SEED):
    """5 folds of the development lines; for test fold i: validation = fold (i+1) mod 5, training = the other three."""
    rng = np.random.default_rng([seed, int(rep)])
    ch = np.array_split(rng.permutation(np.asarray(dev)), 5)
    out = []
    for i in range(5):
        v = (i + 1) % 5
        tr = np.sort(np.concatenate([ch[j] for j in range(5) if j not in (i, v)]))
        out.append((tr, np.sort(ch[v]), np.sort(ch[i])))
    return out


class FoldCache:
    """Everything that does not depend on y for one (train, validation, test) split: standardised genotypes (ENET: floor 1e-8;
    KRR: floor 1e-3, as in production) and RBF kernels for the 3 gamma values."""

    def __init__(self, G, tr, va, te):
        self.tr, self.va, self.te = tr, va, te
        self.ev = np.concatenate([va, te])
        self.nv = len(va)
        self.Xa_e, self.Xb_e, _ = L.standardize_pair(G, tr, self.ev)
        st = L.feature_state(G[tr], floor=L.KRR_VAR_FLOOR)
        Xa, cols = L.feature_matrix(G, tr, st)
        Xb, _ = L.feature_matrix(G, self.ev, st, cols)
        p = max(Xa.shape[1], 1)
        self.kr = []
        for gm in L.KRR_GAMMA_MULT:
            g = gm / p
            self.kr.append((gm, g, rbf_kernel(Xa, Xa, gamma=g), rbf_kernel(Xb, Xa, gamma=g)))


def cand_fits(y, fc, K):
    """All candidates and hyperparameters on the training rows; returns {cand: dict(pred_ev (n_hp x n_ev), hp list)}."""
    tr, ev = fc.tr, fc.ev
    ma = np.isfinite(y[tr])
    a_obs = tr[ma]
    yo = y[tr][ma]
    out = {}
    fit = L.REMLEigen(K[np.ix_(a_obs, a_obs)]).fit(yo)
    out['LIN-G'] = dict(pred=L.gblup_predict(K[np.ix_(ev, a_obs)], fit)[None, :], hp=[dict(h2_fit=fit['h2'])])
    Xa = fc.Xa_e[ma]
    grid = L._enet_alpha_grid(Xa, yo)
    models = L._enet_path_fit(Xa, yo, grid)
    out['ENET'] = dict(pred=np.vstack([m.predict(fc.Xb_e) for m in models]), hp=[dict(alpha=float(a)) for a in grid])
    ym = float(np.mean(yo))
    preds, hps = [], []
    for gm, g, Ktr, Kcr in fc.kr:
        pr, _ = L.KernelRidgePath(Ktr[np.ix_(ma, ma)], Kcr[:, ma]).path(yo - ym, L.KRR_ALPHA_GRID)
        for al, row in zip(L.KRR_ALPHA_GRID, pr):
            preds.append(row + ym)
            hps.append(dict(gamma_mult=gm, alpha=float(al)))
    out['KRR'] = dict(pred=np.vstack(preds), hp=hps)
    return out


def select_226(y, fc, fits):
    """Selection on the validation fold: lowest validation MSE over candidates and their hyperparameters."""
    yv = y[fc.va]
    m = np.isfinite(yv)
    best = None
    rec = {}
    for c in CANDS:
        P = fits[c]['pred'][:, :fc.nv]
        mse = np.array([np.mean((P[k][m] - yv[m]) ** 2) if m.any() else np.inf for k in range(len(P))])
        k = int(np.argmin(mse))
        rec[c] = dict(k=k, val_mse=float(mse[k]), hp=fits[c]['hp'][k], test_pred=fits[c]['pred'][k, fc.nv:])
        if best is None or rec[c]['val_mse'] < rec[best]['val_mse']:
            best = c
    return best, rec


def final_fit(y, dev, blind, G, K, seed=SEED):
    """Final procedure on all development lines: inner 5-fold CV selection (candidate and hyperparameters),
    refit on all development lines, predict the blind lines. y must hold NaN on the blind rows."""
    levels = L.inner_folds(np.asarray(dev), 5, seed) + [(np.asarray(dev), np.asarray(blind))]
    res = {'LIN-G': L.gblup_fit(K, y, levels),
           'ENET': L.enet_fit(L.make_feature_of_single(G), y, levels),
           'KRR': L.krr_fit(G, y, levels)}
    ok = {c: r['inner_mse'] for c, r in res.items() if np.isfinite(r.get('inner_mse', np.nan))}
    sel = min(ok, key=ok.get) if ok else 'LIN-G'
    return sel, res


def conformal_q(abs_res, level=0.90):
    r = np.asarray(abs_res, float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 10:
        return np.nan
    k = min(n, math.ceil((n + 1) * level))
    return float(np.sort(r)[k - 1])


def pooled_r2(y, p):
    return L.r2_score(y, p)
