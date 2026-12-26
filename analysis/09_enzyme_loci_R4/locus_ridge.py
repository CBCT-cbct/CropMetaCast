"""locus_ridge.py -- canola IPK T-arm standardised ridge coefficients,
one outer fold per invocation. Reuses ipk_lib.py (grm, REMLEigen, random_folds,
inner_folds, feature_state, feature_matrix, GRID_FRACTIONS) verbatim; caches the
target-independent part of the dual-ridge eigendecomposition by exact finite-row
mask per (level), since T has no missing values and only M (labels) does.
Validated locally against ipk_lib.tune_predict_ridge/DualRidgePath bit-for-bit
(max|beta diff|=0 on held-out targets) before porting here.
"""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import sys, json, time, argparse
import numpy as np
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ipk_lib as L


class LevelPrep:
    __slots__ = ("a_full", "b_full")
    def __init__(self, Xa, Xb):
        mean = Xa.mean(axis=0)
        a, b = Xa - mean, Xb - mean
        energy = np.mean(np.sum(a * a, axis=1))
        self.a_full = a / np.sqrt(energy)
        self.b_full = b / np.sqrt(energy)


def eigh_cache_get(cache, key, a_full, mask):
    if key in cache:
        return cache[key]
    if len(cache) >= 300:
        cache.popitem(last=False)
    a = a_full[mask]
    m_ = a.mean(axis=0)
    a = a - m_
    N, p = a.shape
    if p >= N:
        v, U = np.linalg.eigh(a @ a.T)
        wide = True
    else:
        v, U = np.linalg.eigh(a.T @ a)
        wide = False
    entry = dict(a=a, v=np.maximum(v, 0), U=U, N=N, wide=wide)
    cache[key] = entry
    return entry


def fast_ridge_fold(T, M, tr, te, fold_idx, seed=20261129):
    inner = L.inner_folds(tr, k=5, seed=seed, fold_offset=fold_idx)
    levels = inner + [(tr, te)]
    nlev = len(levels)
    grid = L.GRID_FRACTIONS

    level_prep, level_cols, level_rows = [], [], []
    for a_idx, b_idx in levels:
        st = L.feature_state(T[a_idx])
        cols = np.flatnonzero(st['keep'])
        if len(cols) == 0:
            cols = np.arange(T.shape[1]); st = dict(mean=np.zeros(T.shape[1]), scale=np.ones(T.shape[1]))
        Xa = L.feature_matrix(T, a_idx, st, cols)
        Xb = L.feature_matrix(T, b_idx, st, cols)
        level_prep.append(LevelPrep(Xa, Xb))
        level_cols.append(cols)
        level_rows.append((a_idx, b_idx))

    caches = [OrderedDict() for _ in range(nlev)]
    ntgt = M.shape[1]
    out_frac = np.full(ntgt, np.nan)
    out_beta = [None] * ntgt

    for j in range(ntgt):
        y = M[:, j]
        loss = np.zeros(len(grid)); count = 0
        for li in range(nlev - 1):
            a_idx, b_idx = level_rows[li]
            ya, yb = y[a_idx], y[b_idx]
            ma, mb = np.isfinite(ya), np.isfinite(yb)
            if ma.sum() < 3 or not mb.any():
                raise ValueError('insufficient inner labels')
            prep = level_prep[li]
            dec = eigh_cache_get(caches[li], ma.tobytes(), prep.a_full, ma)
            yv = ya[ma] - float(np.mean(ya[ma]))
            if dec['wide']:
                proj = dec['U'].T @ yv
                cross = (prep.b_full @ dec['a'].T) @ dec['U']
            else:
                proj = dec['U'].T @ (dec['a'].T @ yv)
                cross = prep.b_full @ (dec['a'] @ dec['U'])
            denom = dec['v'][:, None] + dec['N'] * grid[None, :]
            P = (float(np.mean(ya[ma])) + cross @ (proj[:, None] / denom)).T
            loss += np.sum((P[:, mb] - yb[mb]) ** 2, axis=1)
            count += int(mb.sum())
        j_best = int(np.argmin(loss))
        frac = float(grid[j_best])
        a_idx, b_idx = level_rows[-1]
        ya = y[a_idx]; ma = np.isfinite(ya)
        prep = level_prep[-1]
        dec = eigh_cache_get(caches[-1], ma.tobytes(), prep.a_full, ma)
        yv = ya[ma] - float(np.mean(ya[ma]))
        if dec['wide']:
            proj = dec['U'].T @ yv
            dual_alpha = dec['U'] @ (proj / (dec['v'] + dec['N'] * frac))
            beta_scaled = dec['a'].T @ dual_alpha
        else:
            proj = dec['U'].T @ (dec['a'].T @ yv)
            dual_alpha = proj / (dec['v'] + dec['N'] * frac)
            beta_scaled = dec['a'] @ (dec['U'] @ dual_alpha)
        full_beta = np.zeros(T.shape[1])
        full_beta[level_cols[-1]] = beta_scaled
        out_frac[j] = frac
        out_beta[j] = full_beta
    return out_frac, out_beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--topfrac', type=float, default=0.01)
    args = ap.parse_args()

    T = np.load(os.path.join(args.data, 'T_log2.npy')).astype(float)
    M = np.load(os.path.join(args.data, 'M.npy')).astype(float)
    with open(os.path.join(args.data, 'lines.json'), encoding='utf-8') as f:
        lines = json.load(f)
    n = len(lines)
    folds = L.random_folds(n, k=5, seed=20261129)
    tr, te = folds[args.fold]

    t0 = time.time()
    fracs, betas = fast_ridge_fold(T, M, tr, te, args.fold)
    elapsed = time.time() - t0

    ntgt = M.shape[1]
    p = T.shape[1]
    k_top = max(1, int(round(args.topfrac * p)))
    top_idx = np.zeros((ntgt, k_top), dtype=np.int32)
    top_val = np.zeros((ntgt, k_top), dtype=np.float32)
    for j in range(ntgt):
        order = np.argsort(-np.abs(betas[j]))[:k_top]
        top_idx[j] = order
        top_val[j] = betas[j][order].astype(np.float32)

    os.makedirs(args.out, exist_ok=True)
    dest = os.path.join(args.out, f'ridge_fold_{args.fold}.npz')
    np.savez_compressed(dest + '.tmp.npz', frac=fracs, top_idx=top_idx, top_val=top_val,
                         fold=args.fold, k_top=k_top, elapsed=elapsed)
    os.replace(dest + '.tmp.npz', dest)
    print(json.dumps(dict(stage='fold_complete', fold=args.fold, elapsed=elapsed, k_top=k_top)))


if __name__ == '__main__':
    main()
