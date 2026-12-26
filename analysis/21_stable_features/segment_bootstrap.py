"""segment_bootstrap.py -- track A bootstrap stability rule, ported to canola
(IPK T-arm or RIPR T-arm), parallelised across targets via multiprocessing (one PBS
job per outer fold; --nworkers worker processes, each single BLAS thread).
See module docstring in the original single-process version for the statistical
definition (Ward-50 cluster bootstrap, B=200, fixed per-target-fold ridge fraction
tuned once via the existing inner-CV code, top-200 membership frequency f
and sign-consistency c per gene, aggregated over outer folds downstream).
"""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import sys, json, time, argparse
import numpy as np
import multiprocessing as mp
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ipk_lib as L

TOP_K = 200
B_STAB_DEFAULT = 200

_X = _Y = _K = _CLUSTERS = _TR = _TE = _FOLD = _BSTAB = None


def ward50_clusters(K, n_clusters=50):
    n = K.shape[0]
    d = 1.0 - K / np.sqrt(np.outer(np.diag(K), np.diag(K)))
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0.0)
    d[d < 0] = 0.0
    Z = linkage(squareform(d, checks=False), method='ward')
    nc = min(n_clusters, n // 2)
    return fcluster(Z, t=nc, criterion='maxclust')


def ridge_beta_weighted(Xa_std_fixed, cols, y, resample_idx, frac):
    Xa = Xa_std_fixed[:, cols]
    mean = Xa.mean(axis=0)
    a = Xa - mean
    energy = np.mean(np.sum(a * a, axis=1))
    a = a / np.sqrt(energy)
    ar = a[resample_idx]
    yr = y[resample_idx]
    m_ = ar.mean(axis=0)
    ar = ar - m_
    N, p = ar.shape
    yv = yr - float(np.mean(yr))
    if p >= N:
        v, U = np.linalg.eigh(ar @ ar.T)
        proj = U.T @ yv
        dual_alpha = U @ (proj / (np.maximum(v, 0) + N * frac))
        beta = ar.T @ dual_alpha
    else:
        v, U = np.linalg.eigh(ar.T @ ar)
        proj = U.T @ (ar.T @ yv)
        dual_alpha = proj / (np.maximum(v, 0) + N * frac)
        beta = ar @ (U @ dual_alpha)
    full = np.zeros(Xa_std_fixed.shape[1])
    full[cols] = beta
    return full


def _init_worker(data, fold, bstab):
    global _X, _Y, _K, _CLUSTERS, _TR, _TE, _FOLD, _BSTAB
    _X = np.load(os.path.join(data, _init_worker.xfile)).astype(float)
    _Y = np.load(os.path.join(data, _init_worker.yfile)).astype(float)
    with open(os.path.join(data, 'lines.json'), encoding='utf-8') as f:
        lines = json.load(f)
    n = len(lines)
    if _init_worker.dataset == 'ipk':
        G = np.load(os.path.join(data, 'G_maf.npy')).astype(float)
        _K = L.grm(G)
        folds = L.random_folds(n, k=5, seed=20261129)
    else:
        with open(os.path.join(data, 'design.json'), encoding='utf-8') as f:
            design = json.load(f)
        folds = [(np.asarray(p['train'], int), np.asarray(p['test'], int)) for p in design['partitions']['random']]
        _K = np.load(os.path.join(data, 'K.npy')).astype(float)
    _CLUSTERS = ward50_clusters(_K, 50)
    _TR, _TE = folds[fold]
    _FOLD = fold
    _BSTAB = bstab


def _one_target(j):
    y = _Y[:, j]
    ma = np.isfinite(y[_TR])
    tr_obs = _TR[ma]
    cl_obs = _CLUSTERS[tr_obs]
    distinct_j = np.unique(cl_obs)
    pos_j = {cc: np.flatnonzero(cl_obs == cc) for cc in distinct_j}

    inner = L.inner_folds(_TR, k=5, seed=20261129, fold_offset=_FOLD)
    levels = inner + [(_TR, _TE)]

    def lf(a, b):
        return y[a], y[b]

    def feat(li):
        a_idx, b_idx = levels[li]
        st_li = L.feature_state(_X[a_idx])
        cols_li = np.flatnonzero(st_li['keep'])
        if len(cols_li) == 0:
            cols_li = np.arange(_X.shape[1]); st_li = dict(mean=np.zeros(_X.shape[1]), scale=np.ones(_X.shape[1]))
        return L.feature_matrix(_X, a_idx, st_li, cols_li), L.feature_matrix(_X, b_idx, st_li, cols_li)

    tuned = L.tune_predict_ridge(levels, lf, feat, want_oof=False)
    frac = float(tuned['frac'])

    st = L.feature_state(_X[tr_obs])
    cols = np.flatnonzero(st['keep'])
    if len(cols) == 0:
        cols = np.arange(_X.shape[1]); st = dict(mean=np.zeros(_X.shape[1]), scale=np.ones(_X.shape[1]))
    Xa_std = L.feature_matrix(_X, tr_obs, st, np.arange(_X.shape[1]))

    full_idx = np.arange(len(tr_obs))
    beta_full = ridge_beta_weighted(Xa_std, cols, y[tr_obs], full_idx, frac)
    order_full = np.argsort(-np.abs(beta_full))
    top200_full = order_full[:TOP_K]
    sign_full = np.sign(beta_full)

    rng = np.random.default_rng((20261129 + 10 * _FOLD) ^ (j * 7919 + 104729))
    freq = np.zeros(_X.shape[1], dtype=np.int32)
    sign_match = np.zeros(_X.shape[1], dtype=np.int32)
    ndist = len(distinct_j)
    for b in range(_BSTAB):
        draws = rng.integers(0, ndist, size=ndist)
        counts = np.bincount(draws, minlength=ndist)
        idx_list = [np.repeat(pos_j[cc], counts[ci]) for ci, cc in enumerate(distinct_j) if counts[ci] > 0]
        resample_idx = np.concatenate(idx_list) if idx_list else np.arange(len(tr_obs))
        beta_b = ridge_beta_weighted(Xa_std, cols, y[tr_obs], resample_idx, frac)
        top_b = np.argsort(-np.abs(beta_b))[:TOP_K]
        freq[top_b] += 1
        sign_match += (np.sign(beta_b) == sign_full).astype(np.int32)

    f_freq = freq / _BSTAB
    c_sign = sign_match / _BSTAB
    keep_report = np.flatnonzero(f_freq >= 0.5)
    return j, dict(
        f_freq=f_freq[keep_report].astype(np.float32).tolist(),
        c_sign=c_sign[keep_report].astype(np.float32).tolist(),
        gene_idx=keep_report.astype(np.int32).tolist(),
        sign_full=sign_full[keep_report].astype(np.int8).tolist(),
        top200_full=top200_full.tolist(),
        frac=frac,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--t0', type=int, required=True)
    ap.add_argument('--t1', type=int, required=True)
    ap.add_argument('--xfile', default='T_log2.npy')
    ap.add_argument('--yfile', default='M.npy')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--bstab', type=int, default=B_STAB_DEFAULT)
    ap.add_argument('--nworkers', type=int, default=4)
    args = ap.parse_args()

    _init_worker.xfile = args.xfile
    _init_worker.yfile = args.yfile
    _init_worker.dataset = args.dataset

    with open(os.path.join(args.data, args.yfile.replace('Y.npy', 'Y.npy')), 'rb') as f:
        pass
    Yshape1 = np.load(os.path.join(args.data, args.yfile), mmap_mode='r').shape[1]
    targets = list(range(args.t0, min(args.t1, Yshape1)))

    t0 = time.time()
    results = {}
    with mp.Pool(processes=args.nworkers, initializer=_init_worker, initargs=(args.data, args.fold, args.bstab)) as pool:
        for j, res in pool.imap_unordered(_one_target, targets, chunksize=1):
            results[str(j)] = res
            print(json.dumps(dict(stage='target_done', j=j, elapsed=time.time() - t0)), flush=True)

    os.makedirs(args.out, exist_ok=True)
    dest = os.path.join(args.out, f'{args.dataset}_boot_fold{args.fold}_t{args.t0}_{args.t1}.json')
    with open(dest + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(results, f)
    os.replace(dest + '.tmp', dest)
    print(json.dumps(dict(stage='shard_complete', fold=args.fold, t0=args.t0, t1=args.t1, elapsed=time.time() - t0)))


if __name__ == '__main__':
    main()
