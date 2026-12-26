
"""ipk_run.py -- IPK canola atlas arms (G,T,GT) + Analysis A (T_G,T_R)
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
