"""A-G C learning curve for IPK canola -- server version.
Usage: python ipk_training_size_curves.py --data /work/data --lib /work --out /work/results --workers 56
"""
import os, sys, json, time, argparse
import numpy as np

for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

N_LEVELS = [50, 100, 150, 200, 250, 300, None]
N_DRAWS = 5
SEED = 20261130

_K = _T = _M = None
_DATA_DIR = _LIB_DIR = None


def _init_worker(data_dir, lib_dir):
    global _K, _T, _M
    sys.path.insert(0, lib_dir)
    sys.path.insert(0, data_dir)
    import numpy as _np
    G_maf = _np.load(os.path.join(data_dir, 'G_maf.npy')).astype(float)
    import ipk_curve_lib as _L
    _K, _nk = _L.grm(G_maf)
    _T = _np.load(os.path.join(data_dir, 'T_log2.npy')).astype(float)
    _M = _np.load(os.path.join(data_dir, 'M.npy')).astype(float)


def _fit_one(args):
    import ipk_lib as L29
    draw, n_label, train, test, inner_levels, targets = args
    k = len(targets)
    predG = np.full((len(test), k), np.nan)
    predT = np.full((len(test), k), np.nan)
    predGT = np.full((len(test), k), np.nan)
    for ci, j in enumerate(targets):
        y = _M[:, j]
        levels = inner_levels + [(train, test)]
        oof = np.full(len(train), np.nan)
        pos = {int(r): i for i, r in enumerate(train)}
        pred_test_G = None
        for li, (a, b) in enumerate(levels):
            ma = np.isfinite(y[a])
            a_obs = a[ma]
            reml = L29.REMLEigen(_K[np.ix_(a_obs, a_obs)])
            fit = reml.fit_many(y[a_obs][:, None])
            Kcross = _K[np.ix_(b, a_obs)]
            pred = L29.gblup_predict(Kcross, fit['alpha'], fit['beta0'])[:, 0]
            if li == len(levels) - 1:
                pred_test_G = pred
            else:
                oof[[pos[int(r)] for r in b]] = pred

        def lf(a, b):
            return y[a], y[b]

        def feat(li):
            a, b = levels[li]
            st = L29.feature_state(_T[a])
            cols = np.flatnonzero(st['keep'])
            if len(cols) == 0:
                cols = np.arange(_T.shape[1])
                st = dict(mean=np.zeros(_T.shape[1]), scale=np.ones(_T.shape[1]))
            return L29.feature_matrix(_T, a, st, cols), L29.feature_matrix(_T, b, st, cols)
        rt = L29.tune_predict_ridge(levels, lf, feat, want_oof=True)
        w1, w2, b0, fn = L29.nnls_intercept_stack(y[train], oof, rt['oof'])
        gt_pred = fn(pred_test_G, rt['pred'])
        predG[:, ci] = pred_test_G
        predT[:, ci] = rt['pred']
        predGT[:, ci] = gt_pred
    return draw, n_label, np.asarray(targets), test, predG, predT, predGT


def build_jobs(n_total, n_targets=154, chunk=10):
    jobs = []
    rng_master = np.random.default_rng(SEED)
    for draw in range(N_DRAWS):
        test_size = round(0.2 * n_total)
        perm = rng_master.permutation(n_total)
        test = np.sort(perm[:test_size])
        pool = np.sort(perm[test_size:])
        pool_perm = rng_master.permutation(len(pool))
        for ni, n in enumerate(N_LEVELS):
            n_eff = len(pool) if n is None else n
            train = np.sort(pool[pool_perm[:n_eff]])
            rng_inner = np.random.default_rng([SEED, draw, ni])
            order = rng_inner.permutation(len(train))
            sub = np.array_split(order, 5)
            inner = []
            for i in range(5):
                te = np.sort(train[sub[i]])
                tr = np.sort(np.concatenate([train[sub[j]] for j in range(5) if j != i]))
                inner.append((tr, te))
            n_label = 'all' if n is None else n
            for start in range(0, n_targets, chunk):
                targets = list(range(start, min(n_targets, start + chunk)))
                jobs.append((draw, n_label, train, test, inner, targets))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--lib', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=56)
    args = ap.parse_args()
    import multiprocessing as mp
    n_total = np.load(os.path.join(args.data, 'M.npy')).shape[0]
    jobs = build_jobs(n_total)
    print(f'total jobs: {len(jobs)}', flush=True)
    t0 = time.time()
    results = []
    with mp.Pool(processes=args.workers, initializer=_init_worker, initargs=(args.data, args.lib)) as pool:
        for i, res in enumerate(pool.imap_unordered(_fit_one, jobs, chunksize=1)):
            results.append(res)
            if (i + 1) % 20 == 0 or (i + 1) == len(jobs):
                print(f'{i+1}/{len(jobs)} done, {time.time()-t0:.0f}s', flush=True)
    out = {}
    for draw, n_label, targets, test, predG, predT, predGT in results:
        key = (draw, n_label)
        if key not in out:
            out[key] = dict(test=test,
                             predG=np.full((len(test), 154), np.nan),
                             predT=np.full((len(test), 154), np.nan),
                             predGT=np.full((len(test), 154), np.nan))
        out[key]['predG'][:, targets] = predG
        out[key]['predT'][:, targets] = predT
        out[key]['predGT'][:, targets] = predGT
    os.makedirs(args.out, exist_ok=True)
    dest = os.path.join(args.out, 'ipk_learning_curve_results.npz')
    tmp = dest + '.tmp.npz'
    np.savez_compressed(tmp,
                         **{f'{d}_{n}_test': v['test'] for (d, n), v in out.items()},
                         **{f'{d}_{n}_predG': v['predG'] for (d, n), v in out.items()},
                         **{f'{d}_{n}_predT': v['predT'] for (d, n), v in out.items()},
                         **{f'{d}_{n}_predGT': v['predGT'] for (d, n), v in out.items()})
    os.replace(tmp, dest)
    print('saved', dest, time.time() - t0, 's', flush=True)


if __name__ == '__main__':
    main()
