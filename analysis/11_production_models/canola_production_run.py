"""canola_production_run.py -- canola production driver. One dataset per invocation (ipk or
ripr_leaf). Builds the 16 outer-split tasks (5-fold random x2 repeats + 5-fold genetic once
+ 1 final-production refit), fans out (outer_split, target) work units across a
multiprocessing.Pool, and writes one result file per outer split.

Usage: python canola_production_run.py --data DATA.npz --meta META.json --out OUTDIR --ncpus N
         [--targets 0,1,2 | all] [--splits all | random_rep0_fold0,...,final] [--include-krr]
         [--grid-config v1.1] [--verify-config v1.0 [v1.1 ...] --reference-dir STORED_RUN_DIR [...]]

--grid-config: hyperparameter grids (canola_production_lib.GRID_CONFIGS): "v1.1" (default, the
corrected production grids), "v1.0" (the v1.0 release grids) or "v1.2a"/"v1.2b" (second-round edge
extension). --verify-config evaluates one or more nested configurations in the same pass (each stored in
every result under 'verify'); --reference-dir gives stored runs (<split>.pkl files) of the first verify
configurations, in the same order: every (split, target) is compared with its reference -- selected family,
inner-CV MSE of every family and outer-test predictions, tolerance --tolerance -- and all mismatches are
written to OUTDIR/verify.json (first pair) and OUTDIR/verify_<config>.json (further pairs).
Inner folds: seed (20261133, crc32(split name) % 100000 + 1), unchanged.
"""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'   # pinned (plain assignment): single-threaded BLAS in every worker
import hashlib
import sys
import json
import time
import pickle
import zlib
import argparse
import numpy as np
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import canola_production_lib as L

SEED = 20261133

_DATA = {}


def _init_worker(data_path, include_krr=False, names=('v1.1',)):
    global _DATA
    z = np.load(data_path)
    G, T, M = z['G'].astype(float), z['T'].astype(float), z['M'].astype(float)
    K_G = L.grm(G)
    K_T, _ = L.linear_kernel_global(T)
    _DATA = dict(G=G, T=T, M=M, K_G=K_G, K_T=K_T, include_krr=bool(include_krr), plan=L.GridPlan(names))


def build_outer_splits(n, K_G):
    splits = {}
    for rep in (0, 1):
        for fi, (tr, te) in enumerate(L.random_folds(n, k=5, seed=SEED + rep)):
            splits[f'random_rep{rep}_fold{fi}'] = (tr, te)
    for fi, (tr, te) in enumerate(L.genetic_folds(K_G, k=5, seed=SEED)):
        splits[f'genetic_fold{fi}'] = (tr, te)
    all_idx = np.arange(n)
    splits['final'] = (all_idx, all_idx)
    return splits


def _one_task(args):
    split_name, target_idx, train_idx, test_idx = args
    y = _DATA['M'][:, target_idx]
    plan = _DATA['plan']
    # deterministic offset (NOT Python's randomized str hash, which is salted per process and
    # would silently change the inner-fold partition between reruns/shards for the same split)
    split_offset = zlib.crc32(split_name.encode('utf-8')) % 100000
    inner = L.inner_folds(train_idx, k=5, seed=SEED, fold_offset=split_offset)
    levels = inner + [(train_idx, test_idx)]
    t0 = time.time()
    try:
        multi = L.fit_target_multi(y, _DATA['G'], _DATA['T'], _DATA['K_G'], _DATA['K_T'], levels, plan,
                                   include_krr=_DATA.get('include_krr', False))
        err = None
    except Exception as e:  # noqa: BLE001 -- record and keep going, never silently drop a target
        multi, err = None, f'{type(e).__name__}: {e}'
    dt = time.time() - t0
    out = dict(split=split_name, target_idx=int(target_idx), dt=dt, error=err, grid_config=plan.primary)
    if err is None:
        results, best = multi[plan.primary]
        out['best'] = best
        out['inner_mse'] = {k: v['inner_mse'] for k, v in results.items()}
        out['pred'] = results[best]['pred']
        out['candidate_parameters'] = {k: L.candidate_hyperparameters(k, v) for k, v in results.items()}
        out['verify'] = {}
        for nm in plan.names[1:]:
            r_v, b_v = multi[nm]
            out['verify'][nm] = dict(best=b_v, inner_mse={k: v['inner_mse'] for k, v in r_v.items()},
                                     pred=r_v[b_v]['pred'],
                                     candidate_parameters={k: L.candidate_hyperparameters(k, v) for k, v in r_v.items()})
        if split_name == 'final':
            # keep everything needed to deploy the selected family
            out['full_results'] = results
    return out


def verify_against(results_by_split, ref_dir, vname, tol):
    mism, n_checked, max_mse, max_pred = [], 0, 0.0, 0.0
    for sname, res_t in results_by_split.items():
        with open(os.path.join(ref_dir, f'{sname}.pkl'), 'rb') as f:
            ref = pickle.load(f)['results']
        for ti, res in res_t.items():
            old = ref.get(ti) or ref.get(int(ti))
            if res.get('error') or old is None or old.get('error'):
                mism.append(dict(split=sname, target=int(ti), kind='missing_or_error'))
                continue
            new = res['verify'][vname]
            n_checked += 1
            if new['best'] != old['best']:
                mism.append(dict(split=sname, target=int(ti), kind='selected', new=new['best'], stored=old['best']))
            for fam, v_old in old['inner_mse'].items():
                v_new = new['inner_mse'].get(fam)
                d = abs(v_new - v_old) if v_new is not None else np.inf
                max_mse = max(max_mse, float(d))
                if not d <= tol:
                    mism.append(dict(split=sname, target=int(ti), kind='inner_mse', family=fam, new=v_new, stored=v_old))
            d = float(np.max(np.abs(np.asarray(new['pred'], float) - np.asarray(old['pred'], float))))
            max_pred = max(max_pred, d)
            if not d <= tol:
                mism.append(dict(split=sname, target=int(ti), kind='prediction', max_abs_diff=d))
    return dict(config=vname, reference=ref_dir, tolerance=tol, checked=n_checked,
                selection_differences=sum(1 for m in mism if m['kind'] == 'selected'),
                max_abs_inner_mse_diff=max_mse, max_abs_prediction_diff=max_pred,
                n_mismatches=len(mism), mismatches=mism[:5000], passed=len(mism) == 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--meta', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ncpus', type=int, default=4)
    ap.add_argument('--targets', default='all')
    ap.add_argument('--splits', default='all')
    ap.add_argument('--include-krr', action='store_true',
                    help='Add panel-admitted RBF KRR (G layer only) as a 7th candidate family. '
                         'Only for units the panel admitted it for (IPK canola G); never set for RIPR.')
    ap.add_argument('--grid-config', default='v1.1', choices=sorted(L.GRID_CONFIGS))
    ap.add_argument('--verify-config', nargs='*', default=[], choices=sorted(L.GRID_CONFIGS),
                    help='nested configurations evaluated in the same pass (stored in every result under verify)')
    ap.add_argument('--reference-dir', nargs='*', default=[],
                    help='stored runs of the first verify configurations, in the same order (compared value by value)')
    ap.add_argument('--tolerance', type=float, default=1e-10)
    args = ap.parse_args()

    with open(args.meta, encoding='utf-8') as f:
        meta = json.load(f)
    n, n_targets = meta['n'], meta['n_targets']
    os.makedirs(args.out, exist_ok=True)
    names = (args.grid_config,) + tuple(args.verify_config)

    z = np.load(args.data)
    K_G = L.grm(z['G'].astype(float))
    all_splits = build_outer_splits(n, K_G)
    split_names = list(all_splits.keys()) if args.splits == 'all' else args.splits.split(',')
    target_idx_list = list(range(n_targets)) if args.targets == 'all' else [int(x) for x in args.targets.split(',')]

    tasks = []
    for sname in split_names:
        tr, te = all_splits[sname]
        for ti in target_idx_list:
            tasks.append((sname, ti, tr, te))
    print(json.dumps(dict(stage='start', n_tasks=len(tasks), n_splits=len(split_names),
                          n_targets=len(target_idx_list), ncpus=args.ncpus, grids=list(names))))
    sys.stdout.flush()

    code_sha = {os.path.basename(p): hashlib.sha256(open(p, 'rb').read()).hexdigest()
                for p in (os.path.abspath(__file__), os.path.join(HERE, 'canola_production_lib.py'))}
    t_start = time.time()
    results_by_split = {s: {} for s in split_names}
    done = 0
    with mp.Pool(processes=args.ncpus, initializer=_init_worker,
                 initargs=(args.data, args.include_krr, names)) as pool:
        for res in pool.imap_unordered(_one_task, tasks, chunksize=1):
            results_by_split[res['split']][res['target_idx']] = res
            done += 1
            if done % 25 == 0 or done == len(tasks):
                elapsed = time.time() - t_start
                print(json.dumps(dict(stage='progress', done=done, total=len(tasks),
                                      elapsed_s=round(elapsed, 1),
                                      eta_s=round(elapsed / done * (len(tasks) - done), 1))))
                sys.stdout.flush()

    for sname in split_names:
        tr, te = all_splits[sname]
        payload = dict(split=sname, train_idx=tr, test_idx=te, results=results_by_split[sname],
                       grid_config=names[0], grids=L.GridPlan(names).describe(), code_sha256=code_sha)
        with open(os.path.join(args.out, f'{sname}.pkl'), 'wb') as f:
            pickle.dump(payload, f, protocol=4)
    verification = None
    all_ver = []
    for vi, (vname, ref_dir) in enumerate(zip(args.verify_config, args.reference_dir)):
        ver = verify_against(results_by_split, ref_dir, vname, args.tolerance)
        all_ver.append(ver)
        with open(os.path.join(args.out, 'verify.json' if vi == 0 else f'verify_{vname}.json'), 'w') as f:
            json.dump(ver, f, indent=1)
        print(json.dumps({k: v for k, v in ver.items() if k != 'mismatches'}))
        if vi == 0:
            verification = ver
        else:
            verification = dict(verification, **{f'also_{vname}': {k: v for k, v in ver.items() if k != 'mismatches'}})
    n_err = sum(1 for s in results_by_split.values() for r in s.values() if r.get('error'))
    failed = [v['config'] for v in all_ver if not v['passed']]
    status = 'TASK_ERRORS' if n_err else ('VERIFY_FAILED' if failed else 'COMPLETE')
    with open(os.path.join(args.out, 'DONE.json' if status == 'COMPLETE' else 'FAILED.json'), 'w') as f:
        json.dump(dict(status=status, n_task_errors=n_err, failed_verify=failed, code_sha256=code_sha,
                       n_tasks=len(tasks), wall_s=round(time.time() - t_start, 1),
                       splits=split_names, n_targets=len(target_idx_list), include_krr=args.include_krr,
                       grid_config=names[0], verify_config=list(args.verify_config),
                       verification=None if verification is None else
                       {k: v for k, v in verification.items() if k != 'mismatches'}), f)
    print(json.dumps(dict(stage='complete', status=status, wall_s=round(time.time() - t_start, 1))))
    if status != 'COMPLETE':
        sys.exit(4)


if __name__ == '__main__':
    main()
