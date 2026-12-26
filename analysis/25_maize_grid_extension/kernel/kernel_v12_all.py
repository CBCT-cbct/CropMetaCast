"""kernel_v12_all.py -- second-round (v1.2) rerun of the maize kernel G models in one process: nested
cross-validation (10 outer folds, in parallel), assembly of the prediction files, equivalence checks of the
nested v1.1 and v1.0 configurations against the stored per-fold checkpoints of the v1.1 run (every array:
outer-test and inner out-of-fold predictions, NNLS stack, weights, intercepts, selections), deployment
selection, check of the v1.0 deployment selection against the release models, and final fits for v1.2b and
v1.2a. Working files are written to a local scratch directory and packed into one archive at the end (the
shared file system is slow for many small files).

Usage (inside the analysis container):
  MAIZE_KERNEL_INPUTS=INPUTS python kernel_v12_all.py --scratch /tmp/mk12 --stored-out STORED_V11_OUT \\
      --release-models RELEASE_MODELS --archive OUT.tgz [--workers 10]
"""
import argparse
import os
import sys
import tarfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scratch', required=True)
    ap.add_argument('--stored-out', required=True)
    ap.add_argument('--release-models', required=True)
    ap.add_argument('--archive', required=True)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--tolerance', type=float, default=1e-10)
    a = ap.parse_args()
    os.makedirs(a.scratch, exist_ok=True)
    os.environ['MAIZE_KERNEL_OUT'] = a.scratch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import multiprocessing as mp
    import numpy as np
    import kernel_nested as kn
    import kernel_deploy as kd
    from kernel_models import GridPlan, write_json, log, SCHEMES, load_setup, SETUP

    names = ('v1.2b', 'v1.2a', 'v1.1', 'v1.0')
    plan = GridPlan(names)
    write_json(kn.OUT / 'grids.json', plan.describe())
    d = load_setup()
    jobs = [(s, k) for s in SCHEMES for k in range(5)]
    with mp.get_context('fork').Pool(min(a.workers, len(jobs))) as pool:
        pool.starmap(kn.fit_fold, [(d, s, k, plan) for s, k in jobs])
    log('all folds fitted')
    # equivalence of the nested v1.1 / v1.0 configurations with the stored v1.1 run (same checkpoint layout)
    worst, mism = {}, []
    for s, k in jobs:
        new = dict(np.load(kn.OUT / f'checkpoints/nested/{s}_{k}.npz', allow_pickle=False))
        old = dict(np.load(os.path.join(a.stored_out, 'checkpoints', 'nested', f'{s}_{k}.npz'), allow_pickle=False))
        for key in sorted(old):
            if not (key.startswith('v1_1__') or key.startswith('v1_0__') or key in ('train', 'test', 'y_train', 'y_test')):
                continue
            if key.endswith('selections_json'):
                ok = str(new[key]) == str(old[key])
                if not ok:
                    import json
                    sa, sb = json.loads(str(new[key])), json.loads(str(old[key]))
                    dm = max(abs(x['inner_mse'] - y['inner_mse']) for fa, fb in zip(sa, sb) for x, y in zip(fa, fb))
                    same_choice = all(x['alpha'] == y['alpha'] and x['h'] == y['h'] for fa, fb in zip(sa, sb) for x, y in zip(fa, fb))
                    ok = same_choice and dm <= a.tolerance
                    worst[key.split('__')[0] + '__selections_inner_mse'] = max(worst.get(key.split('__')[0] + '__selections_inner_mse', 0.0), dm)
                if not ok:
                    mism.append(dict(fold=f'{s}_{k}', key=key))
                continue
            x, y = np.asarray(new[key], float), np.asarray(old[key], float)
            if x.shape != y.shape:
                mism.append(dict(fold=f'{s}_{k}', key=key, issue='shape')); continue
            both = np.isnan(x) & np.isnan(y)
            dd = float(np.max(np.abs(np.where(both, 0.0, x - y)))) if x.size else 0.0
            worst[key] = max(worst.get(key, 0.0), dd)
            if not dd <= a.tolerance:
                mism.append(dict(fold=f'{s}_{k}', key=key, max_abs_diff=dd))
    write_json(kn.OUT / 'verify_nested_vs_stored_v1_1_run.json',
               dict(stored=a.stored_out, tolerance=a.tolerance, folds=len(jobs), worst=worst, n_mismatches=len(mism),
                    mismatches=mism[:500], passed=not mism))
    log(f'nested v1.1/v1.0 vs stored v1.1 run: mismatches {len(mism)}, worst {max(worst.values()) if worst else 0.0}')
    for nm in names:
        kn.assemble(d, nm)
    log('prediction files assembled')
    import json
    targets = json.loads((SETUP / 'deployment_targets.json').read_text())['targets']
    sels = kd.select_full_multi(d, targets, plan)
    kd.verify_release(sels['v1.0'], targets, a.release_models)
    for nm in ('v1.2b', 'v1.2a'):
        kd.final_fit(d, targets, sels[nm], nm)
        write_json(kn.OUT / f'{nm}/COMPLETED.json', dict(grids=plan.describe(), release_targets=targets))
    log('deployment fits saved')
    tmp = a.archive + '.tmp'
    with tarfile.open(tmp, 'w:gz') as tf:
        tf.add(a.scratch, arcname='maize_kernel_v12')
    os.replace(tmp, a.archive)
    log('archive written: ' + a.archive)


if __name__ == '__main__':
    main()
