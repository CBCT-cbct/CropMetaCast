"""stack_rerun_worker.py -- rerun the model panel (all six families + NNLS STACK) for the
9 panel units whose STACK was built on the uncentred-label KRR (deviation D5b), with the
current family_panel_models.py (KRR fitted on training-mean-centred labels), the SAME outer folds,
inner folds (seed 20261130), family grids, seeds and NNLS stacker as the original run.
Nothing in family_panel_run.py / family_panel_models.py / family_panel_lib.py is modified; this file only imports them.

New relative to the original run: the inner out-of-fold predictions of every family and the
STACK weights are persisted, so the stack can be audited.

ENET convergence settings follow deviation D3: units that originally ran with the ORIGINAL
settings (tol 2e-3, max_iter 2000) use them again; units that ran with the loosened settings
(tol 1e-2, max_iter 600, the current file default) use those.

Work queue: tasks.tsv lines "task_id dataset layer fold targets(comma) enet_mode". Several
worker processes (on PBS nodes and/or mgt) claim tasks atomically through claims/<task_id>.
"""
from __future__ import annotations
import os, sys, json, time, socket, argparse, traceback
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np

SCRIPTS = '/work/scripts'
sys.path.insert(0, SCRIPTS)
import family_panel_run as R      # noqa: E402
import family_panel_models as M   # noqa: E402

_ENET_ORIG_FN = M._enet_path_fit
ENET_SETTINGS = {'orig': dict(max_iter=2000, tol=2e-3), 'loose': dict(max_iter=600, tol=1e-2)}


def set_enet(mode):
    s = ENET_SETTINGS[mode]

    def _fit(Xobs, yobs, grid_desc, l1_ratio, max_iter=None, tol=None):
        return _ENET_ORIG_FN(Xobs, yobs, grid_desc, l1_ratio, max_iter=s['max_iter'], tol=s['tol'])
    M._enet_path_fit = _fit


_DS = {}


def get_ds(name):
    if name not in _DS:
        _DS.clear()
        _DS[name] = R.get_dataset(name, data_dir='/work/data')
    return _DS[name]


def log(**kw):
    kw['t'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()); kw['pid'] = os.getpid(); kw['host'] = socket.gethostname()
    print(json.dumps(kw), flush=True)


def run_task(tid, dataset, layer, fold, targets, enet, outdir):
    set_enet(enet)
    ds = get_ds(dataset)
    t0 = time.time()
    results, levels, elapsed = R.run_unit(ds, layer, fold, target_idx=targets, tag=fold)
    a, b = levels[-1]
    fams = ['LIN', 'ENET', 'RF', 'GBM', 'KRR', 'MLP']
    arrs = dict(train_rows=np.asarray(a), test_rows=np.asarray(b), target_idx=np.asarray(targets))
    for f in fams + ['STACK']:
        arrs[f + '_pred'] = np.vstack([np.asarray(results[f][t]['pred'], float) for t in targets])
    for f in fams:
        arrs[f + '_oof'] = np.vstack([np.asarray(results[f][t]['oof'], float) for t in targets])
        arrs[f + '_inner_mse'] = np.array([float(results[f][t].get('inner_mse', np.nan)) for t in targets])
    arrs['STACK_weights'] = np.vstack([np.asarray(results['STACK'][t]['weights'], float) for t in targets])
    assert results['STACK'][targets[0]]['families'] == fams, results['STACK'][targets[0]]['families']
    krr = [dict(gamma=float(results['KRR'][t]['gamma']), alpha=float(results['KRR'][t]['alpha'])) for t in targets]
    tmp = os.path.join(outdir, tid + '.tmp.npz')
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, os.path.join(outdir, tid + '.npz'))
    with open(os.path.join(outdir, tid + '.json'), 'w') as fh:
        json.dump(dict(task=tid, dataset=dataset, layer=layer, fold=fold, targets=targets, enet=enet,
                       enet_settings=ENET_SETTINGS[enet], krr=krr, elapsed_s=time.time() - t0,
                       host=socket.gethostname()), fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/work/stackfix_20261125')
    ap.add_argument('--tasks', default='tasks.tsv')
    ap.add_argument('--only', default=None, help='comma list of task ids (pilot)')
    args = ap.parse_args()
    root = args.root
    outdir, claims = os.path.join(root, 'out'), os.path.join(root, 'claims')
    os.makedirs(outdir, exist_ok=True); os.makedirs(claims, exist_ok=True)
    lines = [l.split() for l in open(os.path.join(root, args.tasks)) if l.strip() and not l.startswith('#')]
    only = set(args.only.split(',')) if args.only else None
    n_done = 0
    for tid, dataset, layer, fold, targets, enet in lines:
        if only and tid not in only:
            continue
        if os.path.exists(os.path.join(outdir, tid + '.npz')):
            continue
        try:
            fd = os.open(os.path.join(claims, tid), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, ('%s %d\n' % (socket.gethostname(), os.getpid())).encode()); os.close(fd)
        except FileExistsError:
            continue
        t0 = time.time()
        try:
            run_task(tid, dataset, layer, int(fold), [int(x) for x in targets.split(',')], enet, outdir)
            n_done += 1
            log(msg='task done', task=tid, secs=round(time.time() - t0, 1))
        except Exception:
            log(msg='task FAILED', task=tid, err=traceback.format_exc()[-2000:])
            with open(os.path.join(root, 'failed_' + tid + '.txt'), 'w') as fh:
                fh.write(traceback.format_exc())
    log(msg='worker exit', n_done=n_done)


if __name__ == '__main__':
    main()
