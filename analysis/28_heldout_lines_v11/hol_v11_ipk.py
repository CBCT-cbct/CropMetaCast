"""hol_v11_ipk.py -- IPK held-out-line test of the canola production procedure with the final grid of release v1.1 (v1.3a).

Same design as tasks/hol/code/hol_run.py `tool` (2026-11-20): development lines only; outer random 5-fold x 2 on the
development lines (random_folds seed 20261133 + rep, positions mapped to development lines) for the CV+ q90, then the
final refit on all development lines predicting the held-out lines; inner folds inner_folds(train, seed 20261133,
fold_offset = crc32(split name) % 100000), all seven families including KRR. Candidates are fitted by the production
code of the corrected run (fixkit canola_production_lib.fit_target_multi) with the final grid v1.3a and the nested v1.0
grid in one pass; the nested v1.0 results are compared value by value with the stored held-out run (gate).

Commands (container: /work = tasks/cmcfix, /audit = cmc_audit_20261201; /hol = tasks/hol only for `gate`):
  seed SEED NPROC     all (split, target) tasks of one seed
  gate SEED           nested v1.0 against /hol/out/tool/IPK_tool_s<SEED>.pkl
  assemble            frozen tool_dev / tool_heldout_predictions CSVs for v1.3a and v1.0 (CV+ q90 as hol_run.py)
  evaluate            held-out per-metabolite metrics (constant predictions scored r = 0)
"""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, json, time, pickle, hashlib, zlib
import multiprocessing as mp
import numpy as np
import pandas as pd

F = '/work/fixkit/analysis/11_production_models'
sys.path.insert(0, F)
import canola_production_lib as L     # noqa: E402

OUT = '/work/out/hol_v11'
IN = OUT + '/in'
DATA = '/audit/canola/data/ipk/ipk_data.npz'
HOLT = '/hol/out/tool'
SEED = 20261133
FINAL = 'v1.3a'
SEEDS = [20261120 + i for i in range(11)]
MAIN_SEED = 20261120


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def log(msg, **kw):
    os.makedirs(OUT + '/logs', exist_ok=True)
    rec = json.dumps(dict(t=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), pid=os.getpid(), msg=msg, **kw), default=str)
    with open(OUT + '/logs/driver_log_ipk.jsonl', 'a') as f:
        f.write(rec + '\n')
    print(rec, flush=True)


def sets(seed):
    sp = pd.read_csv(IN + '/splits/IPK_seed%d.csv' % seed, dtype={'line_id': str})
    return np.flatnonzero(sp.set == 'heldout'), np.flatnonzero(sp.set == 'development'), sp.line_id.tolist()


def splits(seed):
    H, dev, _ = sets(seed)
    sp = {}
    for rep in (0, 1):
        for fi, (tr, te) in enumerate(L.random_folds(len(dev), k=5, seed=SEED + rep)):
            sp['random_rep%d_fold%d' % (rep, fi)] = (dev[tr], dev[te])
    sp['final'] = (dev, H)
    return sp


_D = {}


def _init(seed):
    z = np.load(DATA)
    G, T, M = z['G'].astype(float), z['T'].astype(float), z['M'].astype(float)
    H, dev, ids = sets(seed)
    assert len(ids) == M.shape[0]
    M[H, :] = np.nan                                                    # held-out values never enter
    _D.update(G=G, T=T, M=M, K_G=L.grm(G), K_T=L.linear_kernel_global(T)[0], plan=L.GridPlan((FINAL, 'v1.0')))


def _task(args):
    sname, t, tr, te = args
    y = _D['M'][:, t]
    off = zlib.crc32(sname.encode('utf-8')) % 100000
    levels = L.inner_folds(tr, k=5, seed=SEED, fold_offset=off) + [(tr, te)]
    t0 = time.time()
    try:
        multi = L.fit_target_multi(y, _D['G'], _D['T'], _D['K_G'], _D['K_T'], levels, _D['plan'], include_krr=True)
        out = dict(split=sname, t=int(t), dt=time.time() - t0, error=None, configs={})
        for nm in _D['plan'].names:
            res, best = multi[nm]
            out['configs'][nm] = dict(best=best, inner_mse={k: float(v['inner_mse']) for k, v in res.items()},
                                      pred=np.asarray(res[best]['pred'], float),
                                      params={k: L.candidate_hyperparameters(k, v) for k, v in res.items()})
        return out
    except Exception as e:  # noqa: BLE001
        return dict(split=sname, t=int(t), dt=time.time() - t0, error='%s: %s' % (type(e).__name__, e))


def unit_path(seed):
    return OUT + '/units_ipk/IPK_s%d.pkl' % seed


def cmd_seed(seed, nproc):
    dest = unit_path(seed)
    if os.path.exists(dest):
        print('already done', dest)
        return
    sp = splits(seed)
    nt = int(np.load(DATA)['M'].shape[1])
    tl = range(nt) if not os.environ.get('HOLV11_NTARGETS') else range(int(os.environ['HOLV11_NTARGETS']))
    jobs = [(s, t, tr, te) for s, (tr, te) in sp.items() for t in tl]
    jobs.sort(key=lambda j: j[0] != 'final')
    t0 = time.time()
    out = []
    with mp.get_context('fork').Pool(nproc, initializer=_init, initargs=(seed,)) as pool:
        for k, r in enumerate(pool.imap_unordered(_task, jobs, chunksize=1)):
            out.append(r)
            if k % 200 == 0 or k == len(jobs) - 1:
                log('ipk progress', seed=seed, done=k + 1, total=len(jobs), wall=round(time.time() - t0))
    if os.environ.get('HOLV11_NTARGETS'):
        dest = dest.replace('/units_ipk/', '/units_ipk_smoke/')
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    pickle.dump(dict(seed=seed, splits=sp, results=out, names=(FINAL, 'v1.0'), wall=time.time() - t0,
                     code_sha256={p: sha(os.path.join(F, p)) for p in ('canola_production_lib.py',)},
                     driver_sha256=sha(os.path.abspath(__file__))), open(dest + '.tmp', 'wb'), protocol=4)
    os.replace(dest + '.tmp', dest)
    log('ipk seed done', seed=seed, n=len(out), errors=sum(r['error'] is not None for r in out), wall=round(time.time() - t0))


def cmd_gate(seed, tol=1e-10):
    p = unit_path(seed)
    if os.environ.get('HOLV11_NTARGETS'):
        p = p.replace('/units_ipk/', '/units_ipk_smoke/')
    U = pickle.load(open(p, 'rb'))
    ref = {(r['split'], int(r['t'])): r for r in pickle.load(open(HOLT + '/IPK_tool_s%d.pkl' % seed, 'rb'))['results']}
    bad, n_sel, max_pred, max_mse, n_chk = [], 0, 0.0, 0.0, 0
    for r in U['results']:
        old = ref.get((r['split'], r['t']))
        if r['error'] or old is None or old.get('error'):
            bad.append(dict(split=r['split'], t=r['t'], kind='missing_or_error'))
            continue
        v = r['configs']['v1.0']
        n_chk += 1
        if v['best'] != old['best']:
            n_sel += 1
            bad.append(dict(split=r['split'], t=r['t'], kind='selected', new=v['best'], stored=old['best']))
        for fam, vo in old['inner_mse'].items():
            vn = v['inner_mse'].get(fam)
            d = abs(vn - vo) if vn is not None else np.inf
            if not (np.isfinite(vo) or np.isfinite(vn if vn is not None else np.nan)):
                d = 0.0
            max_mse = max(max_mse, float(d))
            if not d <= tol:
                bad.append(dict(split=r['split'], t=r['t'], kind='inner_mse', family=fam, new=vn, stored=vo))
        d = float(np.nanmax(np.abs(np.asarray(v['pred'], float) - np.asarray(old['pred'], float))))
        max_pred = max(max_pred, d)
        if not d <= tol:
            bad.append(dict(split=r['split'], t=r['t'], kind='prediction', max_abs_diff=d))
    res = dict(seed=seed, checked=n_chk, selection_differences=n_sel, max_abs_pred_diff=max_pred, max_abs_inner_mse_diff=max_mse,
               n_mismatches=len(bad), mismatches=bad[:200], passed=len(bad) == 0, tolerance=tol)
    os.makedirs(OUT + '/gate_ipk', exist_ok=True)
    tag = '_smoke' if os.environ.get('HOLV11_NTARGETS') else ''
    json.dump(res, open(OUT + '/gate_ipk/IPK_s%d%s.json' % (seed, tag), 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'mismatches'}))
    return res['passed']


def pooled_r2(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 2:
        return np.nan
    yt, yp = y[m], p[m]
    sst = np.sum((yt - yt.mean()) ** 2)
    return float(1 - np.sum((yt - yp) ** 2) / sst) if sst > 0 else np.nan


def cmd_assemble():
    os.makedirs(OUT + '/frozen', exist_ok=True)
    mp_ = OUT + '/frozen/FROZEN_MANIFEST_IPK.json'
    man = {}
    z = np.load(DATA)
    M_all = z['M'].astype(float)
    mids = [str(m) for m in json.load(open(IN + '/ipk/M_ids.json'))]
    for seed in SEEDS:
        if not os.path.exists(unit_path(seed)):
            continue
        U = pickle.load(open(unit_path(seed), 'rb'))
        H, dev, ids = sets(seed)
        Md = M_all.copy()
        Md[H] = np.nan
        by = {}
        for r in U['results']:
            by.setdefault(r['t'], {})[r['split']] = r
        for cfg, tag in ((FINAL, 'final'), ('v1.0', 'v10')):
            rows, prow = [], []
            for t in sorted(by):
                rr = by[t]
                errs = [s for s, r in rr.items() if r['error']]
                cvs = sorted(s for s in rr if s.startswith('random') and rr[s]['error'] is None)
                pr = [rr[s]['configs'][cfg]['pred'] for s in cvs]
                yy = [Md[U['splits'][s][1], t] for s in cvs]
                fl = [np.full(len(U['splits'][s][1]), k) for k, s in enumerate(cvs)]
                cal = L.cv_plus_calibrate(np.concatenate(pr), np.concatenate(yy), np.concatenate(fl)) if len(pr) >= 2 else dict(q90=np.nan, coverage=np.nan)
                fin = rr.get('final')
                ok = fin is not None and fin['error'] is None
                q = cal['q90']
                r2s = []
                for rep in (0, 1):
                    ss = [s for s in cvs if s.startswith('random_rep%d' % rep)]
                    if len(ss) == 5:
                        yv = np.concatenate([Md[U['splits'][s][1], t] for s in ss])
                        pv = np.concatenate([rr[s]['configs'][cfg]['pred'] for s in ss])
                        r2s.append(pooled_r2(yv, pv))
                fam = fin['configs'][cfg]['best'] if ok else None
                rows.append(dict(col=t, target=mids[t], final_family=fam,
                                 final_hyperparameters=json.dumps(fin['configs'][cfg]['params'].get(fam, {}), sort_keys=True, default=float) if ok else None,
                                 q90_tool=q, cv_coverage_dev=cal['coverage'], n_errors=len(errs),
                                 cv_R2_dev=float(np.nanmean(r2s)) if r2s else np.nan))
                if ok:
                    for h, p_ in zip(H, fin['configs'][cfg]['pred']):
                        prow.append((t, mids[t], 'TOOL', ids[h], int(h), float(p_), float(p_ - q), float(p_ + q)))
            g1 = OUT + '/frozen/IPK_s%d_tool_dev_%s.csv' % (seed, tag)
            g2 = OUT + '/frozen/IPK_s%d_tool_heldout_predictions_%s.csv' % (seed, tag)
            pd.DataFrame(rows).to_csv(g1, index=False, lineterminator='\n', float_format='%.12g')
            pd.DataFrame(prow, columns=['col', 'target', 'layer', 'line_id', 'row', 'pred', 'lo90', 'hi90']).to_csv(g2, index=False, lineterminator='\n', float_format='%.12g')
            man[os.path.basename(g1)] = sha(g1)
            man[os.path.basename(g2)] = sha(g2)
        log('ipk assembled', seed=seed)
    json.dump(dict(written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), files=man), open(mp_, 'w'), indent=1)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'seed':
        cmd_seed(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == 'gate':
        sys.exit(0 if cmd_gate(int(sys.argv[2])) else 4)
    elif cmd == 'assemble':
        cmd_assemble()
    else:
        raise ValueError(cmd)
