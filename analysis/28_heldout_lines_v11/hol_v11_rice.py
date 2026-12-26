"""hol_v11_rice.py -- held-out-line test of the rice production procedure with the final grids of release v1.1.

Same design as tasks/hol/rice_20261124/code/hol_rice.py `tool` (2026-11-24): development lines only; outer random
5-fold x 2 on the development lines (r33 random_folds, seed 20261133 + rep, positions mapped to development lines)
for the q90, then the final refit on all development lines predicting the held-out lines; inner seed
[20261133, 3, scheme code (random0 1, random1 2, final 4), target, fold] as in production.
The candidates are fitted by the production code of the corrected run (fixkit rice_production_lib /
rice_production_run.fit_chunk), which evaluates the final grid (HZAU v1.2b, Rice210 v1.3b) and the nested v1.0
grid in one pass; the nested v1.0 results are compared value by value with the stored held-out run (gate).

Commands (container: /work = tasks/cmcfix, /r33 = tasks/r33, /hol = tasks/hol only for `gate`):
  unit DS SEED SPLIT NJ     all targets of one outer split (random0_0..random0_4, random1_0..random1_4, final_0)
  gate DS SEED SPLIT        compare the nested v1.0 results of a finished unit with the stored hol units
  assemble                  units -> frozen tool_dev / tool_heldout_predictions CSVs for the final grid and for v1.0
  evaluate                  held-out per-metabolite metrics (constant predictions scored r = 0) and estimands
"""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, json, time, pickle, hashlib, glob
import numpy as np
import pandas as pd

F = '/work/fixkit/analysis/11_production_models'
sys.path.insert(0, F)
import rice_production_lib as rl      # noqa: E402
import rice_production_run as rr      # noqa: E402

OUT = '/work/out/hol_v11'
IN = OUT + '/in'                      # copies of the hol split lists and development-stage tables (read-only inputs)
HOLU = '/hol/rice_20261124/out/tool/units'
FINAL_CFG = {'HZAU_leaf': 'v1.2b', 'HZAU_grain': 'v1.2b', 'Rice210': 'v1.3b'}
BASE = 20261133
CODE = {'random0': 1, 'random1': 2, 'final': 4}
SPLITS = ['random0_%d' % i for i in range(5)] + ['random1_%d' % i for i in range(5)] + ['final_0']
SEEDS = {'HZAU_leaf': [20261120, 20261124, 20261128], 'HZAU_grain': [20261120, 20261124, 20261128],
         'Rice210': [20261120 + i for i in range(11)]}
TOOL_CHUNK = {'HZAU_leaf': 5, 'HZAU_grain': 5, 'Rice210': 8}
MAIN_SEED = 20261120


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def log(msg, **kw):
    os.makedirs(OUT + '/logs', exist_ok=True)
    rec = json.dumps(dict(t=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), pid=os.getpid(), msg=msg, **kw), default=str)
    with open(OUT + '/logs/driver_log.jsonl', 'a') as f:
        f.write(rec + '\n')
    print(rec, flush=True)


_B = {}


def bundle(ds):
    if ds not in _B:
        _B[ds] = np.load('/r33/rice/data/%s.npz' % ds, allow_pickle=True)
    return _B[ds]


def sets(ds, seed):
    sp = pd.read_csv(IN + '/splits/%s_seed%d.csv' % (ds, seed), dtype={'line_id': str})
    assert sp.line_id.tolist() == [str(x) for x in bundle(ds)['ids']]
    return np.flatnonzero(sp.set == 'heldout'), np.flatnonzero(sp.set == 'development')


def split_def(ds, seed, split):
    H, dev = sets(ds, seed)
    sname, fi = split.rsplit('_', 1)
    fi = int(fi)
    if sname == 'final':
        return sname, 0, dev, H, H, dev
    tr, te = rl.random_folds(len(dev), k=5, seed=BASE + {'random0': 0, 'random1': 1}[sname])[fi]
    return sname, fi, dev[tr], dev[te], H, dev


def unit_path(ds, seed, split):
    smoke = os.environ.get('HOLV11_NTARGETS')                         # smoke test: first N targets, separate folder
    return OUT + ('/units_smoke' if smoke else '/units') + '/%s_s%d_%s.pkl' % (ds, seed, split)


def cmd_unit(ds, seed, split, nj, chunk=None):
    from joblib import Parallel, delayed
    chunk = int(os.environ.get('HOLV11_CHUNK', '8')) if chunk is None else chunk
    dest = unit_path(ds, seed, split)
    if os.path.exists(dest):
        print('already done', dest)
        return
    z = bundle(ds)
    sname, fi, tr, te, H, dev = split_def(ds, seed, split)
    Y = np.asarray(z['Y'], float).copy()
    Y[H, :] = np.nan                                                  # held-out values never enter
    K_G = np.asarray(z['K_G'], float)
    K_T = np.asarray(z['K_T'], float) if 'K_T' in z.files else None
    T_raw = np.asarray(z['T_raw'], np.float32) if 'T_raw' in z.files else None
    G_raw = np.asarray(z['G_raw'], np.float32) if 'G_raw' in z.files else None
    names = (FINAL_CFG[ds], 'v1.0')
    targets = list(range(Y.shape[1]))
    if os.environ.get('HOLV11_NTARGETS'):
        targets = targets[:int(os.environ['HOLV11_NTARGETS'])]
    tasks = [targets[i:i + chunk] for i in range(0, len(targets), chunk)]
    t0 = time.time()
    chunks = Parallel(n_jobs=nj, backend='loky', batch_size=1)(
        delayed(rr.fit_chunk)(c, fi, tr, te, Y, K_G, K_T, T_raw, G_raw, CODE[sname], False, names) for c in tasks)
    recs = [rec for rows in chunks for rec in rows]
    recs.sort(key=lambda r: r['target'])
    assert [r['target'] for r in recs] == targets
    payload = dict(ds=ds, seed=seed, split=split, scheme=sname, fold=fi, train=tr, test=te, names=names, recs=recs,
                   wall=time.time() - t0, nj=nj, host=os.uname()[1],
                   code_sha256={p: sha(os.path.join(F, p)) for p in ('rice_production_lib.py', 'rice_production_run.py')},
                   driver_sha256=sha(os.path.abspath(__file__)))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    pickle.dump(payload, open(dest + '.tmp', 'wb'), protocol=4)
    os.replace(dest + '.tmp', dest)
    log('unit done', ds=ds, seed=seed, split=split, n_targets=len(targets), wall=round(time.time() - t0, 1), nj=nj)


def hol_units(ds, seed):
    out = {}
    for f in sorted(glob.glob(HOLU + '/%s_s%d_*.pkl' % (ds, seed))):
        for rec in pickle.load(open(f, 'rb'))['results']:
            out[int(rec['t'])] = rec
    return out


def cmd_gate(ds, seed, split, tol=1e-10):
    U = pickle.load(open(unit_path(ds, seed, split), 'rb'))
    ref = hol_units(ds, seed)
    sname, fi = U['scheme'], U['fold']
    te = np.asarray(U['test'])
    n_sel, max_pred, max_mse, n_err, bad = 0, 0.0, 0.0, 0, []
    for rec in U['recs']:
        t = rec['target']
        h = ref[t]
        if h.get('error'):
            n_err += 1
            continue
        v = rec['configs']['v1.0']
        if v['selected'] != h['sel']['%s_%d' % (sname, fi)]:
            n_sel += 1
            bad.append(dict(target=t, kind='selected', new=v['selected'], stored=h['sel']['%s_%d' % (sname, fi)]))
        if sname == 'final':
            old = np.asarray(h['final_pred'], float)
            for fam, val in h['final_inner_mse'].items():
                nv = v['inner_mse'].get(fam)
                d = abs(nv - val) if (nv is not None and np.isfinite(val)) else (0.0 if nv is None and not np.isfinite(val) else np.inf)
                max_mse = max(max_mse, d)
                if not d <= tol:
                    bad.append(dict(target=t, kind='inner_mse', family=fam, new=nv, stored=val))
        else:
            old = np.asarray(h['oof'][sname], float)[te]
        d = float(np.nanmax(np.abs(np.asarray(v['pred'], float) - old))) if len(old) else 0.0
        max_pred = max(max_pred, d)
        if not d <= tol:
            bad.append(dict(target=t, kind='prediction', max_abs_diff=d))
    res = dict(ds=ds, seed=seed, split=split, n_targets=len(U['recs']), selection_differences=n_sel, max_abs_pred_diff=max_pred,
               max_abs_inner_mse_diff=max_mse, stored_errors_skipped=n_err, n_mismatches=len(bad), mismatches=bad[:200],
               passed=len(bad) == 0, tolerance=tol)
    os.makedirs(OUT + '/gate', exist_ok=True)
    tag = '_smoke' if os.environ.get('HOLV11_NTARGETS') else ''
    json.dump(res, open(OUT + '/gate/%s_s%d_%s%s.json' % (ds, seed, split, tag), 'w'), indent=1)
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
    """Frozen-format tables (as hol_rice.py freeze) for the final grid and the nested v1.0 grid."""
    os.makedirs(OUT + '/frozen', exist_ok=True)
    man = {}
    for ds in FINAL_CFG:
        z = bundle(ds)
        Yraw = np.asarray(z['Y'], float)
        ids = [str(x) for x in z['ids']]
        targets = [str(t) for t in z['targets']]
        for seed in SEEDS[ds]:
            paths = [unit_path(ds, seed, s) for s in SPLITS]
            if not all(os.path.exists(p) for p in paths):
                continue
            H, dev = sets(ds, seed)
            Md = Yraw.copy()
            Md[H] = np.nan
            U = {s: pickle.load(open(p, 'rb')) for s, p in zip(SPLITS, paths)}
            for cfg, tag in ((FINAL_CFG[ds], 'final'), ('v1.0', 'v10')):
                rows, prow = [], []
                for t in range(Yraw.shape[1]):
                    y = Md[:, t]
                    oof = {'random0': np.full(len(y), np.nan), 'random1': np.full(len(y), np.nan)}
                    sels = []
                    for s in SPLITS:
                        rec = U[s]['recs'][t]
                        assert rec['target'] == t
                        c = rec['configs'][cfg]
                        sels.append(c['selected'])
                        if s.startswith('random'):
                            oof[s.split('_')[0]][np.asarray(U[s]['test'])] = c['pred']
                        else:
                            fpred = np.asarray(c['pred'], float)
                            ffam = c['selected']
                            fhyp = c['hyperparameters'].get(ffam, {})
                    res_ = [np.abs(y[dev] - oof[k][dev]) for k in ('random0', 'random1')]
                    pooled = np.concatenate(res_)
                    pooled = pooled[np.isfinite(pooled)]
                    q = float(np.quantile(pooled, 0.9)) if len(pooled) >= 10 else np.nan
                    rows.append(dict(col=t, target=targets[t], final_family=ffam, final_hyperparameters=json.dumps(fhyp, sort_keys=True),
                                     q90_tool=q, n_resid=len(pooled),
                                     cv_R2_dev=float(np.nanmean([pooled_r2(y[dev], oof[k][dev]) for k in ('random0', 'random1')])),
                                     cv_coverage_dev=float(np.mean(pooled <= q)) if len(pooled) else np.nan,
                                     most_selected=max(set(sels), key=sels.count), error=None))
                    for h, p_ in zip(H, fpred):
                        prow.append((t, targets[t], 'TOOL', ids[h], int(h), float(p_), float(p_ - q), float(p_ + q)))
                g1 = OUT + '/frozen/%s_s%d_tool_dev_%s.csv' % (ds, seed, tag)
                g2 = OUT + '/frozen/%s_s%d_tool_heldout_predictions_%s.csv' % (ds, seed, tag)
                pd.DataFrame(rows).to_csv(g1, index=False, lineterminator='\n', float_format='%.12g')
                pd.DataFrame(prow, columns=['col', 'target', 'layer', 'line_id', 'row', 'pred', 'lo90', 'hi90']).to_csv(
                    g2, index=False, lineterminator='\n', float_format='%.12g')
                man[os.path.basename(g1)] = sha(g1)
                man[os.path.basename(g2)] = sha(g2)
            log('assembled', ds=ds, seed=seed)
    json.dump(dict(written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), files=man),
              open(OUT + '/frozen/FROZEN_MANIFEST.json', 'w'), indent=1)


def r_r2(y, p):
    """r and R2 on held-out values; a constant prediction is scored r = 0 (Methods), R2 as computed."""
    m = np.isfinite(y) & np.isfinite(p)
    n = int(m.sum())
    if n < 10:
        return np.nan, np.nan, n, False
    yt, yp = y[m], p[m]
    sst = float(np.sum((yt - yt.mean()) ** 2))
    if sst <= 1e-12:
        return np.nan, np.nan, n, False
    const = not np.std(yp) > 1e-12
    r = 0.0 if const else float(np.corrcoef(yt, yp)[0, 1])
    return r, float(1 - np.sum((yt - yp) ** 2) / sst), n, const


def cmd_evaluate():
    man = json.load(open(OUT + '/frozen/FROZEN_MANIFEST.json'))['files']
    for f, h in man.items():
        assert sha(OUT + '/frozen/' + f) == h, 'frozen file changed: ' + f
    per = []
    for ds in FINAL_CFG:
        Yfull = np.asarray(bundle(ds)['Y'], float)
        for seed in SEEDS[ds]:
            for tag in ('final', 'v10'):
                f1 = OUT + '/frozen/%s_s%d_tool_dev_%s.csv' % (ds, seed, tag)
                if not os.path.exists(f1):
                    continue
                H, dev = sets(ds, seed)
                DV = pd.read_csv(IN + '/frozen_dev/%s_s%d_dev.csv' % (ds, seed)).set_index('col')
                TD = pd.read_csv(f1).set_index('col')
                P = pd.read_csv(OUT + '/frozen/%s_s%d_tool_heldout_predictions_%s.csv' % (ds, seed, tag), dtype={'line_id': str})
                for j, pp in P.groupby('col'):
                    assert pp.row.tolist() == H.tolist()
                    yH = Yfull[H, j]
                    p, lo, hi = (pp[k].to_numpy(float) for k in ('pred', 'lo90', 'hi90'))
                    r, r2, nn, const = r_r2(yH, p)
                    m = np.isfinite(yH)
                    cov = float(np.mean((yH[m] >= lo[m]) & (yH[m] <= hi[m]))) if m.sum() >= 10 and np.all(np.isfinite(hi[m])) else np.nan
                    sd = float(np.std(yH[m])) if m.sum() >= 10 else np.nan
                    dv = DV.loc[j]
                    per.append(dict(dataset=ds, seed=seed, main_split=seed == MAIN_SEED, grid=tag, col=j, target=dv.target,
                                    n_heldout_obs=nn, N_dev=dv.N_dev, h2_dev=dv.h2, M_e_dev=dv.M_e, E_D=dv.E_D, A1=dv.A1,
                                    internal_R2=TD.loc[j, 'cv_R2_dev'], heldout_r=r, heldout_R2=r2, constant_prediction=const,
                                    cover90=cov, q90=float((hi[0] - lo[0]) / 2),
                                    halfwidth_over_sd=float((hi[0] - lo[0]) / 2 / sd) if sd and sd > 0 else np.nan,
                                    tool_family_dev=TD.loc[j, 'final_family'],
                                    tool_hyperparameters=TD.loc[j, 'final_hyperparameters']))
    PM = pd.DataFrame(per)
    os.makedirs(OUT + '/eval', exist_ok=True)
    PM.to_csv(OUT + '/eval/per_metabolite_tool.csv', index=False, lineterminator='\n', float_format='%.10g')
    log('evaluate done', n=len(PM))


if __name__ == '__main__':
    cmd = sys.argv[1]
    try:
        if cmd == 'unit':
            cmd_unit(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
        elif cmd == 'gate':
            ok = cmd_gate(sys.argv[2], int(sys.argv[3]), sys.argv[4])
            sys.exit(0 if ok else 4)
        elif cmd == 'assemble':
            cmd_assemble()
        elif cmd == 'evaluate':
            cmd_evaluate()
        else:
            raise ValueError(cmd)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        import traceback
        log('FAILED', cmd=' '.join(sys.argv[1:]), error=repr(e), tb=traceback.format_exc()[-3000:])
        raise
