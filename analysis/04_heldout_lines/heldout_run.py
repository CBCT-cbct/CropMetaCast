"""heldout_run.py -- paper 1: held-out-line tests for maize (CUBIC kernel, CUBIC leaf) and canola (IPK), matching the
rice flag-leaf design (expectation amendment A4). Runs inside the lane container (lane key hol; /work = node003_lane/tasks/hol).

Subcommands
  split                 held-out line lists (20 % simple random, numpy default_rng(seed).permutation) for the main seed
                        20261120 and 10 stability seeds; reads only line IDs. Written and hashed before anything else.
  dev DS SEED NPROC     development lines only (held-out metabolite rows are set to NaN at load):
                        h2 (segment REMLX on the dataset production K, h2_from_fit), N, M_e, E_D, A1;
                        2:2:6 internal CV (2 repeats x 5 folds: test fold i, validation fold i+1, three folds training) of
                        the atlas linear arms LIN-G (GBLUP), LIN-T (ridge) and LIN-GT (stack), hyperparameters (ridge
                        fraction, stack weights) chosen on the validation fold; internal-test R2; split-conformal 90 %
                        half-width q from the pooled internal-test residuals (A4 rule);
                        final fit on all development lines (ridge fraction = lowest summed validation loss over the ten
                        2:2:6 (training, validation) pairs; stack weights on the pooled validation predictions) and
                        prediction of the held-out lines with interval = prediction +- q.
  tool SEED NPROC       IPK only: the deployed canola production procedure (canola_production_lib.fit_target, 7 families incl. KRR,
                        inner 5-fold selection) re-run on the development lines: 5-fold x 2 random CV for the CV+ q90,
                        then the final refit predicting the held-out lines (the deployed models themselves were trained
                        on all 477 lines, so they cannot be scored on these lines).
  freeze                hashes every development-stage prediction file (held-out values not yet read).
  evaluate              reads the held-out values; per-metabolite r, R2, coverage; estimands with bootstrap CIs.
Atlas code is imported unchanged: atlas_ext portable runtime (atlas_models feature/kernel-ridge pieces, cv_core REMLX/KRR/
block_kernel, cv_linear.stack, modeling.FeatureTransform), cubic_core.order_residual_labels (in-fold injection-order
correction for CUBIC, extracted by AST), ipk_lib (IPK atlas arms), canola_production_lib (canola production procedure).
"""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, json, time, math, pickle, hashlib, zlib, traceback
import multiprocessing as mp
import numpy as np
import pandas as pd

W = '/work'
IN, OUT = W + '/in', W + '/out'
sys.path.insert(0, W + '/code/rt/out/scripts')
sys.path.insert(0, W + '/code')
import atlas_common as C          # noqa: E402  (portable atlas_ext runtime; creates only code/rt/out/* scratch folders)
import atlas_models as Mo         # noqa: E402
import ipk_lib as L29           # noqa: E402
rc, rl, r4 = C.rc, C.rl, C.r4
_ns = dict(np=np)
C.extract(W + '/code/cubic_core.py', ['order_basis', 'order_residual_labels'], _ns)
order_residual_labels = _ns['order_residual_labels']

MAIN_SEED = 20261120
SEEDS = [MAIN_SEED] + [20261121 + i for i in range(10)]
DATASETS = ('CUBIC_leaf', 'CUBIC_kernel', 'IPK')
LAYERS = {'CUBIC_leaf': ('G', 'T', 'GT'), 'CUBIC_kernel': ('G',), 'IPK': ('G', 'T', 'GT')}
FRZ = json.load(open(IN + '/expectation_frozen_rules.json'))
A1_A, A1_C = float(FRZ['rule_A1']['a']), float(FRZ['rule_A1']['c'])
assert abs(A1_A - 0.5744603581651828) < 1e-15 and abs(A1_C + 0.019003336526991817) < 1e-15
NBOOT = 2000


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def log(msg, **kw):
    os.makedirs(OUT + '/logs', exist_ok=True)
    rec = json.dumps(dict(t=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), pid=os.getpid(), msg=msg, **kw), default=str)
    with open(OUT + '/logs/driver_log.jsonl', 'a') as f:
        f.write(rec + '\n')
    print(rec, flush=True)


# ------------------------------------------------------------------------------------------------ data
def ids_of(ds):
    if ds == 'IPK':
        lines = json.load(open(IN + '/ipk/lines.json'))
        return [str(x if not isinstance(x, dict) else x.get('id', x.get('line'))) for x in lines]
    return [str(x) for x in json.load(open(IN + '/%s_meta.json' % ds))['ids']]


def load(ds):
    if ds.startswith('CUBIC'):
        meta = json.load(open(IN + '/%s_meta.json' % ds))
        D = dict(name=ds, ids=[str(x) for x in meta['ids']], targets=list(meta['targets']), compounds=list(meta['compounds']),
                 Y=np.load(IN + '/%s_Y.npy' % ds), K=np.load(IN + '/K_%s.npy' % ds), order=np.load(IN + '/%s_order.npy' % ds),
                 x_kind=meta['x_kind'])
        D['KM'] = D['K']                                    # atlas: G predictions and P1 h2 use the same production K
        D['X'] = np.load(IN + '/CUBIC_leaf_X.npy', mmap_mode='r') if ds == 'CUBIC_leaf' else None
    else:
        G = np.load(IN + '/ipk/G_maf.npy').astype(float)
        mids = [str(m) for m in json.load(open(IN + '/ipk/M_ids.json'))]
        D = dict(name='IPK', ids=ids_of('IPK'), targets=mids, compounds=mids, Y=np.load(IN + '/ipk/M.npy').astype(float),
                 X=np.load(IN + '/ipk/T_log2.npy').astype(float), K=L29.grm(G), KM=rc.grm(G)[0], x_kind=None)
    D['n'] = len(D['ids'])
    assert D['Y'].shape[0] == D['n'] == D['K'].shape[0]
    return D


def labfn(D, y):
    """Atlas labels(): CUBIC = intercept + order-spline residual fitted on the training rows (cubic_core); IPK = identity."""
    y = np.asarray(y, float)
    if D['name'].startswith('CUBIC'):
        f = order_residual_labels(y, D['order'])

        def call(a, b):
            ya, yb = f(a, b)
            return ya[a], yb[b]
        return call
    return lambda a, b: (y[a], y[b])


def split_path(ds, seed):
    return OUT + '/splits/%s_seed%d.csv' % (ds, seed)


def sets(ds, seed):
    sp = pd.read_csv(split_path(ds, seed), dtype={'line_id': str})
    assert sp.line_id.tolist() == ids_of(ds)
    return np.flatnonzero(sp.set == 'heldout'), np.flatnonzero(sp.set == 'development')


def folds_226(dev, rep, seed):
    """A4 flagleaf_models.folds_226 unchanged except the seed: 5 folds; test fold i, validation fold (i+1) mod 5, three training."""
    rng = np.random.default_rng([seed, int(rep)])
    ch = np.array_split(rng.permutation(np.asarray(dev)), 5)
    out = []
    for i in range(5):
        v = (i + 1) % 5
        tr = np.sort(np.concatenate([ch[j] for j in range(5) if j not in (i, v)]))
        out.append((tr, np.sort(ch[v]), np.sort(ch[i])))
    return out


def conformal_q(abs_res, level=0.90):
    """A4 flagleaf_models.conformal_q unchanged."""
    r = np.asarray(abs_res, float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 10:
        return np.nan
    k = min(n, math.ceil((n + 1) * level))
    return float(np.sort(r)[k - 1])


def m_e(K):
    """expectation_features.m_e unchanged."""
    K = np.asarray(K, np.float64)
    iu = np.triu_indices(len(K), 1)
    off = (K / np.mean(np.diag(K)))[iu]
    return float(1.0 / off.var())


def pooled_r2(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 3:
        return np.nan
    yy = y[m]
    v = np.sum((yy - yy.mean()) ** 2)
    return float(1 - np.sum((yy - p[m]) ** 2) / v) if v > 0 else np.nan


# ------------------------------------------------------------------------------------------------ split
def cmd_split():
    os.makedirs(OUT + '/splits', exist_ok=True)
    man = {}
    for ds in DATASETS:
        ids = ids_of(ds)
        n = len(ids)
        for seed in SEEDS:
            p = split_path(ds, seed)
            assert not os.path.exists(p), 'split files are never rewritten: ' + p
            perm = np.random.default_rng(seed).permutation(n)
            nh = int(round(0.2 * n))
            ho = np.zeros(n, bool)
            ho[perm[:nh]] = True
            pd.DataFrame(dict(row=np.arange(n), line_id=ids, set=np.where(ho, 'heldout', 'development'))).to_csv(p, index=False, lineterminator='\n')
            man[os.path.basename(p)] = dict(sha256=sha(p), n=n, n_heldout=nh, n_development=n - nh, seed=seed,
                                            rule='numpy default_rng(seed).permutation(n); first round(0.2 n) rows held out; row order = production input order')
    json.dump(dict(written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), main_seed=MAIN_SEED, files=man),
              open(OUT + '/splits/split_manifest.json', 'w'), indent=1)
    log('split done', n_files=len(man))


# ------------------------------------------------------------------------------------------------ development stage
class Ctx:
    """Label-independent caches of one (dataset, seed): REML eigensystems and T kernels per level."""

    def __init__(self, ds, seed):
        self.D = D = load(ds)
        self.ds, self.seed = ds, seed
        self.H, self.dev = sets(ds, seed)
        Y = np.asarray(D['Y'], float).copy()
        Y[self.H, :] = np.nan                                      # held-out values never enter the development stage
        self.Y = Y
        self.folds = [(rep, i, tr, va, te) for rep in (0, 1) for i, (tr, va, te) in enumerate(folds_226(self.dev, rep, seed))]
        self.has_T = D['X'] is not None
        self.reml, self.tl, self.tp = {}, {}, {}
        self.Me = m_e(D['KM'][np.ix_(self.dev, self.dev)])
        self.grid = np.asarray(r4.FINE_ALPHAS, float) if ds == 'CUBIC_leaf' else np.asarray(L29.GRID_FRACTIONS, float)

    # ---- G arm
    def g_fit(self, rows, y, ev):
        key = np.asarray(rows, np.int64).tobytes()
        K = self.D['K']
        if key not in self.reml:
            if len(self.reml) > 12:
                self.reml = {}
            self.reml[key] = L29.REMLEigen(K[np.ix_(rows, rows)]) if self.ds == 'IPK' else rc.REMLX(K[np.ix_(rows, rows)])
        if self.ds == 'IPK':                                        # ipk_run.run_target_G algebra
            fit = self.reml[key].fit_many(y[:, None])
            return L29.gblup_predict(K[np.ix_(ev, rows)], fit['alpha'], fit['beta0'])[:, 0]
        fit = self.reml[key].fit(y, np.ones((len(rows), 1)))      # atlas_models.Genetics.fit algebra (rc.REMLX)
        return fit['beta'][0] + K[np.ix_(ev, rows)] @ fit['alpha']

    # ---- T arm: grid path for training rows a (label mask ma) evaluated on rows b
    def t_level(self, a, b):
        key = (np.asarray(a, np.int64).tobytes(), np.asarray(b, np.int64).tobytes())
        if key not in self.tl:
            D = self.D
            if self.ds == 'CUBIC_leaf':                             # atlas_models.run_base T kernels (FeatureTransform('T'))
                st = Mo.feature_fit(D, a)
                cols = np.flatnonzero(st['keep'])
                self.tl[key] = rc.block_kernel(Mo.feature_matrix(D, a, st, cols), Mo.feature_matrix(D, b, st, cols))
            else:                                                   # ipk_run.run_target_ridge features
                st = L29.feature_state(D['X'][a])
                cols = np.flatnonzero(st['keep'])
                if len(cols) == 0:
                    cols = np.arange(D['X'].shape[1])
                    st = dict(mean=np.zeros(D['X'].shape[1]), scale=np.ones(D['X'].shape[1]))
                self.tl[key] = (L29.feature_matrix(D['X'], a, st, cols), L29.feature_matrix(D['X'], b, st, cols))
        return key

    def t_path(self, a, b, ma, ya):
        key = self.t_level(a, b)
        pk = (key, ma.tobytes())
        if pk not in self.tp:
            if len(self.tp) > 40:
                self.tp = {}
            A, B = self.tl[key]
            self.tp[pk] = Mo.KernelRidge(A, B, ma) if self.ds == 'CUBIC_leaf' else L29.DualRidgePath(A, B, ma)
        return self.tp[pk].path(ya[ma], self.grid)                 # (len(grid), len(b))

    def stack(self, yv, Tv, Gv, Tp, Gp):
        if self.ds == 'CUBIC_leaf':                                 # cv_linear.stack (atlas LIN-GT)
            pred, info = rl.stack(dict(ytr=yv, oof=Tv, pred=Tp), dict(oof=Gv, pred=Gp))
            return pred, dict(wT=info['wT'], wG=info['wG'], b0=info['b0'])
        w1, w2, b0, fn = L29.nnls_intercept_stack(yv, Gv, Tv)      # ipk atlas LIN-GT
        return fn(Gp, Tp), dict(wG=float(w1), wT=float(w2), b0=float(b0))

    def target(self, j):
        D, dev, H = self.D, self.dev, self.H
        y = self.Y[:, j]
        lf = labfn(D, y)
        n = D['n']
        out = dict(col=j, target=D['targets'][j], compound=D['compounds'][j])
        # predictors on the development lines (atlas P1 / expectation feature definition)
        yd = lf(dev, dev)[0]
        fin = np.isfinite(yd)
        obs = dev[fin]
        KM = np.asarray(D['KM'][np.ix_(obs, obs)])
        fit = rc.REMLX(KM).fit(yd[fin], np.ones((len(obs), 1)))
        h2 = float(rc.h2_from_fit(fit, KM))
        N = int(len(obs))
        ED = float(h2 * (N * h2) / (N * h2 + self.Me))
        out.update(N_dev=N, h2=h2, h2_at_grid_edge=bool(fit['edge']), M_e=self.Me, E_D=ED, A1=A1_A * ED + A1_C)
        layers = LAYERS[self.ds]
        internal = {L: np.full((2, n), np.nan) for L in layers}
        truth = np.full((2, n), np.nan)
        val_store, alphas = [], []
        lossT = np.zeros(len(self.grid))
        for rep, i, tr, va, te in self.folds:
            ytr, yva = lf(tr, va)
            _, yte = lf(tr, te)
            truth[rep, te] = yte
            ma = np.isfinite(ytr)
            ev = np.concatenate([va, te])
            g = self.g_fit(tr[ma], ytr[ma], ev)
            Gv, Gt = g[:len(va)], g[len(va):]
            internal['G'][rep, te] = Gt
            rec = dict(rep=rep, i=i, yva=yva, Gv=Gv)
            if self.has_T:
                P = self.t_path(tr, ev, ma, ytr)
                Pv, Pt = P[:, :len(va)], P[:, len(va):]
                mb = np.isfinite(yva)
                if ma.sum() < 3 or not mb.any():
                    raise ValueError('insufficient labels in a 2:2:6 split')
                sc = float(np.std(ytr[ma])) if self.ds == 'CUBIC_leaf' else 1.0   # tune_predict loss scaling (CUBIC branch)
                lo = np.sum(((Pv[:, mb] - yva[mb]) / sc) ** 2, axis=1)
                lossT += lo
                k = int(np.argmin(lo))
                alphas.append(float(self.grid[k]))
                internal['T'][rep, te] = Pt[k]
                internal['GT'][rep, te] = self.stack(yva, Pv[k], Gv, Pt[k], Gt)[0]
                rec['Pv'] = Pv
            val_store.append(rec)
        res = {}
        for L in layers:
            res[L] = dict(internal_R2=float(np.nanmean([pooled_r2(truth[r, dev], internal[L][r, dev]) for r in (0, 1)])),
                          q90=conformal_q(np.abs(truth[:, dev] - internal[L][:, dev]).ravel()),
                          n_resid=int(np.isfinite(truth[:, dev] - internal[L][:, dev]).sum()))
        # final fit on all development lines -> held-out lines (held-out rows are NaN in y)
        ydv, _ = lf(dev, H)
        ma = np.isfinite(ydv)
        Gf = self.g_fit(dev[ma], ydv[ma], H)
        res['G']['final_pred'] = Gf
        if self.has_T:
            kf = int(np.argmin(lossT))
            res['T']['alpha_final'] = float(self.grid[kf])
            res['T']['alpha_at_grid_edge'] = bool(kf in (0, len(self.grid) - 1))
            Tf = self.t_path(dev, H, ma, ydv)[kf]
            res['T']['final_pred'] = Tf
            yv = np.concatenate([r['yva'] for r in val_store])
            Tv = np.concatenate([r['Pv'][kf] for r in val_store])
            Gv = np.concatenate([r['Gv'] for r in val_store])
            GTf, wts = self.stack(yv, Tv, Gv, Tf, Gf)
            res['GT']['final_pred'] = GTf
            res['GT']['stack_final'] = wts
            out['alphas_internal'] = alphas
        out['layers'] = res
        out['internal_pred'] = {L: internal[L] for L in layers}
        out['internal_truth'] = truth
        return out


_CTX = None


def _dev_worker(args):
    global _CTX
    ds, seed, cols, ui = args
    dest = OUT + '/dev/units/%s_s%d_%03d.pkl' % (ds, seed, ui)
    if os.path.exists(dest):
        return ui, 'cached'
    t0 = time.time()
    if _CTX is None or (_CTX.ds, _CTX.seed) != (ds, seed):
        _CTX = Ctx(ds, seed)
    res = [_CTX.target(j) for j in cols]
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    pickle.dump(res, open(dest + '.tmp', 'wb'))
    os.replace(dest + '.tmp', dest)
    return ui, round(time.time() - t0, 1)


def chunks_of(ds):
    nt = {'CUBIC_leaf': 66, 'CUBIC_kernel': 66, 'IPK': 154}[ds]
    size = {'CUBIC_leaf': 6, 'CUBIC_kernel': 6, 'IPK': 14}[ds]
    return [list(c) for c in np.array_split(np.arange(nt), math.ceil(nt / size))]


def cmd_dev(ds_list, seed_list, nproc):
    assert os.path.exists(OUT + '/splits/split_manifest.json')
    jobs = [(ds, seed, ch, ui) for seed in seed_list for ds in ds_list for ui, ch in enumerate(chunks_of(ds))]
    log('dev start', n_units=len(jobs), nproc=nproc, datasets=ds_list, seeds=seed_list)
    t0 = time.time()
    with mp.get_context('fork').Pool(nproc, maxtasksperchild=4) as pool:
        for k, (ui, t) in enumerate(pool.imap_unordered(_dev_worker, jobs, chunksize=1)):
            if k % 10 == 0 or k == len(jobs) - 1:
                log('dev progress', done=k + 1, total=len(jobs), last_secs=t, wall=round(time.time() - t0))
    log('dev done', wall=round(time.time() - t0))


# ------------------------------------------------------------------------------------------------ deployed canola procedure (IPK)
_TD = {}


def _tool_init():
    import canola_production_lib as R33
    z = np.load(IN + '/ipk_production/ipk_data.npz')
    G, T, M = z['G'].astype(float), z['T'].astype(float), z['M'].astype(float)
    _TD.update(R33=R33, G=G, T=T, M=M, K_G=R33.grm(G), K_T=R33.linear_kernel_global(T)[0])


def tool_splits(seed):
    import canola_production_lib as R33
    H, dev = sets('IPK', seed)
    sp = {}
    for rep in (0, 1):                                              # canola_production_run.build_outer_splits, positions mapped to dev lines
        for fi, (tr, te) in enumerate(R33.random_folds(len(dev), k=5, seed=20261133 + rep)):
            sp['random_rep%d_fold%d' % (rep, fi)] = (dev[tr], dev[te])
    sp['final'] = (dev, H)
    return sp, H, dev


def _tool_worker(args):
    seed, sname, tr, te, t = args
    if not _TD:
        _tool_init()
    R33 = _TD['R33']
    H, _ = sets('IPK', seed)
    y = _TD['M'][:, t].copy()
    y[H] = np.nan                                                   # held-out values never enter
    off = zlib.crc32(sname.encode('utf-8')) % 100000                # canola_production_run._one_task unchanged
    levels = R33.inner_folds(tr, k=5, seed=20261133, fold_offset=off) + [(tr, te)]
    t0 = time.time()
    try:
        results, best = R33.fit_target(y, _TD['G'], _TD['T'], _TD['K_G'], _TD['K_T'], levels, include_krr=True)
        return dict(split=sname, t=t, best=best, pred=np.asarray(results[best]['pred'], float),
                    pred_all={k: np.asarray(v['pred'], float) for k, v in results.items()} if sname == 'final' else None,
                    inner_mse={k: v['inner_mse'] for k, v in results.items()}, dt=time.time() - t0, error=None)
    except Exception as e:  # noqa: BLE001
        return dict(split=sname, t=t, error='%s: %s' % (type(e).__name__, e), dt=time.time() - t0)


def cmd_tool(seed, nproc, targets=None):
    dest = OUT + '/tool/IPK_tool_s%d.pkl' % seed
    if os.path.exists(dest):
        log('tool cached', seed=seed)
        return
    _tool_init()
    z = np.load(IN + '/ipk/M.npy')
    fz = np.isfinite(z)
    assert np.array_equal(fz, np.isfinite(_TD['M'])) and np.allclose(z[fz], _TD['M'][fz]), 'canola_production and ipk M differ'
    sp, H, dev = tool_splits(seed)
    nt = _TD['M'].shape[1]
    tl = range(nt) if targets is None else targets
    jobs = [(seed, s, tr, te, t) for s, (tr, te) in sp.items() for t in tl]
    jobs.sort(key=lambda j: j[1] != 'final')
    log('tool start', seed=seed, n_units=len(jobs), nproc=nproc)
    out, t0 = [], time.time()
    with mp.get_context('fork').Pool(nproc, initializer=_tool_init) as pool:
        for k, r in enumerate(pool.imap_unordered(_tool_worker, jobs, chunksize=1)):
            out.append(r)
            if k % 100 == 0 or k == len(jobs) - 1:
                log('tool progress', done=k + 1, total=len(jobs), wall=round(time.time() - t0), last_dt=round(r['dt'], 1))
    if targets is not None:
        dest = OUT + '/tool/IPK_tool_s%d_timing.pkl' % seed
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    pickle.dump(dict(seed=seed, splits={s: (tr, te) for s, (tr, te) in sp.items()}, results=out), open(dest + '.tmp', 'wb'))
    os.replace(dest + '.tmp', dest)
    log('tool done', seed=seed, errors=sum(r['error'] is not None for r in out), wall=round(time.time() - t0))


# ------------------------------------------------------------------------------------------------ freeze (before reading held-out values)
def cmd_freeze():
    import canola_production_lib as R33
    os.makedirs(OUT + '/frozen', exist_ok=True)
    man = dict(written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), files={})
    for ds in DATASETS:
        for seed in SEEDS:
            units = [OUT + '/dev/units/%s_s%d_%03d.pkl' % (ds, seed, ui) for ui in range(len(chunks_of(ds)))]
            if not all(os.path.exists(u) for u in units):
                log('freeze: incomplete', ds=ds, seed=seed)
                continue
            res = []
            for u in units:
                res += pickle.load(open(u, 'rb'))
            H, dev = sets(ds, seed)
            ids = ids_of(ds)
            drows, prows = [], []
            for r in res:
                d = {k: r[k] for k in ('col', 'target', 'compound', 'N_dev', 'h2', 'h2_at_grid_edge', 'M_e', 'E_D', 'A1')}
                for L, v in r['layers'].items():
                    d['internal_R2_' + L] = v['internal_R2']
                    d['q90_' + L] = v['q90']
                    if 'alpha_final' in v:
                        d['alpha_final_T'] = v['alpha_final']
                        d['alpha_final_T_at_edge'] = v['alpha_at_grid_edge']
                    if 'stack_final' in v:
                        d.update({'stack_' + k: x for k, x in v['stack_final'].items()})
                    for h, p in zip(H, v['final_pred']):
                        prows.append((r['col'], r['target'], L, ids[h], int(h), float(p), float(p - v['q90']), float(p + v['q90'])))
                drows.append(d)
            f1 = OUT + '/frozen/%s_s%d_dev.csv' % (ds, seed)
            f2 = OUT + '/frozen/%s_s%d_heldout_predictions.csv' % (ds, seed)
            pd.DataFrame(drows).to_csv(f1, index=False, lineterminator='\n', float_format='%.12g')
            pd.DataFrame(prows, columns=['col', 'target', 'layer', 'line_id', 'row', 'pred', 'lo90', 'hi90']).to_csv(
                f2, index=False, lineterminator='\n', float_format='%.12g')
            man['files'][os.path.basename(f1)] = sha(f1)
            man['files'][os.path.basename(f2)] = sha(f2)
    for seed in SEEDS:
        p = OUT + '/tool/IPK_tool_s%d.pkl' % seed
        if not os.path.exists(p):
            continue
        z = pickle.load(open(p, 'rb'))
        H, dev = sets('IPK', seed)
        ids = ids_of('IPK')
        Md = np.load(IN + '/ipk/M.npy').astype(float)
        Md[H] = np.nan                                              # development values only
        mids = [str(m) for m in json.load(open(IN + '/ipk/M_ids.json'))]
        by = {}
        for r in z['results']:
            by.setdefault(r['t'], {})[r['split']] = r
        rows, prow = [], []
        for t in sorted(by):
            rr = by[t]
            errs = [s for s, r in rr.items() if r['error']]
            cvs = sorted(s for s in rr if s.startswith('random') and rr[s]['error'] is None)
            pr = [rr[s]['pred'] for s in cvs]
            yy = [Md[z['splits'][s][1], t] for s in cvs]
            fl = [np.full(len(z['splits'][s][1]), k) for k, s in enumerate(cvs)]
            cal = R33.cv_plus_calibrate(np.concatenate(pr), np.concatenate(yy), np.concatenate(fl)) if len(pr) >= 2 else dict(q90=np.nan, coverage=np.nan)
            fin = rr.get('final')
            ok = fin is not None and fin['error'] is None
            q = cal['q90']
            r2s = []
            for rep in (0, 1):
                ss = [s for s in cvs if s.startswith('random_rep%d' % rep)]
                if len(ss) == 5:
                    yv = np.concatenate([Md[z['splits'][s][1], t] for s in ss])
                    pv = np.concatenate([rr[s]['pred'] for s in ss])
                    r2s.append(pooled_r2(yv, pv))
            rows.append(dict(col=t, target=mids[t], final_family=fin['best'] if ok else None, q90_tool=q, cv_coverage_dev=cal['coverage'],
                             n_errors=len(errs), cv_R2_dev=float(np.nanmean(r2s)) if r2s else np.nan))
            if ok:
                for h, p_ in zip(H, fin['pred']):
                    prow.append((t, mids[t], 'TOOL', ids[h], int(h), float(p_), float(p_ - q), float(p_ + q)))
        f1 = OUT + '/frozen/IPK_s%d_tool_dev.csv' % seed
        f2 = OUT + '/frozen/IPK_s%d_tool_heldout_predictions.csv' % seed
        pd.DataFrame(rows).to_csv(f1, index=False, lineterminator='\n', float_format='%.12g')
        pd.DataFrame(prow, columns=['col', 'target', 'layer', 'line_id', 'row', 'pred', 'lo90', 'hi90']).to_csv(f2, index=False, lineterminator='\n', float_format='%.12g')
        man['files'][os.path.basename(f1)] = sha(f1)
        man['files'][os.path.basename(f2)] = sha(f2)
    p = OUT + '/frozen/FROZEN_MANIFEST.json'
    if os.path.exists(p):
        old = json.load(open(p))
        for k, v in old['files'].items():
            assert man['files'].get(k, v) == v, 'fixed file changed: ' + k
            man['files'].setdefault(k, v)
    json.dump(man, open(p, 'w'), indent=1)
    log('freeze done', n_files=len(man['files']))


# ------------------------------------------------------------------------------------------------ evaluation (reads held-out values)
def r_r2(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    n = int(m.sum())
    if n < 10:
        return np.nan, np.nan, n
    yt, yp = y[m], p[m]
    sst = float(np.sum((yt - yt.mean()) ** 2))
    if sst <= 1e-12:
        r = np.nan
    else:                                                           # constant prediction: r = 0 (Methods)
        r = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
    return r, (float(1 - np.sum((yt - yp) ** 2) / sst) if sst > 1e-12 else np.nan), n


def topmask(E, q):
    """practical_analysis.topmask unchanged."""
    k = int(np.ceil(q * len(E)))
    m = np.zeros(len(E), bool)
    m[np.argsort(-E, kind='stable')[:k]] = True
    return m


def auc(score, lab):
    from scipy.stats import rankdata
    n1 = int(lab.sum()); n0 = len(lab) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    R = rankdata(score)
    return float((R[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def slope_int(o, p):
    v = np.var(p)
    s = float(np.cov(p, o, bias=True)[0, 1] / v) if v > 0 else np.nan
    return s, float(np.mean(o) - s * np.mean(p))


def estimands(d, key, boot=True):
    """d: per-metabolite frame with E_D, A1, R2, r (finite R2 only); optional cov, n_obs, hw_sd."""
    from scipy.stats import spearmanr
    d = d[np.isfinite(d.r)]
    E, A, o, r = (d[c].to_numpy(float) for c in ('E_D', 'A1', 'R2', 'r'))
    n = len(d)
    out = dict(n_metabolites=n, median_r=float(np.median(r)), median_R2=float(np.median(o)))

    def stats_(i):
        rho = spearmanr(E[i], o[i])[0]
        s, b = slope_int(o[i], A[i])
        s0, _ = slope_int(o[i], E[i])
        hit = r[i] >= 0.3
        m = topmask(E[i], 0.25)
        return np.array([rho, s, b, s0, float(np.median(np.abs(A[i] - o[i]))), float(np.median(A[i] - o[i])),
                         float(hit[m].mean()), float(hit.mean()), float(np.median(r[i])), float(np.median(o[i]))])
    names = ['rho_ED_R2', 'A1_slope', 'A1_intercept', 'A0_slope', 'A1_MAE', 'A1_bias', 'triage_top25_share_r03', 'all_share_r03',
             'median_r', 'median_R2']
    out.update({k: float(v) for k, v in zip(names, stats_(np.arange(n)))})
    out['triage_top25_n'] = int(topmask(E, 0.25).sum())
    out['AUC_ED_r03'] = auc(E, r >= 0.3)
    if boot and n >= 10:
        rng = np.random.default_rng([MAIN_SEED, key])
        B = np.array([stats_(rng.integers(0, n, n)) for _ in range(NBOOT)])
        for k, col in zip(names, B.T):
            out[k + '_lo'], out[k + '_hi'] = (float(x) for x in np.nanpercentile(col, [2.5, 97.5]))
    if 'cov' in d and d['cov'].notna().any():
        dc = d[d['cov'].notna()]
        cv, no = dc['cov'].to_numpy(float), dc.n_obs.to_numpy(float)
        out['coverage_pooled'] = float(np.sum(cv * no) / np.sum(no))
        out['coverage_median_per_metabolite'] = float(np.median(cv))
        out['frac_metabolites_coverage_ge_0.80'] = float(np.mean(cv >= 0.80))
        out['median_halfwidth_over_sd'] = float(dc['hw_sd'].median())
        if boot and len(dc) >= 10:
            rng = np.random.default_rng([MAIN_SEED, key, 9])
            bt = [np.sum(cv[i] * no[i]) / np.sum(no[i]) for i in (rng.integers(0, len(dc), len(dc)) for _ in range(NBOOT))]
            out['coverage_pooled_lo'], out['coverage_pooled_hi'] = (float(x) for x in np.percentile(bt, [2.5, 97.5]))
    return out


def cmd_evaluate():
    man = json.load(open(OUT + '/frozen/FROZEN_MANIFEST.json'))
    for f, h in man['files'].items():
        assert sha(OUT + '/frozen/' + f) == h, 'fixed file changed after hashing: ' + f
    log('evaluate: fixed hashes verified', n=len(man['files']))
    per, summ = [], []
    for ds in DATASETS:
        D = load(ds)
        Yfull = np.asarray(D['Y'], float)
        for seed in SEEDS:
            f1, f2 = OUT + '/frozen/%s_s%d_dev.csv' % (ds, seed), OUT + '/frozen/%s_s%d_heldout_predictions.csv' % (ds, seed)
            if not os.path.exists(f2):
                continue
            H, dev = sets(ds, seed)
            DV = pd.read_csv(f1)
            PR = pd.read_csv(f2, dtype={'line_id': str})
            parts = [(L, PR[PR.layer == L]) for L in LAYERS[ds]]
            ft = OUT + '/frozen/IPK_s%d_tool_heldout_predictions.csv' % seed
            TD = None
            if ds == 'IPK' and os.path.exists(ft):
                parts.append(('TOOL', pd.read_csv(ft, dtype={'line_id': str})))
                TD = pd.read_csv(OUT + '/frozen/IPK_s%d_tool_dev.csv' % seed).set_index('col')
            for _, dv in DV.iterrows():
                j = int(dv.col)
                lf = labfn(D, Yfull[:, j])
                yH = lf(dev, H)[1]                                   # CUBIC: order spline fitted on development rows only
                for L, P in parts:
                    pp = P[P.col == j]
                    if not len(pp):
                        continue
                    assert pp.row.tolist() == H.tolist()
                    p, lo, hi = (pp[k].to_numpy(float) for k in ('pred', 'lo90', 'hi90'))
                    r, r2, nn = r_r2(yH, p)
                    m = np.isfinite(yH)
                    cov = float(np.mean((yH[m] >= lo[m]) & (yH[m] <= hi[m]))) if m.sum() >= 10 and np.all(np.isfinite(hi[m])) else np.nan
                    sd = float(np.std(yH[m])) if m.sum() >= 10 else np.nan
                    rec = dict(dataset=ds, seed=seed, main_split=seed == MAIN_SEED, layer=L, col=j, target=dv.target, compound=dv.compound,
                               n_heldout_obs=nn, N_dev=dv.N_dev, h2_dev=dv.h2, M_e_dev=dv.M_e, E_D=dv.E_D, A1=dv.A1,
                               internal_R2=(dv.get('internal_R2_' + L, np.nan) if L != 'TOOL' else TD.loc[j, 'cv_R2_dev']),
                               heldout_r=r, heldout_R2=r2, cover90=cov, q90=float((hi[0] - lo[0]) / 2),
                               halfwidth_over_sd=float((hi[0] - lo[0]) / 2 / sd) if sd and sd > 0 else np.nan)
                    if L == 'TOOL':
                        rec['tool_family_dev'] = TD.loc[j, 'final_family']
                    per.append(rec)
    PM = pd.DataFrame(per)
    os.makedirs(OUT + '/eval', exist_ok=True)
    PM.to_csv(OUT + '/eval/per_metabolite_all_seeds.csv', index=False, lineterminator='\n', float_format='%.10g')
    key = 0
    for (ds, seed, L), g in PM.groupby(['dataset', 'seed', 'layer'], sort=False):
        d = g[np.isfinite(g.heldout_R2) & np.isfinite(g.E_D)].rename(columns=dict(heldout_R2='R2', heldout_r='r', cover90='cov',
                                                                                  n_heldout_obs='n_obs', halfwidth_over_sd='hw_sd'))
        key += 1
        e = estimands(d, key, boot=(seed == MAIN_SEED))
        H, dev = sets(ds, seed)
        summ.append(dict(dataset=ds, seed=seed, main_split=seed == MAIN_SEED, layer=L, n_heldout_lines=len(H), n_development_lines=len(dev),
                         n_metabolites_total=len(g), **e))
    S = pd.DataFrame(summ)
    S.to_csv(OUT + '/eval/summary_all_seeds.csv', index=False, lineterminator='\n', float_format='%.10g')
    # rice flag-leaf rows from the existing A4 analysis, same estimand code (LIN-G held-out R2 and r)
    A4 = pd.read_csv(IN + '/a4/expectation_A4_flagleaf_blind.csv')
    ST = pd.read_csv(IN + '/a4/per_metabolite_r_LING_stored.csv', dtype={'target_id': str})
    rows = []
    for k, (tr, pop) in enumerate((('WW', 'Flagleaf_WW'), ('WL', 'Flagleaf_WL'), ('DELTA', 'Flagleaf_WLminusWW'))):
        a = A4[A4.trait == tr].copy()
        s = ST[ST.dataset == pop].set_index('target_id')
        a['r'] = [s.loc[str(int(c)), 'r_LING'] if str(int(c)) in s.index else np.nan for c in a.source_column]
        d = a[np.isfinite(a.blind_R2_LING) & np.isfinite(a.E_D)].rename(columns=dict(blind_R2_LING='R2', pred_A1='A1'))
        d = d.assign(cov=d.blind_cover90, n_obs=d.n_blind_obs, hw_sd=d.blind_halfwidth_over_sd)
        e = estimands(d, 900 + k)
        rows.append(dict(dataset='rice_flagleaf_' + tr, seed=20261118, main_split=True, layer='G', n_heldout_lines=100, n_development_lines=171,
                         n_metabolites_total=len(a), coverage_note='interval of the selected production model (A4), not LIN-G', **e))
    pd.DataFrame(rows).to_csv(OUT + '/eval/summary_rice_flagleaf_A4.csv', index=False, lineterminator='\n', float_format='%.10g')
    log('evaluate done', n_per=len(PM), n_summary=len(S))


if __name__ == '__main__':
    cmd = sys.argv[1]
    try:
        if cmd == 'split':
            cmd_split()
        elif cmd == 'dev':
            dsl = DATASETS if sys.argv[2] == 'all' else sys.argv[2].split(',')
            a = sys.argv[3]
            sl = SEEDS if a == 'all' else ([MAIN_SEED] if a == 'main' else (SEEDS[1:] if a == 'stab' else [int(x) for x in a.split(',')]))
            cmd_dev(list(dsl), sl, int(sys.argv[4]))
        elif cmd == 'tool':
            tg = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else None
            cmd_tool(int(sys.argv[2]), int(sys.argv[3]), tg)
        elif cmd == 'freeze':
            cmd_freeze()
        elif cmd == 'evaluate':
            cmd_evaluate()
        elif cmd == 'selftest':
            ctx = Ctx(sys.argv[2], MAIN_SEED)
            t0 = time.time()
            r = ctx.target(int(sys.argv[3]))
            log('selftest', ds=sys.argv[2], secs=round(time.time() - t0, 1), E_D=r['E_D'], h2=r['h2'], M_e=r['M_e'], N=r['N_dev'],
                layers={L: {k: v for k, v in x.items() if k in ('internal_R2', 'q90', 'alpha_final', 'stack_final')} for L, x in r['layers'].items()})
        else:
            raise ValueError(cmd)
    except Exception as e:
        log('FAILED', cmd=' '.join(sys.argv[1:]), error=repr(e), tb=traceback.format_exc()[-3000:])
        raise
