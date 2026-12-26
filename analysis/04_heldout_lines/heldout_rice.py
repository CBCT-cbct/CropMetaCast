"""heldout_rice.py -- paper 1: held-out-line tests for the rice TRAINING datasets HZAU leaf (524 lines, 840 metabolites),
HZAU grain (502, 837) and Rice210 (210 RILs, 683; G and T), with the design used for maize/canola (heldout_run.py, 2026-11-20).
Runs inside the lane container (lane key hol; /work = node003_lane/tasks/hol; this task lives in /work/rice_20261124).

Subcommands
  prep                  HZAU production-atlas K = segment grm (rc.grm) on geno529 rows of each tissue (expectation definition);
                        label-free, written once with sha256.
  split                 held-out line lists. Rice210: numpy default_rng(seed).permutation(210), first round(0.2 n) held out.
                        HZAU: ONE permutation over the 529-accession union (geno529 row order), first round(0.2*529) accessions
                        held out; each tissue holds out its own lines among them, so shared accessions are held out in both.
  dev DS SEED NPROC     development lines only (held-out rows NaN at load): h2 (segment REMLX, h2_from_fit, atlas K), N, M_e, E_D,
                        A1; 2:2:6 (2 repeats x 5 folds) of the atlas linear arms LIN-G (GBLUP; rc.REMLX), LIN-T (Rice210: atlas
                        KernelRidge on block_kernel of the atlas T features, grid cv_linear.WIDE, unscaled loss), LIN-GT
                        (cv_linear.stack); split-conformal q90 (A4 rule); final fit on all development lines.
  tool DS SEED NPROC    rice production procedure (rice_production_lib.fit_all_candidates: LIN-G/ENET/KRR for HZAU; LIN-G/LIN-T/LIN-GT/WK/
                        BLEND/ENET/KRR for Rice210; inner 5-fold selection, production inner seed recipe) re-run on development lines:
                        random 5-fold x 2 for the q90 (production rice deploy rule: np.quantile of pooled |OOF residual|, 0.9), then the
                        final refit predicting held-out lines. Inputs are the production data bundles (K_G, K_T, G_raw, T_raw).
  freeze                hashes all development-stage prediction files before any held-out value is read.
  evaluate              reads held-out values; per-metabolite r, R2, coverage; estimands with bootstrap CIs.
"""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, json, time, math, pickle, hashlib, traceback
import multiprocessing as mp
import numpy as np
import pandas as pd

W = '/work'
R = W + '/rice_20261124'
IN, OUT = R + '/in', R + '/out'
sys.path.insert(0, W + '/code/rt/out/scripts')
sys.path.insert(0, R + '/code')
import atlas_common as C          # noqa: E402  (portable atlas_ext runtime, unchanged)
import atlas_models as Mo         # noqa: E402
rc, rl = C.rc, C.rl

MAIN_SEED = 20261120
SEEDS = [MAIN_SEED] + [20261121 + i for i in range(10)]
DATASETS = ('HZAU_leaf', 'HZAU_grain', 'Rice210')
LAYERS = {'HZAU_leaf': ('G',), 'HZAU_grain': ('G',), 'Rice210': ('G', 'T', 'GT')}
FRZ = json.load(open(W + '/in/expectation_frozen_rules.json'))
A1_A, A1_C = float(FRZ['rule_A1']['a']), float(FRZ['rule_A1']['c'])
assert abs(A1_A - 0.5744603581651828) < 1e-15 and abs(A1_C + 0.019003336526991817) < 1e-15
NBOOT = 2000
CHUNK = 40
R33_BASE_SEED = 20261133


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
def r33z(ds):
    return np.load(IN + '/production/%s.npz' % ds, allow_pickle=True)


def ids_of(ds):
    return [str(x) for x in r33z(ds)['ids']]


def load(ds):
    z = r33z(ds)
    if ds.startswith('HZAU'):
        tis = ds.split('_')[1]
        L = pd.read_csv(IN + '/hzau/hzau_%s_lines.csv' % tis)
        assert L.accession.astype(str).tolist() == [str(x) for x in z['ids']] and np.array_equal(L.geno_row.values, z['geno_rows'])
        K = np.load(OUT + '/prep/K_%s.npy' % ds)
        D = dict(name=ds, ids=[str(x) for x in z['ids']], targets=[str(t) for t in z['targets']], compounds=[str(t) for t in z['targets']],
                 Y=np.asarray(z['Y'], float), K=K, X=None, x_kind=None)
    else:
        meta = json.load(open(IN + '/rice210_atlas/metadata.json'))
        D = dict(name='Rice210', ids=[str(x) for x in meta['ids']], targets=list(meta['targets']), compounds=list(meta['compounds']),
                 Y=np.load(IN + '/rice210_atlas/Y.npy').astype(float), K=np.load(IN + '/rice210_atlas/K.npy'),
                 X=np.load(IN + '/rice210_atlas/X.npy', mmap_mode='r'), x_kind=meta['x_kind'])
        assert D['ids'] == [str(x) for x in z['ids']] and np.allclose(D['Y'], np.asarray(z['Y'], float))
    D['KM'] = D['K']
    D['n'] = len(D['ids'])
    assert D['Y'].shape[0] == D['n'] == D['K'].shape[0]
    return D


def labfn(D, y):
    """atlas atlas labels() for non-CUBIC, non-WiDiv datasets and expectation identity labels: identity."""
    y = np.asarray(y, float)
    return lambda a, b: (y[a], y[b])


def split_path(ds, seed):
    return OUT + '/splits/%s_seed%d.csv' % (ds, seed)


def sets(ds, seed):
    sp = pd.read_csv(split_path(ds, seed), dtype={'line_id': str})
    assert sp.line_id.tolist() == ids_of(ds)
    return np.flatnonzero(sp.set == 'heldout'), np.flatnonzero(sp.set == 'development')


def folds_226(dev, rep, seed):
    rng = np.random.default_rng([seed, int(rep)])
    ch = np.array_split(rng.permutation(np.asarray(dev)), 5)
    out = []
    for i in range(5):
        v = (i + 1) % 5
        tr = np.sort(np.concatenate([ch[j] for j in range(5) if j not in (i, v)]))
        out.append((tr, np.sort(ch[v]), np.sort(ch[i])))
    return out


def conformal_q(abs_res, level=0.90):
    r = np.asarray(abs_res, float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 10:
        return np.nan
    k = min(n, math.ceil((n + 1) * level))
    return float(np.sort(r)[k - 1])


def m_e(K):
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


# ------------------------------------------------------------------------------------------------ prep / split
def cmd_prep():
    os.makedirs(OUT + '/prep', exist_ok=True)
    G = np.load(IN + '/hzau/geno529_dosage_int8.npy').astype(np.float64)
    G[~np.isin(G, [0.0, 1.0, 2.0])] = np.nan
    me = json.load(open(IN + '/expectation_me.json'))['datasets']
    man = {}
    for tis in ('leaf', 'grain'):
        p = OUT + '/prep/K_HZAU_%s.npy' % tis
        rows = pd.read_csv(IN + '/hzau/hzau_%s_lines.csv' % tis).geno_row.values
        K, nk = rc.grm(G[rows])
        assert abs(m_e(K) - me['HZAU_' + tis]['M_e']) < 1e-9
        np.save(p, K)
        man[os.path.basename(p)] = dict(sha256=sha(p), markers_kept=int(nk), M_e_all_lines=m_e(K))
    json.dump(man, open(OUT + '/prep/prep_manifest.json', 'w'), indent=1)
    log('prep done', **{k: v['M_e_all_lines'] for k, v in man.items()})


def cmd_split():
    os.makedirs(OUT + '/splits', exist_ok=True)
    man = {}
    Ls = {t: pd.read_csv(IN + '/hzau/hzau_%s_lines.csv' % t) for t in ('leaf', 'grain')}
    U = pd.concat(Ls.values())[['accession', 'geno_row']].drop_duplicates().sort_values('geno_row')
    assert U.accession.is_unique and len(U) == 529
    union_ids = U.accession.astype(str).tolist()
    for seed in SEEDS:
        # HZAU: one permutation over the 529-accession union -> same accessions held out in both tissues
        perm = np.random.default_rng(seed).permutation(len(union_ids))
        nu = int(round(0.2 * len(union_ids)))
        hu = set(union_ids[i] for i in perm[:nu])
        pu = OUT + '/splits/HZAU_union_seed%d.csv' % seed
        assert not os.path.exists(pu)
        pd.DataFrame(dict(geno_row=U.geno_row.values, line_id=union_ids, set=['heldout' if a in hu else 'development' for a in union_ids])).to_csv(pu, index=False, lineterminator='\n')
        man[os.path.basename(pu)] = dict(sha256=sha(pu), n=len(union_ids), n_heldout=nu, seed=seed,
                                         rule='numpy default_rng(seed).permutation(529) over the HZAU leaf+grain accession union in geno529 row order; first round(0.2*529) accessions held out')
        for ds in DATASETS:
            ids = ids_of(ds)
            n = len(ids)
            p = split_path(ds, seed)
            assert not os.path.exists(p), 'split files are never rewritten: ' + p
            if ds.startswith('HZAU'):
                ho = np.array([i in hu for i in ids])
                rule = 'held out = this tissue\'s lines among the held-out accessions of HZAU_union_seed%d.csv' % seed
            else:
                perm = np.random.default_rng(seed).permutation(n)
                ho = np.zeros(n, bool)
                ho[perm[:int(round(0.2 * n))]] = True
                rule = 'numpy default_rng(seed).permutation(n); first round(0.2 n) rows held out; row order = production input order'
            pd.DataFrame(dict(row=np.arange(n), line_id=ids, set=np.where(ho, 'heldout', 'development'))).to_csv(p, index=False, lineterminator='\n')
            man[os.path.basename(p)] = dict(sha256=sha(p), n=n, n_heldout=int(ho.sum()), n_development=int(n - ho.sum()), seed=seed, rule=rule)
    json.dump(dict(written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), main_seed=MAIN_SEED, files=man),
              open(OUT + '/splits/split_manifest.json', 'w'), indent=1)
    log('split done', n_files=len(man), main={k: v['n_heldout'] for k, v in man.items() if str(MAIN_SEED) in k})


# ------------------------------------------------------------------------------------------------ development stage (linear arms)
class Ctx:
    def __init__(self, ds, seed):
        self.D = D = load(ds)
        self.ds, self.seed = ds, seed
        self.H, self.dev = sets(ds, seed)
        Y = np.asarray(D['Y'], float).copy()
        Y[self.H, :] = np.nan
        self.Y = Y
        self.folds = [(rep, i, tr, va, te) for rep in (0, 1) for i, (tr, va, te) in enumerate(folds_226(self.dev, rep, seed))]
        self.has_T = D['X'] is not None
        self.reml, self.tl, self.tp = {}, {}, {}
        self.Me = m_e(D['KM'][np.ix_(self.dev, self.dev)])
        self.grid = np.asarray(rl.WIDE, float)

    def g_fit(self, rows, y, ev):
        key = np.asarray(rows, np.int64).tobytes()
        K = self.D['K']
        if key not in self.reml:
            if len(self.reml) > 14:
                self.reml = {}
            self.reml[key] = rc.REMLX(K[np.ix_(rows, rows)])
        fit = self.reml[key].fit(y, np.ones((len(rows), 1)))      # atlas_models.Genetics.fit algebra
        return fit['beta'][0] + K[np.ix_(ev, rows)] @ fit['alpha']

    def t_level(self, a, b):
        key = (np.asarray(a, np.int64).tobytes(), np.asarray(b, np.int64).tobytes())
        if key not in self.tl:
            D = self.D
            st = Mo.feature_fit(D, a)                               # atlas atlas feature_state(X[a], 'array')
            cols = np.flatnonzero(st['keep'])
            self.tl[key] = rc.block_kernel(Mo.feature_matrix(D, a, st, cols), Mo.feature_matrix(D, b, st, cols))
        return key

    def t_path(self, a, b, ma, ya):
        key = self.t_level(a, b)
        pk = (key, ma.tobytes())
        if pk not in self.tp:
            if len(self.tp) > 40:
                self.tp = {}
            A, B = self.tl[key]
            self.tp[pk] = Mo.KernelRidge(A, B, ma)
        return self.tp[pk].path(ya[ma], self.grid)

    def stack(self, yv, Tv, Gv, Tp, Gp):
        pred, info = rl.stack(dict(ytr=yv, oof=Tv, pred=Tp), dict(oof=Gv, pred=Gp))
        return pred, dict(wT=info['wT'], wG=info['wG'], b0=info['b0'])

    def target(self, j):
        D, dev, H = self.D, self.dev, self.H
        y = self.Y[:, j]
        lf = labfn(D, y)
        n = D['n']
        out = dict(col=j, target=D['targets'][j], compound=D['compounds'][j])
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
                lo = np.sum((Pv[:, mb] - yva[mb]) ** 2, axis=1)      # tune_predict loss, non-CUBIC branch (scale 1)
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


NT = {'HZAU_leaf': 840, 'HZAU_grain': 837, 'Rice210': 683}


def chunks_of(ds, size=CHUNK):
    return [list(c) for c in np.array_split(np.arange(NT[ds]), math.ceil(NT[ds] / size))]


def cmd_dev(ds_list, seed_list, nproc):
    assert os.path.exists(OUT + '/splits/split_manifest.json')
    jobs = [(ds, seed, ch, ui) for seed in seed_list for ds in ds_list for ui, ch in enumerate(chunks_of(ds))]
    jobs.sort(key=lambda j: (j[0] != 'Rice210', j[1], j[3]))
    log('dev start', n_units=len(jobs), nproc=nproc, datasets=ds_list, seeds=seed_list)
    t0 = time.time()
    with mp.get_context('fork').Pool(nproc, maxtasksperchild=4) as pool:
        for k, (ui, t) in enumerate(pool.imap_unordered(_dev_worker, jobs, chunksize=1)):
            if k % 20 == 0 or k == len(jobs) - 1:
                log('dev progress', done=k + 1, total=len(jobs), last_secs=t, wall=round(time.time() - t0))
    log('dev done', wall=round(time.time() - t0))


# ------------------------------------------------------------------------------------------------ rice production procedure (production)
_TD = {}


def _rbf_cached():
    """Exact speed-up: sklearn rbf_kernel = exp(-gamma * squared euclidean distances); krr_fit calls it with the same two
    (X, Y) pairs for three gammas, so the distance matrices are cached by object identity (references held, so ids cannot be
    reused). Values are identical to sklearn's (checked in selftest)."""
    from sklearn.metrics.pairwise import rbf_kernel as _sk
    from sklearn.metrics.pairwise import euclidean_distances
    cache = {}

    def rbf(X, Y=None, gamma=None):
        if Y is None:
            return _sk(X, None, gamma=gamma)
        key = (id(X), id(Y))
        if key not in cache:
            if len(cache) >= 4:
                cache.clear()
            cache[key] = (X, Y, euclidean_distances(X, Y, squared=True))
        K = cache[key][2] * (-gamma)
        np.exp(K, K)
        return K
    return rbf


def _tool_init(ds):
    if _TD.get('ds') == ds:
        return
    _TD.clear()
    import rice_production_lib as R33
    R33.rbf_kernel = _rbf_cached()
    z = r33z(ds)
    _TD.update(ds=ds, R33=R33, Y=np.asarray(z['Y'], float), K_G=np.asarray(z['K_G'], float),
               K_T=np.asarray(z['K_T'], float) if 'K_T' in z.files else None,
               T_raw=np.asarray(z['T_raw'], np.float32) if 'T_raw' in z.files else None,
               G_raw=np.asarray(z['G_raw'], np.float32) if 'G_raw' in z.files else None)


def tool_splits(ds, seed):
    import rice_production_lib as R33
    H, dev = sets(ds, seed)
    sp = []
    for rep in (0, 1):                                              # production random 5-fold x 2, positions mapped to development lines
        for fi, (tr, te) in enumerate(R33.random_folds(len(dev), k=5, seed=R33_BASE_SEED + rep)):
            sp.append(('random%d' % rep, fi, dev[tr], dev[te]))
    sp.append(('final', 0, dev, H))
    return sp, H, dev


def _tool_worker(args):
    ds, seed, cols, ui = args
    dest = OUT + '/tool/units/%s_s%d_%03d.pkl' % (ds, seed, ui)
    if os.path.exists(dest):
        return ui, 'cached'
    if os.environ.get('HOL_CLAIM') == '1':                          # claim files: concurrent jobs never compute the same unit
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        try:
            os.close(os.open(dest + '.claim', os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return ui, 'claimed elsewhere'
    t0 = time.time()
    _tool_init(ds)
    R33 = _TD['R33']
    sp, H, dev = tool_splits(ds, seed)
    code = {'random0': 1, 'random1': 2, 'final': 4}
    out = []
    for t in cols:
        y = _TD['Y'][:, t].copy()
        y[H] = np.nan                                               # held-out values never enter
        rec = dict(t=t, oof={'random0': np.full(len(y), np.nan), 'random1': np.full(len(y), np.nan)}, sel={}, error=None)
        try:
            for sname, fi, tr, te in sp:
                levels = R33.build_levels(tr, te, inner_seed=[R33_BASE_SEED, 3, code[sname], int(t), fi])
                results, best = R33.fit_all_candidates(y, levels, _TD['K_G'], K_T=_TD['K_T'], Traw=_TD['T_raw'], Graw=_TD['G_raw'])
                rec['sel']['%s_%d' % (sname, fi)] = best
                if sname == 'final':
                    rec['final_pred'] = np.asarray(results[best]['pred'], float)
                    rec['final_family'] = best
                    rec['final_inner_mse'] = {k: float(v['inner_mse']) for k, v in results.items()}
                else:
                    rec['oof'][sname][te] = results[best]['pred']
        except Exception as e:  # noqa: BLE001
            rec['error'] = '%s: %s' % (type(e).__name__, e)
        out.append(rec)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    pickle.dump(dict(ds=ds, seed=seed, cols=cols, results=out, secs=time.time() - t0), open(dest + '.tmp', 'wb'))
    os.replace(dest + '.tmp', dest)
    return ui, round(time.time() - t0, 1)


TOOL_CHUNK = {'HZAU_leaf': 5, 'HZAU_grain': 5, 'Rice210': 8}


def cmd_tool(ds_list, seed_list, nproc, targets=None):
    jobs = []
    for seed in seed_list:
        for ds in ds_list:
            ch = chunks_of(ds, TOOL_CHUNK[ds]) if targets is None else [targets]
            jobs += [(ds, seed, c_, ui if targets is None else 900 + ui) for ui, c_ in enumerate(ch)]
    order = os.environ.get('HOL_ORDER', 'fwd')                      # unit order only; results do not depend on it
    if order == 'rev':
        jobs = jobs[::-1]
    elif order == 'grainfirst':
        jobs.sort(key=lambda j: ({'HZAU_grain': 0, 'Rice210': 1, 'HZAU_leaf': 2}[j[0]], j[1], j[3]))
    log('tool start', n_units=len(jobs), nproc=nproc, datasets=ds_list, seeds=seed_list, order=order)
    t0 = time.time()
    with mp.get_context('fork').Pool(nproc, maxtasksperchild=20) as pool:
        for k, (ui, t) in enumerate(pool.imap_unordered(_tool_worker, jobs, chunksize=1)):
            if k % 20 == 0 or k == len(jobs) - 1:
                log('tool progress', done=k + 1, total=len(jobs), last_secs=t, wall=round(time.time() - t0))
    log('tool done', wall=round(time.time() - t0))


# ------------------------------------------------------------------------------------------------ freeze
def cmd_freeze():
    os.makedirs(OUT + '/frozen', exist_ok=True)
    man = dict(written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), files={})
    for ds in DATASETS:
        ids = ids_of(ds)
        Yraw = np.asarray(r33z(ds)['Y'], float) if ds.startswith('HZAU') else np.load(IN + '/rice210_atlas/Y.npy').astype(float)
        for seed in SEEDS:
            H, dev = sets(ds, seed)
            units = [OUT + '/dev/units/%s_s%d_%03d.pkl' % (ds, seed, ui) for ui in range(len(chunks_of(ds)))]
            f1 = OUT + '/frozen/%s_s%d_dev.csv' % (ds, seed)
            if all(os.path.exists(u) for u in units) and not os.path.exists(f1):
                res = []
                for u in units:
                    res += pickle.load(open(u, 'rb'))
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
                f2 = OUT + '/frozen/%s_s%d_heldout_predictions.csv' % (ds, seed)
                pd.DataFrame(drows).to_csv(f1, index=False, lineterminator='\n', float_format='%.12g')
                pd.DataFrame(prows, columns=['col', 'target', 'layer', 'line_id', 'row', 'pred', 'lo90', 'hi90']).to_csv(f2, index=False, lineterminator='\n', float_format='%.12g')
                man['files'][os.path.basename(f1)] = sha(f1)
                man['files'][os.path.basename(f2)] = sha(f2)
            tunits = [OUT + '/tool/units/%s_s%d_%03d.pkl' % (ds, seed, ui) for ui in range(len(chunks_of(ds, TOOL_CHUNK[ds])))]
            g1 = OUT + '/frozen/%s_s%d_tool_dev.csv' % (ds, seed)
            if all(os.path.exists(u) for u in tunits) and not os.path.exists(g1):
                Md = Yraw.copy()
                Md[H] = np.nan                                      # development values only
                targets = [str(t) for t in r33z(ds)['targets']]
                rows, prow = [], []
                for u in tunits:
                    for rr in pickle.load(open(u, 'rb'))['results']:
                        t = rr['t']
                        y = Md[:, t]
                        if rr['error'] is not None:
                            rows.append(dict(col=t, target=targets[t], error=rr['error']))
                            continue
                        res_ = [np.abs(y[dev] - rr['oof'][s][dev]) for s in ('random0', 'random1')]
                        pooled = np.concatenate(res_)
                        pooled = pooled[np.isfinite(pooled)]
                        q = float(np.quantile(pooled, 0.9)) if len(pooled) >= 10 else np.nan   # production rice deploy rule
                        sels = list(rr['sel'].values())
                        rows.append(dict(col=t, target=targets[t], final_family=rr['final_family'], q90_tool=q, n_resid=len(pooled),
                                         cv_R2_dev=float(np.nanmean([pooled_r2(y[dev], rr['oof'][s][dev]) for s in ('random0', 'random1')])),
                                         cv_coverage_dev=float(np.mean(pooled <= q)) if len(pooled) else np.nan,
                                         most_selected=max(set(sels), key=sels.count), error=None))
                        for h, p_ in zip(H, rr['final_pred']):
                            prow.append((t, targets[t], 'TOOL', ids[h], int(h), float(p_), float(p_ - q), float(p_ + q)))
                g2 = OUT + '/frozen/%s_s%d_tool_heldout_predictions.csv' % (ds, seed)
                pd.DataFrame(rows).sort_values('col').to_csv(g1, index=False, lineterminator='\n', float_format='%.12g')
                pd.DataFrame(prow, columns=['col', 'target', 'layer', 'line_id', 'row', 'pred', 'lo90', 'hi90']).sort_values(['col', 'row']).to_csv(
                    g2, index=False, lineterminator='\n', float_format='%.12g')
                man['files'][os.path.basename(g1)] = sha(g1)
                man['files'][os.path.basename(g2)] = sha(g2)
    p = OUT + '/frozen/FROZEN_MANIFEST.json'
    if os.path.exists(p):
        old = json.load(open(p))
        for k, v in old['files'].items():
            assert man['files'].get(k, v) == v, 'locked file changed: ' + k
            man['files'].setdefault(k, v)
    json.dump(man, open(p, 'w'), indent=1)
    log('freeze done', n_files=len(man['files']))


# ------------------------------------------------------------------------------------------------ evaluation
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


def cmd_evaluate():
    man = json.load(open(OUT + '/frozen/FROZEN_MANIFEST.json'))
    for f, h in man['files'].items():
        assert sha(OUT + '/frozen/' + f) == h, 'locked file changed after hashing: ' + f
    log('evaluate: fixed hashes verified', n=len(man['files']))
    per = []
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
            ft = OUT + '/frozen/%s_s%d_tool_heldout_predictions.csv' % (ds, seed)
            TD = None
            if os.path.exists(ft):
                parts.append(('TOOL', pd.read_csv(ft, dtype={'line_id': str})))
                TD = pd.read_csv(OUT + '/frozen/%s_s%d_tool_dev.csv' % (ds, seed)).set_index('col')
            for _, dv in DV.iterrows():
                j = int(dv.col)
                yH = Yfull[H, j]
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
    log('evaluate done', n_per=len(PM))


def cmd_selftest(ds, j, tool=False):
    t0 = time.time()
    if not tool:
        r = Ctx(ds, MAIN_SEED).target(j)
        log('selftest dev', ds=ds, secs=round(time.time() - t0, 1), E_D=r['E_D'], h2=r['h2'], M_e=r['M_e'], N=r['N_dev'],
            layers={L: {k: v for k, v in x.items() if k in ('internal_R2', 'q90', 'alpha_final', 'stack_final')} for L, x in r['layers'].items()})
    else:
        _tool_init(ds)
        R33 = _TD['R33']
        sp, H, dev = tool_splits(ds, MAIN_SEED)
        y = _TD['Y'][:, j].copy(); y[H] = np.nan
        sname, fi, tr, te = sp[0]
        levels = R33.build_levels(tr, te, inner_seed=[R33_BASE_SEED, 3, 1, j, fi])
        from sklearn.metrics.pairwise import rbf_kernel as _sk
        st = R33.feature_state(_TD['G_raw'][levels[0][0]], floor=R33.KRR_VAR_FLOOR)
        Xa, cols_ = R33.feature_matrix(_TD['G_raw'], levels[0][0], st)
        Xb, _ = R33.feature_matrix(_TD['G_raw'], levels[0][1], st, cols_)
        f = R33.rbf_kernel
        dmax = max(float(np.max(np.abs(f(Xa, Xa, gamma=g / Xa.shape[1]) - _sk(Xa, Xa, gamma=g / Xa.shape[1])))) for g in (0.5, 1, 2))
        dmax = max(dmax, max(float(np.max(np.abs(f(Xb, Xa, gamma=g / Xa.shape[1]) - _sk(Xb, Xa, gamma=g / Xa.shape[1])))) for g in (0.5, 1, 2)))
        log('rbf cache check', max_abs_diff=dmax)
        t0 = time.time()
        results, best = R33.fit_all_candidates(y, levels, _TD['K_G'], K_T=_TD['K_T'], Traw=_TD['T_raw'], Graw=_TD['G_raw'])
        log('selftest tool (one outer fold)', ds=ds, secs=round(time.time() - t0, 1), best=best, inner={k: v['inner_mse'] for k, v in results.items()})


if __name__ == '__main__':
    cmd = sys.argv[1]
    try:
        if cmd == 'prep':
            cmd_prep()
        elif cmd == 'split':
            cmd_split()
        elif cmd in ('dev', 'tool'):
            dsl = DATASETS if sys.argv[2] == 'all' else sys.argv[2].split(',')
            a = sys.argv[3]
            sl = SEEDS if a == 'all' else ([MAIN_SEED] if a == 'main' else (SEEDS[1:] if a == 'stab' else [int(x) for x in a.split(',')]))
            (cmd_dev if cmd == 'dev' else cmd_tool)(list(dsl), sl, int(sys.argv[4]))
        elif cmd == 'freeze':
            cmd_freeze()
        elif cmd == 'evaluate':
            cmd_evaluate()
        elif cmd == 'selftest':
            cmd_selftest(sys.argv[2], int(sys.argv[3]), len(sys.argv) > 4 and sys.argv[4] == 'tool')
        else:
            raise ValueError(cmd)
    except Exception as e:
        log('FAILED', cmd=' '.join(sys.argv[1:]), error=repr(e), tb=traceback.format_exc()[-3000:])
        raise
