"""practical_run.py -- paper-1 practical value (2026-11-19). Runs inside the lane container, /work = tasks/pv1.
  stored        per-metabolite r and R2 of the linear G model from stored predictions (expectation validation sets, flag-leaf
                held-out lines); HZAU leaf/grain LIN-G refitted (GBLUP, random 5-fold, seed 20261130) because only the
                selected production model's out-of-fold predictions were stored for HZAU.
  lc NPROC      learning curves, linear G (GBLUP, REML) and linear T (ridge, inner 5-fold tuning) at 25/50/75/100% of the
                training lines of each outer fold, 10 repeats of random 5-fold CV, nested subsets, same test lines at
                every fraction. One checkpoint file per (dataset, repeat); existing files are skipped.
  agg           per-target r / R2 table from the learning-curve checkpoints.
  lcg NPROC / aggg   the same learning curves under the relatedness-based split of each dataset (genetic clusters kept
                together: atlas genetic partitions for CUBIC, genetic folds for Rice210 and HZAU leaf,
                genetic folds for IPK); the folds are fixed, the 10 repeats differ in the nested random subsets.
Inputs under /work/in are copies of earlier analysis steps' files (read-only use)."""
import os, sys, json, time
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np
import pandas as pd
from scipy.linalg import eigh
W = '/work'
sys.path.insert(0, W + '/code')
import family_panel_lib as L
IN, OUT = W + '/in', W + '/out'
SEED = 20261119
FRACS = [0.25, 0.5, 0.75, 1.0]
NREP = 10
DATASETS = ['CUBIC_leaf', 'CUBIC_kernel', 'Rice210', 'HZAU_leaf', 'IPK']


def r_r2(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    n = int(m.sum())
    if n < 3:
        return np.nan, np.nan, n
    yt, yp = y[m], p[m]
    sst = float(np.sum((yt - yt.mean()) ** 2))
    if sst < 1e-12:
        return np.nan, np.nan, n
    r = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0   # constant prediction: r = 0 (Methods)
    return r, float(1 - np.sum((yt - yp) ** 2) / sst), n


def gblup_multi(K, Y, tr, te):
    P = np.full((len(te), Y.shape[1]), np.nan)
    F = np.isfinite(Y[tr])
    pats = {}
    for j in range(Y.shape[1]):
        pats.setdefault(F[:, j].tobytes(), []).append(j)
    for js in pats.values():
        a = tr[F[:, js[0]]]
        if len(a) < 10:
            continue
        reml = L.REMLEigen(K[np.ix_(a, a)])
        fit = reml.fit_many(Y[np.ix_(a, js)])
        P[:, js] = L.gblup_predict(K[np.ix_(te, a)], fit['alpha'], fit['beta0'])
    return P


def _grams(X, a, b):
    st = L.feature_state(X[a])
    Xa, cols = L.feature_matrix(X, a, st)
    Xb, _ = L.feature_matrix(X, b, st, cols)
    mean = Xa.mean(axis=0)
    Xa -= mean
    Xb -= mean
    energy = np.mean(np.sum(Xa * Xa, axis=1))
    Xa /= np.sqrt(energy)
    Xb /= np.sqrt(energy)
    return Xa @ Xa.T, Xb @ Xa.T


def _path(Gaa, Gba, mask, Ya, grid):
    """Dual ridge path identical in algebra to family_panel_lib.DualRidgePath (n < p branch), from Gram matrices.
    Returns array (len(grid), n_b, k)."""
    A = Gaa[np.ix_(mask, mask)]
    N = A.shape[0]
    cm = A.mean(axis=0)
    Ac = A - cm[None, :] - cm[:, None] + A.mean()
    Bm = Gba[:, mask]
    Bc = Bm - Bm.mean(axis=1)[:, None] - cm[None, :] + A.mean()
    v, U = eigh(Ac)
    v = np.maximum(v, 0)
    cross = Bc @ U
    ym = Ya.mean(axis=0)
    proj = U.T @ (Ya - ym)
    out = np.empty((len(grid), Gba.shape[0], Ya.shape[1]))
    for gi, fr in enumerate(grid):
        out[gi] = ym[None, :] + cross @ (proj / (v[:, None] + N * fr))
    return out


def ridge_multi(X, Y, levels, grid):
    a_out, b_out = levels[-1]
    k = Y.shape[1]
    P = np.full((len(b_out), k), np.nan)
    Fo = np.isfinite(Y[a_out])
    pats = {}
    for j in range(k):
        pats.setdefault(Fo[:, j].tobytes(), []).append(j)
    grams = [_grams(X, a, b) for a, b in levels]
    pos = {int(r): i for i, r in enumerate(a_out)}
    for js in pats.values():
        fin = Fo[:, js[0]]
        if fin.sum() < 15:
            continue
        loss = np.zeros((len(grid), len(js)))
        for (a, b), (Gaa, Gba) in zip(levels[:-1], grams[:-1]):
            ma = fin[[pos[int(r)] for r in a]]
            mb = fin[[pos[int(r)] for r in b]]
            if ma.sum() < 3 or not mb.any():
                continue
            pr = _path(Gaa, Gba, ma, Y[np.ix_(a[ma], js)], grid)
            loss += np.sum((pr[:, mb, :] - Y[np.ix_(b[mb], js)][None]) ** 2, axis=1)
        best = np.argmin(loss, axis=0)
        Gaa, Gba = grams[-1]
        pr = _path(Gaa, Gba, fin, Y[np.ix_(a_out[fin], js)], grid)
        P[:, js] = pr[best, :, np.arange(len(js))].T
    return P


def _match_cols(Yfull, Ypanel):
    idx = []
    for j in range(Ypanel.shape[1]):
        d = [i for i in range(Yfull.shape[1]) if np.allclose(Yfull[:, i], Ypanel[:, j], equal_nan=True)]
        idx.append(d[0] if d else -1)
    return idx


def load_ds(name):
    if name == 'CUBIC_kernel':
        z = np.load(IN + '/kern/cubic_kernel_YK.npz')
        f0 = json.load(open(IN + '/kern/cubic_kernel_atlas_random_folds.json'))
        return dict(K=z['K'], Y=z['Y'], X=None, targets=[str(t) for t in z['targets']], grid=None, panel=list(range(z['Y'].shape[1])),
                    folds0=[(np.asarray(p['train'], int), np.asarray(p['test'], int)) for p in f0], note='atlas random partition as repeat 0')
    key = {'CUBIC_leaf': 'CUBIC_leaf', 'Rice210': 'Rice210', 'HZAU_leaf': 'HZAU_leaf', 'IPK': 'IPK_canola'}[name]
    meta = json.load(open(IN + '/family_panel/%s.json' % key))
    z = np.load(IN + '/family_panel/%s.npz' % key)
    K, Yp = z['K'], z['Y']
    X = z['X'] if 'X' in z.files else None
    f0 = [(np.asarray(p['train'], int), np.asarray(p['test'], int)) for p in meta['outer_folds']]
    grid = {'CUBIC_leaf': 10.0 ** np.linspace(-7, 3, 41), 'Rice210': 10.0 ** np.round(np.arange(-11, 7.0001, 0.25), 2),
            'IPK': np.logspace(-3, 3, 41), 'HZAU_leaf': None}[name]
    if name == 'CUBIC_leaf':
        Y, targets = Yp, list(meta['targets'])
        panel = list(range(Y.shape[1]))
    elif name in ('Rice210', 'HZAU_leaf'):
        zz = np.load(IN + '/production/%s.npz' % name, allow_pickle=True)
        Y, targets = zz['Y'], [str(t) for t in zz['targets']]
        panel = _match_cols(Y, Yp)
    else:
        Y = np.load(IN + '/ipk/M.npy')
        targets = [str(t) for t in json.load(open(IN + '/ipk/M_ids.json'))]
        panel = _match_cols(Y, Yp)
    assert Y.shape[0] == K.shape[0] and min(panel) >= 0, (name, Y.shape, K.shape, panel)
    return dict(K=K, Y=np.asarray(Y, float), X=X, targets=targets, grid=grid, panel=panel, folds0=f0, note='family_panel outer folds as repeat 0')


def gen_folds(name, n):
    if name in ('CUBIC_leaf', 'CUBIC_kernel'):
        g = json.load(open(IN + '/kern/cubic_atlas_genetic_folds.json'))[name]
        return [(np.asarray(p['train'], int), np.asarray(p['test'], int)) for p in g]
    if name in ('Rice210', 'HZAU_leaf'):
        g = json.load(open(IN + '/production/%s_folds.json' % name))['genetic_folds']
        return [(np.asarray(a, int), np.asarray(b, int)) for a, b in g]
    out = []
    for k in range(5):
        te = np.sort(np.load(IN + '/ipk/genetic_%d.npz' % k)['test'].astype(int))
        out.append((np.setdiff1d(np.arange(n), te), te))
    return out


def run_rep(args):
    name, rep, split = args
    sub_dir = 'lc' if split == 'random' else 'lc_gen'
    dest = OUT + '/%s/%s_rep%d.npz' % (sub_dir, name, rep)
    if os.path.exists(dest):
        return name, rep, 'cached'
    t0 = time.time()
    D = load_ds(name)
    K, Y, X = D['K'], D['Y'], D['X']
    n, k = Y.shape
    if split == 'random':
        folds = D['folds0'] if rep == 0 else L.random_folds(n, 5, seed=SEED + rep)
    else:
        folds = gen_folds(name, n)
        allte = np.sort(np.concatenate([te for _, te in folds]))
        assert len(allte) == n and np.array_equal(allte, np.arange(n)) and all(len(np.intersect1d(a, b)) == 0 for a, b in folds), name
    out = {}
    ntr = np.zeros((len(FRACS), 5))
    for fi in range(len(FRACS)):
        out['G_%d' % fi] = np.full((n, k), np.nan)
        if X is not None:
            out['T_%d' % fi] = np.full((n, k), np.nan)
    for fo, (train, test) in enumerate(folds):
        rng = np.random.default_rng([SEED, DATASETS.index(name), rep, fo] + ([] if split == 'random' else [7]))
        perm = rng.permutation(len(train))
        for fi, f in enumerate(FRACS):
            sub = train if f == 1.0 else np.sort(train[perm[:int(round(f * len(train)))]])
            ntr[fi, fo] = len(sub)
            out['G_%d' % fi][test] = gblup_multi(K, Y, sub, test)
            if X is not None:
                levels = L.inner_folds(sub, k=5, seed=20261130, fold_offset=fo) + [(sub, test)]
                out['T_%d' % fi][test] = ridge_multi(X, Y, levels, D['grid'])
    os.makedirs(OUT + '/' + sub_dir, exist_ok=True)
    tmp = dest + '.tmp.npz'
    np.savez_compressed(tmp, n_train=ntr, fracs=np.array(FRACS), **out)
    os.replace(tmp, dest)
    return name, rep, round(time.time() - t0, 1)


def cmd_lc(nproc, split='random'):
    import multiprocessing as mp
    units = [(d, r, split) for r in range(NREP) for d in DATASETS]
    t0 = time.time()
    with mp.get_context('fork').Pool(min(nproc, len(units))) as pool:
        for res in pool.imap_unordered(run_rep, units, chunksize=1):
            print(res, round(time.time() - t0), flush=True)


def cmd_agg(split='random'):
    sub_dir = 'lc' if split == 'random' else 'lc_gen'
    rows = []
    for name in DATASETS:
        D = load_ds(name)
        Y = D['Y']
        pan = set(D['panel'])
        for rep in range(NREP):
            p = OUT + '/%s/%s_rep%d.npz' % (sub_dir, name, rep)
            if not os.path.exists(p):
                print('MISSING', p)
                continue
            z = np.load(p)
            for key in [f for f in z.files if f[:2] in ('G_', 'T_')]:
                layer, fi = key.split('_')
                P = z[key]
                for j, t in enumerate(D['targets']):
                    r, r2, nn = r_r2(Y[:, j], P[:, j])
                    rows.append((name, layer, rep, FRACS[int(fi)], float(z['n_train'][int(fi)].mean()), t, j in pan, nn, r, r2))
    df = pd.DataFrame(rows, columns=['dataset', 'layer', 'repeat', 'frac', 'n_train_mean', 'target', 'in_model_panel', 'n_obs', 'r', 'R2'])
    df.to_csv(OUT + ('/lc_per_target.csv' if split == 'random' else '/lc_genetic_per_target.csv'), index=False)
    print(df.groupby(['dataset', 'layer', 'frac']).r.median().round(4).to_string())
    print(df[(df.repeat == 0) & (df.frac == 1.0) & df.in_model_panel].groupby(['dataset', 'layer'])[['r', 'R2']].median().round(5).to_string())


def cmd_stored():
    rows = []
    # 1 flag-leaf held-out lines
    pr = pd.read_csv(IN + '/a4/expectation_A4_blind_predictions.csv', dtype={'irgc': str})
    zb = np.load(IN + '/a4/a4_blind_Y.npz', allow_pickle=True)
    ids = [str(i) for i in zb['ids']]
    pos = {i: k for k, i in enumerate(ids)}
    for trait, g in pr.groupby('trait'):
        Yb = zb[trait]
        for sc, h in g.groupby('source_column'):
            y = Yb[[pos[i] for i in h.irgc], int(sc)]
            r, r2, nn = r_r2(y, h.pred_LING.values)
            rs, r2s, _ = r_r2(y, h.pred.values)
            rows.append(('Flagleaf_' + {'WW': 'WW', 'WL': 'WL', 'DELTA': 'WLminusWW'}[trait], str(sc), h['compound'].iloc[0], nn, r, r2, rs, r2s,
                         'expectation A4 stored predictions for the 100 held-out lines (pred_LING)'))
    # 2 validation populations, pooled outer random 5-fold
    for pop in ['Matsuda175', 'Katz_GM', 'Katz_GTM', 'G282_tip', 'G282_base', 'G282_kernel_GM']:
        zs = [np.load(IN + '/r37base/%s_random_%d.npz' % (pop, f)) for f in range(5)]
        y = np.concatenate([z['y'] for z in zs], axis=1)
        g = np.concatenate([z['G'] for z in zs], axis=1)
        for j, t in enumerate(zs[0]['targets']):
            r, r2, nn = r_r2(y[j], g[j])
            rows.append((pop, str(t), '', nn, r, r2, np.nan, np.nan, 'expectation stage-2 stored out-of-fold predictions (arm G), 5 random folds pooled'))
    # 3 HZAU LIN-G refit
    for tis in ['leaf', 'grain']:
        z = np.load(IN + '/production/HZAU_%s.npz' % tis, allow_pickle=True)
        K, Y = z['K_G'], np.asarray(z['Y'], float)
        P = np.full(Y.shape, np.nan)
        for tr, te in L.random_folds(Y.shape[0], 5, seed=20261130):
            P[te] = gblup_multi(K, Y, tr, te)
        np.savez_compressed(OUT + '/HZAU_%s_LING_oof.npz' % tis, oof=P, targets=np.array([str(t) for t in z['targets']]))
        for j, t in enumerate(z['targets']):
            r, r2, nn = r_r2(Y[:, j], P[:, j])
            rows.append(('HZAU_' + tis, str(t), '', nn, r, r2, np.nan, np.nan, 'LIN-G refitted here: GBLUP (family_panel_lib REMLEigen) on the production bundle K_G, random 5-fold seed 20261130'))
        print('HZAU', tis, 'done', flush=True)
    df = pd.DataFrame(rows, columns=['dataset', 'target_id', 'compound', 'n_obs', 'r_LING', 'R2_LING', 'r_selected', 'R2_selected', 'source'])
    df.to_csv(OUT + '/per_metabolite_r_LING_stored.csv', index=False)
    print(df.groupby('dataset')[['r_LING', 'R2_LING']].median().round(4).to_string())


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'stored':
        cmd_stored()
    elif c == 'lc':
        cmd_lc(int(sys.argv[2]))
    elif c == 'agg':
        cmd_agg()
    elif c == 'lcg':
        cmd_lc(int(sys.argv[2]), 'genetic')
    elif c == 'aggg':
        cmd_agg('genetic')
    print('DONE', c, flush=True)
