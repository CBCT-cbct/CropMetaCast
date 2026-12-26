#!/usr/bin/env python

"""gene_panel_engine.py -- small expression panels versus the full transcriptome (paper 1, 2026-11-19).



One work unit = (dataset, split scheme, outer fold). numpy/scipy only.

Reproduces the reported linear T models:

  atlas pipeline (atlas/atlas_ext: CUBIC_leaf, WiDiv, Rice210, Canola_RIPR): atlas_models.tune_predict + cv_core.block_kernel/KRR

  ipk pipeline (IPK canola): ipk_lib.DualRidgePath / tune_predict_ridge, partitions rebuilt from the ipk seeds.

Panels (all selection uses the training rows of the current level only; redone in every inner split):

  permet  : per-metabolite top-k genes by |Pearson r| with the label, k in KS

  shared  : one panel per dataset; genes ranked by the number of metabolites whose top-K list contains them

            (ties: larger mean |r| over metabolites), K in KS_SHARED

  random  : NDRAW label-independent random gene orders; first k expressed genes of each order, k in KS

"""

import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):

    os.environ.setdefault(_k, '1')

import sys, json, time, argparse

import numpy as np

from scipy.linalg import eigh



KS = (25, 50, 100, 200, 300, 500, 1000, 2000)

KS_SHARED = (200, 300, 500, 1000, 2000)

NDRAW = 20

SEED = 20261119

FRACS = 10.0 ** np.round(np.arange(-7, 3.0001, 0.25), 2)      # segment ridge fraction grid

WIDE = 10.0 ** np.round(np.arange(-11, 7.0001, 0.25), 2)      # cv_linear.WIDE (FRACS plus two edge extensions each side)

FINE = np.array([float(a) for a in 10.0 ** np.linspace(-7, 3, 41)])   # shared FINE_ALPHAS grid

R29GRID = np.logspace(-3, 3, 41)                              # ipk_lib.GRID_FRACTIONS

LOG1P_01 = float(np.log1p(0.1))

CFG = {

    'CUBIC_leaf':  dict(kind='tpm', labels='order', tune='cubic', nmode='all', fmt='atlas', idx=0),

    'WiDiv':       dict(kind='tpm', labels='ols', tune='wide', nmode='all', fmt='atlas', idx=1),

    'Rice210':     dict(kind='array', labels='raw', tune='wide', nmode='all', fmt='atlas', idx=2),

    'Canola_RIPR': dict(kind='canola_log2_rpkm', labels='raw', tune='wide', nmode='all', fmt='atlas', idx=3),

    'IPK':         dict(kind='tmm_log2', labels='raw', tune='ipk', nmode='masked', fmt='ipk', idx=4),

}





# ------------------------------------------------------------------ ipk partitions (verbatim from ipk_lib.py)

def grm(G):

    G = np.asarray(G, float)

    p = G.mean(axis=0) / 2.0

    p = np.clip(p, 1e-6, 1 - 1e-6)

    Z = G - 2 * p

    denom = 2.0 * np.sum(p * (1 - p))

    return (Z @ Z.T) / denom





def random_folds(n, k=5, seed=20261129):

    rng = np.random.default_rng(seed)

    order = rng.permutation(n)

    folds = np.array_split(order, k)

    out = []

    for i in range(k):

        test = np.sort(folds[i])

        train = np.sort(np.concatenate([folds[j] for j in range(k) if j != i]))

        out.append((train, test))

    return out





def inner_folds(train_idx, k=5, seed=20261129, fold_offset=0):

    rng = np.random.default_rng(seed + 1000 * (fold_offset + 1))

    order = rng.permutation(len(train_idx))

    sub = np.array_split(order, k)

    out = []

    for i in range(k):

        te = np.sort(train_idx[sub[i]])

        tr = np.sort(np.concatenate([train_idx[sub[j]] for j in range(k) if j != i]))

        out.append((tr, te))

    return out





def genetic_folds(K, k=5, seed=20261129, n_clusters=25):

    from scipy.cluster.hierarchy import linkage, fcluster

    from scipy.spatial.distance import squareform

    n = K.shape[0]

    d = 1.0 - K / np.sqrt(np.outer(np.diag(K), np.diag(K)))

    d = (d + d.T) / 2

    np.fill_diagonal(d, 0.0)

    d[d < 0] = 0.0

    Z = linkage(squareform(d, checks=False), method='average')

    nc = min(n_clusters, n // 2)

    labels = fcluster(Z, t=nc, criterion='maxclust')

    clusters = {}

    for i, lab in enumerate(labels):

        clusters.setdefault(lab, []).append(i)

    cluster_list = list(clusters.values())

    rng = np.random.default_rng(seed + 7)

    order = rng.permutation(len(cluster_list))

    fold_members = [[] for _ in range(k)]

    fold_sizes = np.zeros(k, int)

    for oi in order:

        c = cluster_list[oi]

        j = int(np.argmin(fold_sizes))

        fold_members[j].extend(c)

        fold_sizes[j] += len(c)

    out = []

    for i in range(k):

        test = np.sort(np.asarray(fold_members[i], int))

        train = np.sort(np.concatenate([np.asarray(fold_members[j], int) for j in range(k) if j != i]))

        out.append((train, test))

    return out





# ------------------------------------------------------------------ data

def load(ds, folder, scheme, fold):

    cfg = CFG[ds]

    D = dict(name=ds, **cfg)

    if cfg['fmt'] == 'atlas':

        meta = json.load(open(os.path.join(folder, 'metadata.json'), encoding='utf-8-sig'))

        D['targets'] = [str(t) for t in meta['targets']]

        D['X'] = np.load(os.path.join(folder, 'X.npy'), mmap_mode='r')

        D['Y'] = np.asarray(np.load(os.path.join(folder, 'Y.npy')), float)

        if cfg['labels'] == 'order':

            D['order'] = np.asarray(np.load(os.path.join(folder, 'order.npy')), float)

        if cfg['labels'] == 'ols':

            D['C'] = np.asarray(np.load(os.path.join(folder, 'C.npy')), float)

        p = json.load(open(os.path.join(folder, 'design.json'), encoding='utf-8-sig'))['partitions'][scheme][fold]

        tr, te = np.asarray(p['train'], int), np.asarray(p['test'], int)

        inner = [(np.asarray(a, int), np.asarray(b, int)) for a, b in p['inner']]

    else:

        G = np.load(os.path.join(folder, 'G_maf.npy')).astype(float)

        D['X'] = np.load(os.path.join(folder, 'T_log2.npy')).astype(float)

        D['Y'] = np.load(os.path.join(folder, 'M.npy')).astype(float)

        D['targets'] = [str(t) for t in json.load(open(os.path.join(folder, 'M_ids.json'), encoding='utf-8'))]

        K = grm(G)

        parts = {'random': random_folds(len(K)), 'genetic': genetic_folds(K)}

        tr, te = parts[scheme][fold]

        inner = inner_folds(tr, k=5, seed=20261129, fold_offset=fold)

    D['levels'] = inner + [(tr, te)]

    assert D['Y'].shape[1] == len(D['targets'])

    return D





def feature_state(X, kind):

    x = np.asarray(X, float)

    if kind == 'tmm_log2':

        mean, sd = x.mean(0), x.std(0)

        return dict(mean=mean, scale=np.where(sd > 1e-6, sd, 1), keep=(sd > 1e-6) & ((x > 1).mean(0) >= .5))

    mean = np.nanmean(x, axis=0)

    mean[~np.isfinite(mean)] = 0

    z = np.where(np.isfinite(x), x, mean)

    scale = z.std(axis=0)

    keep = scale > 1e-6

    if kind == 'tpm':

        keep &= (z > LOG1P_01).mean(axis=0) >= .5

    elif kind == 'canola_log2_rpkm':

        keep &= (x > 0).mean(0) >= .5

    elif kind != 'array':

        raise ValueError(kind)

    scale = scale.copy()

    scale[scale < 1e-6] = 1

    return dict(mean=mean, scale=scale, keep=keep)





def feature_matrix(X, rows, st, cols):

    x = np.asarray(X[rows], float)[:, cols]

    mu, sd = st['mean'][cols], st['scale'][cols]

    return (np.where(np.isfinite(x), x, mu) - mu) / sd





def order_basis(x_train, x_eval):

    lo, hi = float(x_train.min()), float(x_train.max())

    span = hi - lo if hi > lo else 1.0

    knots = (np.quantile(x_train, [0.2, 0.4, 0.6, 0.8]) - lo) / span



    def basis(x):

        u = (np.clip(x, lo, hi) - lo) / span

        return np.column_stack([u, u ** 2, u ** 3] + [np.clip(u - k, 0, None) ** 3 for k in knots])

    return basis(x_train), basis(x_eval)





def level_labels(D, a, b):

    """Label correction fitted on rows a only (cubic_core.order_residual_labels / ols_residual_labels)."""

    Y = D['Y']

    if D['labels'] == 'raw':

        return Y[a].copy(), Y[b].copy()

    if D['labels'] == 'order':

        btr, bev = order_basis(D['order'][a], D['order'][b])

        ztr = np.column_stack([np.ones(len(a)), btr]); zev = np.column_stack([np.ones(len(b)), bev])

    else:

        xtr, xev = D['C'][a], D['C'][b]

        mu, sd = xtr.mean(0), xtr.std(0)

        keep = sd > 1e-12

        ztr = np.column_stack([np.ones(len(a)), (xtr[:, keep] - mu[keep]) / sd[keep]])

        zev = np.column_stack([np.ones(len(b)), (xev[:, keep] - mu[keep]) / sd[keep]])

    Ya, Yb = np.full((len(a), Y.shape[1]), np.nan), np.full((len(b), Y.shape[1]), np.nan)

    for j in range(Y.shape[1]):

        m = np.isfinite(Y[a, j])

        coef, *_ = np.linalg.lstsq(ztr[m], Y[a, j][m], rcond=None)

        Ya[:, j] = Y[a, j] - ztr @ coef

        Yb[:, j] = Y[b, j] - zev @ coef

    return Ya, Yb





# ------------------------------------------------------------------ ridge (kernel form, cv_core.block_kernel + KRR)

def mask_groups(Ya):

    groups = {}

    for j in range(Ya.shape[1]):

        groups.setdefault(np.isfinite(Ya[:, j]).tobytes(), []).append(j)

    return [(np.frombuffer(k, bool).copy(), np.asarray(v, int)) for k, v in groups.items()]





def fit_gram(G, Cx, Ya, groups, grid, nmode):

    """G = Xa Xa', Cx = Xb Xa' on the selected standardised columns. Returns predictions (len(grid), nb, n_targets)."""

    mean = G.mean(axis=0); grand = float(G.mean())

    Kc = G - mean[None, :] - mean[:, None] + grand

    scale = float(np.trace(Kc) / len(Kc))

    if not np.isfinite(scale) or scale <= 1e-12:

        raise ValueError('Degenerate centered training kernel')

    Kc = Kc / scale

    Cc = (Cx - Cx.mean(axis=1, keepdims=True) - mean[None, :] + grand) / scale

    out = np.full((len(grid), Cx.shape[0], Ya.shape[1]), np.nan)

    for mask, tidx in groups:

        k = Kc[np.ix_(mask, mask)]; c = Cc[:, mask]

        m2 = k.mean(0); g2 = float(k.mean())

        cen = k - m2[None, :] - m2[:, None] + g2

        ev = c - c.mean(1, keepdims=True) - m2[None, :] + g2

        vals, V = eigh(cen, check_finite=False)

        good = vals > 1e-10 * max(1.0, float(vals.max()))      # null directions carry no prediction (ev @ v = 0)

        vals, V = vals[good], V[:, good]

        N = len(G) if nmode == 'all' else int(mask.sum())

        y = Ya[mask][:, tidx]

        ym = y.mean(0)

        proj = V.T @ (y - ym)

        EV = ev @ V

        for gi, f in enumerate(grid):

            out[gi][:, tidx] = ym + EV @ (proj / (vals[:, None] + N * f))

    return out





def _argmin_tie_large(loss, grid):

    m = np.nanmin(loss)

    cand = np.flatnonzero(loss <= m + 1e-12 * max(1.0, abs(m)))

    return int(cand[np.argmax(grid[cand])])





def pick(loss, count, tune):

    """Index into the level grid. loss: (n_grid,) summed inner squared error."""

    if tune in ('cubic', 'ipk'):

        return int(np.argmin(loss))

    lw = np.log10(WIDE)

    look = lambda v: np.array([int(np.argmin(np.abs(lw - np.log10(x)))) for x in v])

    grid = np.array(FRACS, float); sse = loss[look(grid)]

    n_ext = 0

    while n_ext < 2:

        j = _argmin_tie_large(sse / count, grid)

        if 0 < j < len(grid) - 1:

            break

        lg = np.log10(grid)

        new = 10.0 ** (lg[0] - 0.25 * np.arange(8, 0, -1)) if j == 0 else 10.0 ** (lg[-1] + 0.25 * np.arange(1, 9))

        s2 = loss[look(new)]

        grid = np.r_[new, grid] if j == 0 else np.r_[grid, new]

        sse = np.r_[s2, sse] if j == 0 else np.r_[sse, s2]

        n_ext += 1

    j = _argmin_tie_large(sse / count, grid)

    return int(look([grid[j]])[0])





# ------------------------------------------------------------------ gene ranking

def rank_genes(Xa, Ya, groups, kmax):

    """|Pearson r| between each expressed gene and each label on the finite-label training rows.

    Returns order (kmax, T) of column indices (best first, stable) and absr (p, T)."""

    p, T = Xa.shape[1], Ya.shape[1]

    absr = np.zeros((p, T))

    for mask, tidx in groups:

        x = Xa[mask]

        x = x - x.mean(0)

        xn = np.sqrt(np.sum(x * x, 0))

        y = Ya[mask][:, tidx]

        y = y - y.mean(0)

        yn = np.sqrt(np.sum(y * y, 0))

        absr[:, tidx] = np.abs((x.T @ y) / (xn[:, None] * yn[None, :] + 1e-300))

    order = np.empty((kmax, T), np.int64)

    for j in range(T):

        order[:, j] = np.argsort(-absr[:, j], kind='stable')[:kmax]

    return order, absr





def shared_panel(order, absr, K):

    counts = np.bincount(order[:K].ravel(), minlength=absr.shape[0])

    return np.lexsort((-absr.mean(1), -counts))[:K]





# ------------------------------------------------------------------ unit

def run_unit(ds, folder, scheme, fold, out, full_only=False):

    dest = os.path.join(out, f'{ds}_{scheme}_{fold}.npz')

    if os.path.exists(dest):

        return dest

    t0 = time.time()

    D = load(ds, folder, scheme, fold)

    tune, nmode = D['tune'], D['nmode']

    grid = dict(cubic=FINE, wide=WIDE, ipk=R29GRID)[tune]

    T = D['Y'].shape[1]

    levels = D['levels']

    nte = len(levels[-1][1])

    p_all = D['X'].shape[1]

    perms = [np.random.default_rng([SEED, D['idx'], d]).permutation(p_all) for d in range(NDRAW)]

    configs = [('full', 0, 0)]

    if not full_only:

        configs += [('permet', k, 0) for k in KS] + [('shared', k, 0) for k in KS_SHARED]

        configs += [('random', k, d) for d in range(NDRAW) for k in KS]

    cindex = {c: i for i, c in enumerate(configs)}

    loss = np.zeros((len(configs), T, len(grid)))

    count = np.zeros(T)

    pred = np.full((len(configs), T, nte), np.nan)

    sel = np.zeros((len(configs), T), int)

    info = dict(n_keep=[], shared_genes={}, permet_top=None)

    for li, (a, b) in enumerate(levels):

        outer = li == len(levels) - 1

        st = feature_state(D['X'][a], D['kind'])

        cols = np.flatnonzero(st['keep'])

        Xa, Xb = feature_matrix(D['X'], a, st, cols), feature_matrix(D['X'], b, st, cols)

        Ya, Yb = level_labels(D, a, b)

        groups = mask_groups(Ya)

        info['n_keep'].append(int(len(cols)))

        mb = np.isfinite(Yb)

        if not outer:

            scale = np.array([np.std(Ya[np.isfinite(Ya[:, j]), j]) for j in range(T)]) if tune == 'cubic' else np.ones(T)

            count += mb.sum(0)



        def record(c, P, tidx=None):

            """P: (n_grid, nb, len(tidx))."""

            ci = cindex[c]

            tidx = np.arange(T) if tidx is None else np.asarray(tidx)

            if outer:

                for q, j in enumerate(tidx):

                    pred[ci, j] = P[sel[ci, j], :, q]

            else:

                d = (P - Yb[None][:, :, tidx]) / scale[tidx][None, None, :]

                loss[ci][tidx] += np.nansum(d * d, axis=1).T



        if outer:   # all inner levels are done: choose the penalty of every config and target

            for ci in range(len(configs)):

                for j in range(T):

                    sel[ci, j] = pick(loss[ci, j], count[j], tune)



        def fit_cols(loc):

            A = Xa[:, loc]

            return fit_gram(A @ A.T, Xb[:, loc] @ A.T, Ya, groups, grid, nmode)



        record(('full', 0, 0), fit_gram(Xa @ Xa.T, Xb @ Xa.T, Ya, groups, grid, nmode))

        if not full_only:

            assert len(cols) >= max(KS), len(cols)

            order, absr = rank_genes(Xa, Ya, groups, max(KS))

            for K in KS_SHARED:

                loc = shared_panel(order, absr, K)

                record(('shared', K, 0), fit_cols(loc))

                if outer:

                    info['shared_genes'][K] = cols[loc]

            if outer:

                info['permet_top'] = cols[order[:300]].T.astype(np.int32)

            pos = np.full(p_all, -1); pos[cols] = np.arange(len(cols))

            for d in range(NDRAW):

                locd = pos[perms[d]]

                locd = locd[locd >= 0]

                for k in KS:

                    record(('random', k, d), fit_cols(locd[:k]))

            for j in range(T):

                m = np.isfinite(Ya[:, j])

                G = np.zeros((len(a), len(a))); Cx = np.zeros((len(b), len(a))); prev = 0

                for k in KS:

                    A = Xa[:, order[prev:k, j]]

                    G += A @ A.T; Cx += Xb[:, order[prev:k, j]] @ A.T; prev = k

                    record(('permet', k, 0), fit_gram(G, Cx, Ya[:, [j]], [(m, np.array([0]))], grid, nmode), [j])

        if outer:

            ytest = Yb.T.copy()

        print(json.dumps(dict(ds=ds, scheme=scheme, fold=fold, level=li, n_keep=int(len(cols)), sec=round(time.time() - t0, 1))), flush=True)

    os.makedirs(out, exist_ok=True)

    save = dict(test=levels[-1][1], y=ytest, targets=np.asarray(D['targets']), configs=np.asarray(configs, dtype=object).astype(str),

                pred=pred.astype(np.float64 if full_only else np.float32), pred_full=pred[0], sel_frac=grid[sel].astype(np.float32),

                n_keep=np.asarray(info['n_keep']), seconds=time.time() - t0)

    if not full_only:

        save['permet_top300'] = info['permet_top']

        for K in KS_SHARED:

            save[f'shared_genes_{K}'] = info['shared_genes'][K].astype(np.int32)

    np.savez_compressed(dest + '.tmp.npz', **save)

    os.replace(dest + '.tmp.npz', dest)

    return dest





if __name__ == '__main__':

    ap = argparse.ArgumentParser()

    ap.add_argument('--ds', required=True); ap.add_argument('--dir', required=True)

    ap.add_argument('--out', required=True); ap.add_argument('--scheme', default='all'); ap.add_argument('--fold', default='all')

    ap.add_argument('--full_only', action='store_true'); ap.add_argument('--workers', type=int, default=1)

    a = ap.parse_args()

    units = [(a.ds, a.dir, s, f, a.out, a.full_only) for s in (('random', 'genetic') if a.scheme == 'all' else (a.scheme,))

             for f in (range(5) if a.fold == 'all' else (int(a.fold),))]

    if a.workers > 1:

        import multiprocessing as mp

        with mp.Pool(a.workers) as pool:

            for r in pool.starmap(run_unit, units, chunksize=1):

                print('done', r, flush=True)

    else:

        for u in units:

            print('done', run_unit(*u), flush=True)

