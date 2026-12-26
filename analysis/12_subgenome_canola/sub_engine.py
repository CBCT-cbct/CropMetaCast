#!/usr/bin/env python
"""sub_engine.py -- canola subgenome structure test (2026-11-24).

One unit = (dataset, scheme, outer fold), or (dataset, 'h2') for full-data per-subgenome REML.
Datasets: IPK (ipk pipeline: VanRaden GRM + grid REML GBLUP; ipk dual ridge on tmm_log2 T)
          RIPR (atlas atlas_ext pipeline: CanolaTrainingGRM + REMLX GBLUP; block-kernel KRR with WIDE grid/tune_fraction for T).
Models (identical folds; current arms reproduced and checked against stored predictions):
  G_cur   one kernel, all markers (current)
  G_ac    one kernel, A+C assigned markers only (IPK only differs; RIPR = all assigned)
  G_reml  two kernels w*K_A + (1-w)*K_C, w per metabolite by REML profile likelihood on the outer training rows
  G_cv    same, w per metabolite by pooled inner-fold MSE (inner folds of the current pipeline)
  T_cur   current T ridge (all genes)
  T_ac    one kernel on A+C assigned genes only (IPK only)
  T_sep   two kernels (A genes, C genes), (w, penalty) by pooled inner-fold MSE
  T_sum   homoeolog pairs summed into one feature (RIPR only), current pipeline otherwise
  T_sumS  same with the stricter pair set (syntenic or same TAIR orthologue)
Weight grids contain the natural weight w0 at which the two-kernel model equals the one-kernel model on assigned markers/genes.
numpy/scipy only.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import sys, json, time, argparse
import numpy as np
from scipy.linalg import eigh
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gene_panel_engine as PE   # verified reproduction of the atlas / ipk T ridge (fit_gram, pick, feature_state, partitions)

WG = np.round(np.arange(0, 1.0001, 0.05), 4)          # G weight grid (plus w0)
WT = np.round(np.arange(0, 1.0001, 0.1), 4)           # T weight grid (plus w0)
WH = np.round(np.arange(0, 1.0001, 0.02), 4)          # full-data h2 profile grid
R29GRID = np.logspace(-3, 3, 41)
LOG_DELTA = np.round(np.linspace(-3.0, 3.0, 121), 10)
DELTA_EXT_STEPS, DELTA_EXT_MAX = 40, 2
WIDE = PE.WIDE


def wgrid(base, w0):
    g = np.unique(np.r_[base, np.round(w0, 6)])
    return g


def tie_pick(loss, grid, w0):
    m = np.nanmin(loss)
    cand = np.flatnonzero(loss <= m + 1e-12 * max(1.0, abs(m)))
    return int(cand[np.argmin(np.abs(grid[cand] - w0))])


# ============================================================ IPK (ipk) G algebra
def grm_vr(G):
    G = np.asarray(G, float)
    p = np.clip(G.mean(axis=0) / 2.0, 1e-6, 1 - 1e-6)
    Z = G - 2 * p
    return (Z @ Z.T) / (2.0 * np.sum(p * (1 - p))), 2.0 * np.sum(p * (1 - p))


R29_DELTA = np.concatenate([[0.0], np.logspace(-4, 4, 161)])


def reml_many(Ktr, Y):
    """ipk_lib.REMLEigen.fit_many plus the profile negative log-likelihood at the chosen delta."""
    d, U = eigh(Ktr)
    d = np.clip(d, 0, None)
    n = len(d)
    it = U.sum(axis=0)
    Yt = U.T @ Y
    k = Yt.shape[1]
    best_nll = np.full(k, np.inf); best_delta = np.zeros(k)
    for delta in R29_DELTA:
        w = 1.0 / (d + delta + 1e-12)
        wit2 = float(np.sum(w * it * it))
        beta0 = (w * it) @ Yt / wit2
        resid = Yt - np.outer(it, beta0)
        wrss = np.sum(w[:, None] * resid * resid, axis=0)
        sigma2 = np.maximum(wrss / max(n - 1, 1), 1e-12)
        nll = 0.5 * (np.sum(np.log(d + delta + 1e-12)) + (n - 1) * np.log(sigma2) + np.log(wit2))
        better = nll < best_nll
        best_nll[better] = nll[better]; best_delta[better] = delta
    w = 1.0 / (d[:, None] + best_delta[None, :] + 1e-12)
    wit2 = np.sum(w * it[:, None] * it[:, None], axis=0)
    beta0 = np.sum(w * it[:, None] * Yt, axis=0) / wit2
    resid = Yt - it[:, None] * beta0[None, :]
    sigma_g2 = np.maximum(np.sum(w * resid * resid, axis=0) / max(n - 1, 1), 1e-12)
    alpha = U @ (w * resid)
    return dict(delta=best_delta, beta0=beta0, alpha=alpha, nll=best_nll, sigma_g2=sigma_g2)


# ============================================================ RIPR (atlas) G algebra
class REMLX:   # cv_core.REMLX verbatim algebra
    def __init__(self, K_tr):
        d, U = np.linalg.eigh(K_tr)
        self.d, self.U, self.n = np.clip(d, 0.0, None), U, K_tr.shape[0]

    def _scan(self, yt, Xt, grid):
        nq = self.n - Xt.shape[1]
        out = []
        for ld in grid:
            w = 1.0 / (self.d + 10.0 ** ld)
            XW = Xt.T * w
            A, b = XW @ Xt, XW @ yt
            beta = np.linalg.solve(A, b)
            r = yt - Xt @ beta
            Q = float(np.sum(r * r * w))
            ll = -0.5 * (nq * np.log(Q / nq) + np.sum(np.log(self.d + 10.0 ** ld)) + np.linalg.slogdet(A)[1]
                         + nq * (1.0 + np.log(2 * np.pi)))
            out.append((ll, ld, beta, w, r, Q))
        return out

    def fit(self, y, X=None, grid=LOG_DELTA):
        if X is None:
            X = np.ones((self.n, 1))
        yt, Xt = self.U.T @ y, self.U.T @ X
        grid = np.asarray(grid, float)
        res = self._scan(yt, Xt, grid)
        n_ext = 0
        step = float(np.round(grid[1] - grid[0], 10))
        while n_ext < DELTA_EXT_MAX:
            j = int(np.argmax([r[0] for r in res]))
            if 0 < j < len(res) - 1:
                break
            if j == 0:
                new = np.round(grid[0] - step * np.arange(DELTA_EXT_STEPS, 0, -1), 10)
                res = self._scan(yt, Xt, new) + res; grid = np.r_[new, grid]
            else:
                new = np.round(grid[-1] + step * np.arange(1, DELTA_EXT_STEPS + 1), 10)
                res = res + self._scan(yt, Xt, new); grid = np.r_[grid, new]
            n_ext += 1
        j = int(np.argmax([r[0] for r in res]))
        ll, ld, beta, w, r, Q = res[j]
        nq = self.n - Xt.shape[1]
        return dict(loglik=float(ll), log_delta=float(ld), beta=beta, alpha=self.U @ (w * r),
                    sigma_g2=float(Q / nq), sigma_e2=float(Q / nq * 10.0 ** ld))


def training_grm(Graw, rows, cols=None):
    """CanolaTrainingGRM.reml(rows) kernel: monomorphic drop + call>=0.9 + MAF>=0.05 on the training rows,
    standardise with training means/sd, K = z z'/m, Gower-type scale on the training block.
    Returns (K over all lines, n_markers_kept, raw_scale)."""
    Gs = Graw if cols is None else Graw[:, cols]
    x = np.asarray(Gs[rows], float)
    count = np.isfinite(x).sum(0)
    mean = np.divide(np.nansum(x, 0), count, out=np.zeros(x.shape[1]), where=count > 0)
    filled = np.where(np.isfinite(x), x, mean)
    variable = filled.std(0) > 0
    p = mean / 2
    keep = variable & (count / len(rows) >= .9) & (np.minimum(p, 1 - p) >= .05)
    sd = filled[:, keep].std(0)
    del x, filled
    if not np.any(keep) or np.any(sd <= 0):
        raise RuntimeError('Degenerate training genotype kernel')
    K = np.zeros((Gs.shape[0], Gs.shape[0]))
    idx = np.flatnonzero(keep)
    for s in range(0, len(idx), 20000):
        c = idx[s:s + 20000]
        g = np.asarray(Gs[:, c], float)
        z = (np.where(np.isfinite(g), g, mean[c]) - mean[c]) / sd[s:s + 20000]
        K += z @ z.T
    K /= keep.sum()
    kt = K[np.ix_(rows, rows)]
    scale = (np.trace(kt) - kt.sum() / len(rows)) / (len(rows) - 1)
    return K / scale, int(keep.sum()), float(scale)


# ============================================================ shared T helpers (kernel form)
def center_trace_blocks(Xa, Xb):
    """block kernel of standardised columns, centred and trace-normalised on training rows (cubic_core.block_kernel)."""
    energy = float(np.mean(np.sum(Xa * Xa, axis=1)))
    k, cx = (Xa @ Xa.T) / energy, (Xb @ Xa.T) / energy
    mean, grand = k.mean(0), float(k.mean())
    cen = k - mean[None, :] - mean[:, None] + grand
    sc = float(np.trace(cen) / len(cen))
    return cen / sc, (cx - cx.mean(1, keepdims=True) - mean[None, :] + grand) / sc, sc * energy


def ipk_scaled(Xa, Xb):
    """DualRidgePath pre-scaling (centre on training rows, divide by sqrt(mean row energy))."""
    mean = Xa.mean(axis=0)
    a, b = Xa - mean, Xb - mean
    e = np.mean(np.sum(a * a, axis=1))
    return a / np.sqrt(e), b / np.sqrt(e), e


def dual_path_masked(a, b, ya, mask, fracs):
    """ipk_lib.DualRidgePath on already-scaled a, b (n_a x p): returns len(fracs) x nb predictions."""
    am = a[mask]
    m = am.mean(axis=0)
    am, bm = am - m, b - m
    N = am.shape[0]
    if am.shape[1] < am.shape[0]:
        v, U = eigh(am.T @ am); proj, cross = U.T @ am.T, bm @ U
    else:
        v, U = eigh(am @ am.T); proj, cross = U.T, (bm @ am.T) @ U
    v = np.maximum(v, 0)
    y = ya[mask]; mu = float(np.mean(y))
    pr = proj @ (y - mu)
    return (mu + cross @ (pr[:, None] / (v[:, None] + N * np.asarray(fracs)[None, :]))).T


def dual_path_kernel(Kaa, Kba, ya, mask, fracs):
    """Same algebra as dual_path_masked, expressed with the uncentred scaled Gram blocks a a', b a'."""
    k = Kaa[np.ix_(mask, mask)]; c = Kba[:, mask]
    rm = k.mean(0); g = float(k.mean())
    cen = k - rm[None, :] - rm[:, None] + g
    ev = c - c.mean(1, keepdims=True) - rm[None, :] + g
    v, U = eigh(cen)
    v = np.maximum(v, 0)
    N = int(mask.sum())
    y = ya[mask]; mu = float(np.mean(y))
    pr = U.T @ (y - mu)
    return (mu + (ev @ U) @ (pr[:, None] / (v[:, None] + N * np.asarray(fracs)[None, :]))).T


# ============================================================ IPK unit
def ipk_unit(data, scheme, fold, out, maxt=0):
    G = np.load(os.path.join(data, 'G_maf.npy')).astype(float)
    T = np.load(os.path.join(data, 'T_log2.npy')).astype(float)
    M = np.load(os.path.join(data, 'M.npy')).astype(float)
    if maxt:
        M = M[:, :maxt]
    mp = json.load(open(os.path.join(data, 'ipk_map.json')))
    assert np.allclose(G.sum(0), mp['G_colsum'], atol=1e-3), 'G column mismatch'
    assert np.allclose(T.sum(0), mp['T_colsum'], rtol=1e-5, atol=1e-2), 'T column mismatch'
    ssub = np.array(mp['snp_sub']); tsub = np.array(mp['tx_sub'])
    n, nt = M.shape
    K, _ = grm_vr(G)
    KA, dA = grm_vr(G[:, ssub == 'A']); KC, dC = grm_vr(G[:, ssub == 'C']); KAC, _ = grm_vr(G[:, ssub != 'U'])
    w0G = dA / (dA + dC)
    parts = {'random': PE.random_folds(n), 'genetic': PE.genetic_folds(K)}
    tr, te = parts[scheme][fold]
    inner = PE.inner_folds(tr, k=5, seed=20261129, fold_offset=fold)
    levels = inner + [(tr, te)]
    gw = wgrid(WG, w0G)
    res = {}
    # ---------------- G
    P = {m: np.full((nt, len(te)), np.nan) for m in ('G_cur', 'G_ac', 'G_reml', 'G_cv')}
    wsel = {m: np.full(nt, np.nan) for m in ('G_reml', 'G_cv')}
    ycol = {}
    def masks_of(rows):
        grp = {}
        for j in range(nt):
            grp.setdefault(np.isfinite(M[rows, j]).tobytes(), []).append(j)
        return [(np.frombuffer(k, bool).copy(), np.asarray(v)) for k, v in grp.items()]
    inner_sse = np.zeros((nt, len(gw)))
    for li, (a, b) in enumerate(levels):
        outer = li == len(levels) - 1
        for mask, js in masks_of(a):
            ao = a[mask]
            Y = M[np.ix_(ao, js)]
            if outer:
                for name, Kx in (('G_cur', K), ('G_ac', KAC)):
                    f = reml_many(Kx[np.ix_(ao, ao)], Y)
                    P[name][js] = (f['beta0'][None, :] + Kx[np.ix_(b, ao)] @ f['alpha']).T
            nll = np.zeros((len(js), len(gw))); preds = []
            for wi, w in enumerate(gw):
                Kw = w * KA + (1 - w) * KC
                f = reml_many(Kw[np.ix_(ao, ao)], Y)
                nll[:, wi] = f['nll']
                pr = (f['beta0'][None, :] + Kw[np.ix_(b, ao)] @ f['alpha'])   # nb x len(js)
                preds.append(pr)
                if not outer:
                    yb = M[np.ix_(b, js)]
                    inner_sse[js, wi] += np.nansum((pr - yb) ** 2, axis=0)
            if outer:
                preds = np.stack(preds)    # nw x nb x len(js)
                for q, j in enumerate(js):
                    wr = tie_pick(nll[q], gw, w0G)
                    wc = tie_pick(inner_sse[j], gw, w0G)
                    P['G_reml'][j] = preds[wr, :, q]; wsel['G_reml'][j] = gw[wr]
                    P['G_cv'][j] = preds[wc, :, q]; wsel['G_cv'][j] = gw[wc]
    # ---------------- T (ipk ridge, kernel form = gene_panel_engine.fit_gram nmode 'masked', verified identical to ipk)
    PT = {m: np.full((nt, len(te)), np.nan) for m in ('T_cur', 'T_ac', 'T_sep')}
    wT = np.full(nt, np.nan)
    loss = {m: np.zeros((nt, len(R29GRID))) for m in ('T_cur', 'T_ac')}
    lossS = np.zeros((nt, len(WT) + 1, len(R29GRID)))
    tg = None; w0T_log = []
    for li, (a, b) in enumerate(levels):
        outer = li == len(levels) - 1
        st = PE.feature_state(T[a], 'tmm_log2')
        cols = np.flatnonzero(st['keep'])
        Xa, Xb = PE.feature_matrix(T, a, st, cols), PE.feature_matrix(T, b, st, cols)
        Ya, Yb = M[a], M[b]
        groups = PE.mask_groups(Ya)
        ia = np.flatnonzero(tsub[cols] == 'A'); ic = np.flatnonzero(tsub[cols] == 'C'); iac = np.r_[ia, ic]
        fits = {'T_cur': PE.fit_gram(Xa @ Xa.T, Xb @ Xa.T, Ya, groups, R29GRID, 'masked'),
                'T_ac': PE.fit_gram(Xa[:, iac] @ Xa[:, iac].T, Xb[:, iac] @ Xa[:, iac].T, Ya, groups, R29GRID, 'masked')}
        for name, Pg in fits.items():
            if outer:
                for j in range(nt):
                    PT[name][j] = Pg[int(np.argmin(loss[name][j])), :, j]
            else:
                d = Pg - Yb[None]
                loss[name] += np.nansum(d * d, axis=1).T
        kA, cA, eA = center_trace_blocks(Xa[:, ia], Xb[:, ia]); kC, cC, eC = center_trace_blocks(Xa[:, ic], Xb[:, ic])
        w0T = eA / (eA + eC); w0T_log.append(w0T)
        if tg is None:
            tg = wgrid(WT, w0T)
        for wi, w in enumerate(tg):
            Pw = PE.fit_gram(w * kA + (1 - w) * kC, w * cA + (1 - w) * cC, Ya, groups, R29GRID, 'masked')
            if outer:
                if wi == 0:
                    sel_w = np.zeros(nt, int)
                    for j in range(nt):
                        sel_w[j] = tie_pick(lossS[j, :len(tg)].min(1), tg, float(np.mean(w0T_log[:-1])))
                        wT[j] = tg[sel_w[j]]
                for j in range(nt):
                    if sel_w[j] == wi:
                        PT['T_sep'][j] = Pw[int(np.argmin(lossS[j, wi])), :, j]
            else:
                d = Pw - Yb[None]
                lossS[:, wi, :] += np.nansum(d * d, axis=1).T
        del Xa, Xb
    tg = dict(grid=tg, w0=w0T_log)
    ytest = M[te].T
    np.savez_compressed(os.path.join(out, f'IPK_{scheme}_{fold}.npz'), test=te, y=ytest,
                        **{k: v for k, v in P.items()}, **{k: v for k, v in PT.items()},
                        w_G_reml=wsel['G_reml'], w_G_cv=wsel['G_cv'], w_T_sep=wT, w0G=w0G,
                        w0T_levels=np.asarray(tg['w0']), T_wgrid=tg['grid'], G_wgrid=gw)


# ============================================================ RIPR unit
def ripr_load(data):
    meta = json.load(open(os.path.join(data, 'metadata.json'), encoding='utf-8-sig'))
    design = json.load(open(os.path.join(data, 'design.json'), encoding='utf-8-sig'))
    X = np.load(os.path.join(data, 'X.npy'), mmap_mode='r')
    Y = np.asarray(np.load(os.path.join(data, 'Y.npy')), float)
    G = np.load(os.path.join(data, 'G.npy'), mmap_mode='r')
    mids = np.load(os.path.join(data, 'canola_marker_ids.npy'))
    pairs = json.load(open(os.path.join(data, 'ripr_pairs.json')))
    Aset, Cset = set(pairs['A_genes']), set(pairs['C_genes'])
    genes = meta['gene_names']
    gsub = np.array(['A' if g in Aset else 'C' if g in Cset else 'U' for g in genes])
    msub = np.array(['A' if m.split(':')[0] in Aset else 'C' if m.split(':')[0] in Cset else 'U' for m in mids])
    return meta, design, X, Y, G, gsub, msub, pairs


def summed_X(X, genes, pairs):
    pos = {g: i for i, g in enumerate(genes)}
    pr = [(pos[a], pos[c]) for a, c in pairs if a in pos and c in pos]
    used = set(i for p in pr for i in p)
    keep = [i for i in range(len(genes)) if i not in used]
    Xk = np.asarray(X[:, keep], float)
    ia = np.array([p[0] for p in pr]); ic = np.array([p[1] for p in pr])
    xs = np.log2(2.0 ** np.asarray(X[:, ia], float) + 2.0 ** np.asarray(X[:, ic], float) - 1.0)
    return np.hstack([Xk, xs]), len(pr)


def ripr_unit(data, scheme, fold, out, maxt=0):
    meta, design, X, Y, Graw, gsub, msub, pairs = ripr_load(data)
    if maxt:
        Y = Y[:, :maxt]
    n, nt = Y.shape
    p = design['partitions'][scheme][fold]
    tr, te = np.asarray(p['train'], int), np.asarray(p['test'], int)
    inner = [(np.asarray(a, int), np.asarray(b, int)) for a, b in p['inner']]
    levels = inner + [(tr, te)]
    iA, iC = np.flatnonzero(msub == 'A'), np.flatnonzero(msub == 'C')
    # ---------------- G
    P = {m: np.full((nt, len(te)), np.nan) for m in ('G_cur', 'G_reml', 'G_cv')}
    wsel = {m: np.full(nt, np.nan) for m in ('G_reml', 'G_cv')}
    cache = {}
    def kernels(rows):
        key = np.asarray(rows).tobytes()
        if key not in cache:
            K, m, s = training_grm(Graw, rows)
            KA, mA, sA = training_grm(Graw, rows, iA)
            KC, mC, sC = training_grm(Graw, rows, iC)
            w0 = mA * sA / (mA * sA + mC * sC)
            cache[key] = (K, KA, KC, w0, (m, mA, mC))
        return cache[key]
    inner_sse = {}
    w0_log = []
    for li, (a, b) in enumerate(levels):
        outer = li == len(levels) - 1
        for j in range(nt):
            ya = Y[a, j]; m = np.isfinite(ya); rows = a[m]
            K, KA, KC, w0, mm = kernels(rows)
            gw = wgrid(WG, w0)
            if outer:
                f = REMLX(K[np.ix_(rows, rows)]).fit(ya[m])
                P['G_cur'][j] = f['beta'][0] + K[np.ix_(b, rows)] @ f['alpha']
                ll = []; preds = []
                for w in gw:
                    Kw = w * KA + (1 - w) * KC
                    f = REMLX(Kw[np.ix_(rows, rows)]).fit(ya[m])
                    ll.append(f['loglik']); preds.append(f['beta'][0] + Kw[np.ix_(b, rows)] @ f['alpha'])
                wr = tie_pick(-np.asarray(ll), gw, w0)
                P['G_reml'][j] = preds[wr]; wsel['G_reml'][j] = gw[wr]
                # inner-CV weight on the common grid WG (w0 of inner sets differ slightly; use base grid + outer w0 nearest)
                sse = inner_sse[j]
                wc = tie_pick(sse, WG, w0)
                Kw = WG[wc] * KA + (1 - WG[wc]) * KC
                f = REMLX(Kw[np.ix_(rows, rows)]).fit(ya[m])
                P['G_cv'][j] = f['beta'][0] + Kw[np.ix_(b, rows)] @ f['alpha']; wsel['G_cv'][j] = WG[wc]
                w0_log.append(w0)
            else:
                yb = Y[b, j]; mb = np.isfinite(yb)
                s = inner_sse.setdefault(j, np.zeros(len(WG)))
                for wi, w in enumerate(WG):
                    Kw = w * KA + (1 - w) * KC
                    f = REMLX(Kw[np.ix_(rows, rows)]).fit(ya[m])
                    pr = f['beta'][0] + Kw[np.ix_(b, rows)] @ f['alpha']
                    s[wi] += np.sum((pr[mb] - yb[mb]) ** 2)
    marker_counts = cache[list(cache)[-1]][4]
    cache.clear()
    # ---------------- T (atlas KRR via gene_panel_engine algebra)
    X = np.asarray(X, np.float32)
    Xs, npair = summed_X(X, meta['gene_names'], pairs['main'])
    XsS, npairS = summed_X(X, meta['gene_names'], pairs['strict'])
    variants = {'T_cur': (X, None), 'T_sum': (Xs, None), 'T_sumS': (XsS, None)}
    PT = {m: np.full((nt, len(te)), np.nan) for m in ('T_cur', 'T_sum', 'T_sumS', 'T_sep')}
    count = np.zeros(nt)
    loss = {m: np.zeros((nt, len(WIDE))) for m in variants}
    lossS = np.zeros((nt, len(WT) + 1, len(WIDE)))
    tgrid = None; w0T_log = []; wT = np.full(nt, np.nan)
    for li, (a, b) in enumerate(levels):
        outer = li == len(levels) - 1
        Ya, Yb = Y[a], Y[b]
        groups = PE.mask_groups(Ya)
        mb = np.isfinite(Yb)
        if not outer:
            count += mb.sum(0)
        for name, (XX, _) in variants.items():
            st = PE.feature_state(XX[a], 'canola_log2_rpkm')
            cols = np.flatnonzero(st['keep'])
            Xa, Xb = PE.feature_matrix(XX, a, st, cols), PE.feature_matrix(XX, b, st, cols)
            Pg = PE.fit_gram(Xa @ Xa.T, Xb @ Xa.T, Ya, groups, WIDE, 'all')
            if outer:
                for j in range(nt):
                    PT[name][j] = Pg[PE.pick(loss[name][j], count[j], 'wide'), :, j]
            else:
                d = Pg - Yb[None]
                loss[name] += np.nansum(d * d, axis=1).T
            if name == 'T_cur':
                ia = np.flatnonzero(gsub[cols] == 'A'); ic = np.flatnonzero(gsub[cols] == 'C')
                kA, cA, eA = center_trace_blocks(Xa[:, ia], Xb[:, ia]); kC, cC, eC = center_trace_blocks(Xa[:, ic], Xb[:, ic])
                w0T = eA / (eA + eC); w0T_log.append(w0T)
                if tgrid is None:
                    tgrid = wgrid(WT, w0T)
                    assert len(tgrid) <= lossS.shape[1]
                for wi, w in enumerate(tgrid):
                    # fit_gram re-centres and trace-normalises; pass the combined normalised kernel
                    Pw = PE.fit_gram(w * kA + (1 - w) * kC, w * cA + (1 - w) * cC, Ya, groups, WIDE, 'all')
                    if outer:
                        if wi == 0:
                            sel_w = np.zeros(nt, int); sel_f = np.zeros(nt, int)
                            for j in range(nt):
                                best = np.array([lossS[j, k][PE.pick(lossS[j, k], count[j], 'wide')] for k in range(len(tgrid))])
                                sel_w[j] = tie_pick(best, tgrid, float(np.mean(w0T_log[:-1])))
                                sel_f[j] = PE.pick(lossS[j, sel_w[j]], count[j], 'wide')
                                wT[j] = tgrid[sel_w[j]]
                        for j in range(nt):
                            if sel_w[j] == wi:
                                PT['T_sep'][j] = Pw[sel_f[j], :, j]
                    else:
                        d = Pw - Yb[None]
                        lossS[:, wi, :] += np.nansum(d * d, axis=1).T
            del Xa, Xb
    np.savez_compressed(os.path.join(out, f'RIPR_{scheme}_{fold}.npz'), test=te, y=Y[te].T,
                        **P, **PT, w_G_reml=wsel['G_reml'], w_G_cv=wsel['G_cv'], w_T_sep=wT,
                        w0G_outer=np.asarray(w0_log), w0T_levels=np.asarray(w0T_log), T_wgrid=tgrid, G_wgrid=WG,
                        marker_counts=np.asarray(marker_counts), n_pairs=np.array([npair, npairS]))


# ============================================================ full-data per-subgenome REML (h2 share)
def h2_unit(ds, data, out):
    rows_out = []
    if ds == 'IPK':
        G = np.load(os.path.join(data, 'G_maf.npy')).astype(float)
        M = np.load(os.path.join(data, 'M.npy')).astype(float)
        mp = json.load(open(os.path.join(data, 'ipk_map.json')))
        ssub = np.array(mp['snp_sub'])
        KA, dA = grm_vr(G[:, ssub == 'A']); KC, dC = grm_vr(G[:, ssub == 'C'])
        w0 = dA / (dA + dC)
        for j in range(M.shape[1]):
            m = np.isfinite(M[:, j]); r = np.flatnonzero(m)
            best = None
            for w in wgrid(WH, w0):
                Kw = w * KA + (1 - w) * KC
                f = reml_many(Kw[np.ix_(r, r)], M[r, j][:, None])
                if best is None or f['nll'][0] < best[0] - 1e-12:
                    best = (f['nll'][0], w, f['delta'][0], f['sigma_g2'][0])
            f0 = reml_many((w0 * KA + (1 - w0) * KC)[np.ix_(r, r)], M[r, j][:, None])
            gA = np.mean(np.diag(KA[np.ix_(r, r)])) - KA[np.ix_(r, r)].mean()
            gC = np.mean(np.diag(KC[np.ix_(r, r)])) - KC[np.ix_(r, r)].mean()
            _, w, delta, sg = best
            vA, vC, ve = sg * w * gA, sg * (1 - w) * gC, sg * delta
            rows_out.append(dict(target=j, w=w, w0=w0, h2=(vA + vC) / (vA + vC + ve), h2A=vA / (vA + vC + ve),
                                 h2C=vC / (vA + vC + ve), shareA=vA / (vA + vC) if vA + vC > 0 else np.nan,
                                 shareA_markers=w0 * gA / (w0 * gA + (1 - w0) * gC), lrt=2 * (f0['nll'][0] - best[0])))
    else:
        meta, design, X, Y, Graw, gsub, msub, pairs = ripr_load(data)
        iA, iC = np.flatnonzero(msub == 'A'), np.flatnonzero(msub == 'C')
        for j in range(Y.shape[1]):
            r = np.flatnonzero(np.isfinite(Y[:, j]))
            KA, mA, sA = training_grm(Graw, r, iA); KC, mC, sC = training_grm(Graw, r, iC)
            w0 = mA * sA / (mA * sA + mC * sC)
            best = None
            for w in wgrid(WH, w0):
                Kw = w * KA + (1 - w) * KC
                f = REMLX(Kw[np.ix_(r, r)]).fit(Y[r, j])
                if best is None or f['loglik'] > best[0] + 1e-12:
                    best = (f['loglik'], w, f['sigma_g2'], f['sigma_e2'])
            f0 = REMLX((w0 * KA + (1 - w0) * KC)[np.ix_(r, r)]).fit(Y[r, j])
            gA = np.mean(np.diag(KA[np.ix_(r, r)])) - KA[np.ix_(r, r)].mean()
            gC = np.mean(np.diag(KC[np.ix_(r, r)])) - KC[np.ix_(r, r)].mean()
            _, w, sg, se = best
            vA, vC = sg * w * gA, sg * (1 - w) * gC
            rows_out.append(dict(target=j, w=w, w0=w0, h2=(vA + vC) / (vA + vC + se), h2A=vA / (vA + vC + se),
                                 h2C=vC / (vA + vC + se), shareA=vA / (vA + vC) if vA + vC > 0 else np.nan,
                                 shareA_markers=w0 * gA / (w0 * gA + (1 - w0) * gC), lrt=2 * (best[0] - f0['loglik']),
                                 mA=mA, mC=mC))
    json.dump(rows_out, open(os.path.join(out, f'{ds}_h2.json'), 'w'), default=float)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--scheme', required=True); ap.add_argument('--fold', type=int, default=0); ap.add_argument('--maxt', type=int, default=0)
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    t0 = time.time()
    if A.scheme == 'h2':
        h2_unit(A.ds, A.data, A.out)
    elif A.ds == 'IPK':
        ipk_unit(A.data, A.scheme, A.fold, A.out, A.maxt)
    else:
        ripr_unit(A.data, A.scheme, A.fold, A.out, A.maxt)
    print(json.dumps(dict(ds=A.ds, scheme=A.scheme, fold=A.fold, sec=round(time.time() - t0, 1))), flush=True)
