#!/usr/bin/env python
"""tgain_engine.py -- rule R3 (paper 1, 2026-11-25): when does a transcriptome add information beyond the genome?

Per dataset (one work unit):
  1. stored out-of-fold predictions (random 5-fold partitions) of LIN-G, LIN-T, LIN-GT (and T_G / T_R where stored)
     -> per-metabolite pooled Pearson r (constant prediction -> r = 0), gain = r(GT) - r(G)
  2. expression h2 of every expressed gene: one REML estimator for all datasets (intercept-only GBLUP on the dataset's
     genomic relationship matrix K, fine log10(delta) grid, h2 = mean diag K / (mean diag K + delta)), all lines;
     plus a structure-adjusted version with the top 5 eigenvectors of K as fixed covariates
  3. metabolite SNP h2 (same estimator, all lines with a value)
  4. within outer training folds: marginal |r| gene ranking and ridge (linear-kernel, GCV-tuned) gene weights for each
     metabolite -> expression h2 of the genes that carry the metabolite's T signal (averaged over the 5 folds)
  5. h2 of the pooled out-of-fold T prediction; residualisation of the T prediction on the G prediction
numpy/scipy only. No metabolite value of an outer test fold is used for gene ranking or weights.
"""
import os, sys, json, time, argparse
import numpy as np
from scipy.linalg import eigh

sys.path.insert(0, '/tasks/pnl/code')
import gene_panel_engine as pe   # feature_state / feature_matrix / level_labels / ipk partitions (read-only import)

LOGD = np.round(np.arange(-5.0, 5.0001, 0.02), 4)    # log10 delta grid (h2 from ~1e-5 to ~0.99999)
TOPK = (10, 50, 200)
NPC = 5
SETUP = {'CUBIC_leaf': '/tasks/ag/out/setup/CUBIC_leaf', 'WiDiv': '/tasks/ag/out/setup/WiDiv',
         'Rice210': '/tasks/ag/out/setup/Rice210', 'Canola_RIPR': '/tasks/ag/out/setup/Canola_RIPR',
         'AMP_kernel': '/tasks/ag/out/setup/AMP_kernel', 'SWEET': '/tasks/swc/out/setup/SWEET_GTM', 'IPK': '/tasks/ipk/data'}
LABELS = {'CUBIC_leaf': 'order', 'WiDiv': 'ols'}


def log(**kw):
    print(json.dumps(kw), flush=True)


# ------------------------------------------------------------------ REML (one estimator everywhere)
class Spectral:
    def __init__(self, K, npc=0):
        K = np.asarray(K, float)
        K = (K + K.T) / 2
        self.kd = float(np.mean(np.diag(K)))
        d, U = eigh(K)
        d = np.clip(d, 0, None)
        self.d, self.U, self.n = d, U, len(d)
        X = np.ones((self.n, 1))
        if npc:
            X = np.column_stack([X, U[:, np.argsort(-d)[:npc]]])
        self.Xt = U.T @ X
        self.p = X.shape[1]

    def h2(self, Y, chunk=4096):
        """REML h2 for every column of Y (n x g, finite). Returns h2, log10 delta, at-edge flag."""
        Y = np.asarray(Y, float)
        if Y.ndim == 1:
            Y = Y[:, None]
        g = Y.shape[1]
        out_h2, out_ld, out_edge = np.full(g, np.nan), np.full(g, np.nan), np.zeros(g, bool)
        n, p = self.n, self.p
        for s in range(0, g, chunk):
            Yc = Y[:, s:s + chunk]
            sd = Yc.std(0)
            ok = sd > 1e-12
            if not ok.any():
                continue
            yt = self.U.T @ ((Yc[:, ok] - Yc[:, ok].mean(0)) / sd[ok])
            yt2 = yt * yt
            best = np.full(ok.sum(), -np.inf); bj = np.zeros(ok.sum(), int)
            for j, ld in enumerate(LOGD):
                w = 1.0 / (self.d + 10.0 ** ld)
                A = (self.Xt * w[:, None]).T @ self.Xt
                b = (self.Xt * w[:, None]).T @ yt
                beta = np.linalg.solve(A, b)
                Q = w @ yt2 - np.sum(b * beta, 0)
                Q = np.maximum(Q, 1e-300)
                ll = -0.5 * ((n - p) * np.log(Q / (n - p)) + np.sum(np.log(self.d + 10.0 ** ld)) + np.linalg.slogdet(A)[1])
                upd = ll > best
                best[upd] = ll[upd]; bj[upd] = j
            idx = np.arange(s, min(s + chunk, g))[ok]
            ld = LOGD[bj]
            out_ld[idx] = ld
            out_h2[idx] = self.kd / (self.kd + 10.0 ** ld)
            out_edge[idx] = (bj == 0) | (bj == len(LOGD) - 1)
        return out_h2, out_ld, out_edge


def h2_masked(K, Y, npc=0):
    """Metabolite h2 with per-metabolite missing values: eigen per missingness pattern."""
    Y = np.asarray(Y, float)
    res = np.full(Y.shape[1], np.nan)
    groups = {}
    for j in range(Y.shape[1]):
        groups.setdefault(np.isfinite(Y[:, j]).tobytes(), []).append(j)
    for key, js in groups.items():
        m = np.frombuffer(key, bool)
        if m.sum() < 20:
            continue
        sp = Spectral(K[np.ix_(m, m)], npc)
        res[js] = sp.h2(Y[m][:, js])[0]
    return res


# ------------------------------------------------------------------ data
def grm(G):
    return pe.grm(G)


def amp_state(X):
    raw = np.asarray(X, float)
    keep0 = (raw >= 1).mean(0) >= .10
    z = np.log2(np.clip(raw, 0, None) + 1)
    mean, sd = z.mean(0), z.std(0)
    keep = keep0 & (sd > 1e-6)
    return dict(mean=mean, scale=np.where(sd > 1e-6, sd, 1.0), keep=keep, log=True)


def state_for(D, rows):
    if D['kind'] == 'amp_fpkm':
        return amp_state(D['X'][rows])
    st = pe.feature_state(D['X'][rows], D['kind'])
    st['log'] = False
    return st


def fmat(D, rows, st, cols):
    x = np.asarray(D['X'][rows], float)[:, cols]
    if st.get('log'):
        x = np.log2(np.clip(x, 0, None) + 1)
    mu, sd = st['mean'][cols], st['scale'][cols]
    return (np.where(np.isfinite(x), x, mu) - mu) / sd


def load(ds):
    f = SETUP[ds]
    D = dict(name=ds)
    if ds == 'IPK':
        G = np.load(f + '/G_maf.npy').astype(float)
        D['K'] = grm(G)
        D['X'] = np.load(f + '/T_log2.npy').astype(float)
        D['Y'] = np.load(f + '/M.npy').astype(float)
        D['targets'] = [str(t) for t in json.load(open(f + '/M_ids.json', encoding='utf-8'))]
        D['kind'] = 'tmm_log2'
        D['genes'] = None
        D['parts'] = [(np.asarray(a), np.asarray(b)) for a, b in pe.random_folds(len(D['K']))]
        D['labels'] = 'raw'
    else:
        meta = json.load(open(f + '/metadata.json', encoding='utf-8-sig'))
        D['targets'] = [str(t) for t in meta['targets']]
        D['genes'] = meta.get('gene_names')
        D['kind'] = meta['x_kind']
        D['X'] = np.load(f + '/X.npy', mmap_mode='r')
        D['Y'] = np.asarray(np.load(f + '/Y.npy'), float)
        D['K'] = np.asarray(np.load(f + '/K.npy'), float)
        D['labels'] = LABELS.get(ds, 'raw')
        if D['labels'] == 'order':
            D['order'] = np.asarray(np.load(f + '/order.npy'), float)
        if D['labels'] == 'ols':
            D['C'] = np.asarray(np.load(f + '/C.npy'), float)
        parts = json.load(open(f + '/design.json', encoding='utf-8-sig'))['partitions']['random']
        D['parts'] = [(np.asarray(p['train'], int), np.asarray(p['test'], int)) for p in parts]
    D['n'] = len(D['K'])
    return D


def stored_predictions(D):
    """Pooled out-of-fold predictions (n x T) for each stored arm, and the stored y."""
    ds, n, T = D['name'], D['n'], len(D['targets'])
    arms = {}
    tests = []
    if ds == 'IPK':
        for k in range(5):
            z = np.load(f'/tasks/ipk/results/random_{k}.npz')
            te, ti = z['test'], z['target_idx']
            tests.append(te)
            for a in ('G', 'T', 'GT', 'TG', 'TR'):
                arms.setdefault(a, np.full((n, T), np.nan))[np.ix_(te, ti)] = z['pred_' + a]
            arms.setdefault('y', np.full((n, T), np.nan))[np.ix_(te, ti)] = D['Y'][np.ix_(te, ti)]
    else:
        base = '/tasks/swc/out/results/base/SWEET_GTM_random_{k}.npz' if ds == 'SWEET' else '/tasks/ag/out/results/base/' + ds + '_random_{k}.npz'
        for k in range(5):
            z = np.load(base.format(k=k))
            te = z['test']; tests.append(te)
            tg = [str(t) for t in z['targets']]
            ti = np.array([D['targets'].index(t) for t in tg])
            for a in ('y', 'G', 'T', 'GT'):
                arms.setdefault(a, np.full((n, T), np.nan))[np.ix_(te, ti)] = z[a].T
        fa = f'/tasks/ag/out/results/A/{ds}_random.npz'
        if os.path.exists(fa):
            z = np.load(fa)
            for a in ('TG', 'TR'):
                arms[a] = z[a].T
            arms['TA'] = z['T'].T
            arms['yA'] = z['y'].T
    tests = np.concatenate(tests)
    for (a, b), te in zip(D['parts'], np.split(tests, np.cumsum([len(p[1]) for p in D['parts']])[:-1])):
        assert np.array_equal(np.sort(b), np.sort(te)), 'stored test rows differ from the partition'
    return arms


def pr(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 5:
        return np.nan
    y, p = y[m], p[m]
    if np.std(p) < 1e-12 * max(1.0, np.std(y)) or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(y, p)[0, 1])


# ------------------------------------------------------------------ ridge weights (training rows only)
def ridge_weights(Xa, y, grid=10.0 ** np.arange(-3, 3.01, 0.25)):
    """Linear-kernel ridge on standardised training features; penalty by GCV. Returns primal weights (p,)."""
    yc = y - y.mean()
    Xc = Xa - Xa.mean(0)
    Kt = Xc @ Xc.T
    s, V = eigh(Kt)
    s = np.clip(s, 0, None)
    pv = V.T @ yc
    sc = float(np.mean(s[s > 0])) if (s > 0).any() else 1.0
    n = len(y)
    best, bl = np.inf, None
    for g in grid:
        lam = g * sc
        f = s / (s + lam)
        res = yc - V @ (f * pv)
        gcv = n * float(res @ res) / max(n - f.sum() - 1, 1) ** 2
        if gcv < best:
            best, bl = gcv, lam
    alpha = V @ (pv / (s + bl))
    return Xc.T @ alpha, bl / sc


def run(ds, out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    D = load(ds)
    n, T = D['n'], len(D['targets'])
    log(ds=ds, n=n, targets=T, p=int(D['X'].shape[1]), step='loaded', sec=round(time.time() - t0, 1))
    # ---- 1. stored predictions
    A = stored_predictions(D)
    y = A['y']
    rec = {t: {} for t in range(T)}
    for j in range(T):
        rec[j]['n_lines'] = int(np.isfinite(y[:, j]).sum())
        for a in ('G', 'T', 'GT', 'TG', 'TR', 'TA'):
            if a in A:
                yy = A['yA'][:, j] if (a in ('TG', 'TR', 'TA') and 'yA' in A) else y[:, j]
                rec[j]['r_' + a] = pr(yy, A[a][:, j])
    log(ds=ds, step='stored_r', sec=round(time.time() - t0, 1))
    # ---- 2. gene h2 (all lines, global feature state)
    st = state_for(D, np.arange(n))
    cols = np.flatnonzero(st['keep'])
    Xall = fmat(D, np.arange(n), st, cols)
    sp0 = Spectral(D['K'], 0)
    spP = Spectral(D['K'], NPC)
    h2, ld, edge = sp0.h2(Xall)
    h2p, _, _ = spP.h2(Xall)
    gh2 = np.full(D['X'].shape[1], np.nan); gh2[cols] = h2
    gh2p = np.full(D['X'].shape[1], np.nan); gh2p[cols] = h2p
    names = D['genes'] if D['genes'] is not None else [f'gene{i}' for i in range(D['X'].shape[1])]
    with open(os.path.join(out, 'gene_h2.csv'), 'w') as fh:
        fh.write('col,gene,h2,h2_pc5,log10_delta,at_edge,mean_expr,sd_expr\n')
        for q, cidx in enumerate(cols):
            fh.write(f'{cidx},{names[cidx]},{h2[q]:.6g},{h2p[q]:.6g},{ld[q]:.4g},{int(edge[q])},{st["mean"][cidx]:.6g},{st["scale"][cidx]:.6g}\n')
    log(ds=ds, step='gene_h2', n_genes=int(len(cols)), median_h2=float(np.nanmedian(h2)), median_h2_pc5=float(np.nanmedian(h2p)), sec=round(time.time() - t0, 1))
    del Xall
    chk = {}
    try:
        if ds == 'IPK':
            old = np.load('/tasks/ipk/results/random_0.npz')['gene_h2_sample']
            oo = np.full(D['X'].shape[1], np.nan); oo[:len(old)] = old
        else:
            fs = [f'/tasks/ag/out/checkpoints/A_features/{ds}/random/{k}/level_3_h2.npz' for k in range(5)]
            M = np.full((5, D['X'].shape[1]), np.nan)
            for k, fz in enumerate(fs):
                if os.path.exists(fz):
                    z = np.load(fz); M[k, z['gene']] = z['h2']
            oo = np.nanmedian(M, 0) if np.isfinite(M).any() else None
        if oo is not None:
            mm = np.isfinite(oo) & np.isfinite(gh2)
            from scipy.stats import spearmanr
            chk = dict(n_common=int(mm.sum()), pearson=float(np.corrcoef(oo[mm], gh2[mm])[0, 1]), spearman=float(spearmanr(oo[mm], gh2[mm])[0]),
                       median_old=float(np.median(oo[mm])), median_new_common=float(np.median(gh2[mm])))
    except Exception as e:      # the check is descriptive only
        chk = dict(error=repr(e))
    log(ds=ds, step='h2_check', **chk)
    # ---- 3. metabolite h2 (labels corrected on all lines as in the atlas)
    Yall, _ = pe.level_labels(dict(D, labels=D['labels']), np.arange(n), np.arange(n)) if D['labels'] != 'raw' else (D['Y'].copy(), None)
    h2M = h2_masked(D['K'], Yall, 0)
    h2Mp = h2_masked(D['K'], Yall, NPC)
    # ---- 4. fold-wise gene ranking and ridge weights
    acc = {k: np.zeros((5, T)) for k in [f'h2_top{k}' for k in TOPK] + [f'h2pc_top{k}' for k in TOPK] + ['h2_wsq', 'h2pc_wsq', 'h2_wtop50', 'maxabsr', 'ridge_frac']}
    for k in acc:
        acc[k][:] = np.nan
    top50 = np.full((5, T, 50), -1, np.int32)
    for f, (a, b) in enumerate(D['parts']):
        sta = state_for(D, a)
        ca = np.flatnonzero(sta['keep'])
        Xa = fmat(D, a, sta, ca)
        Ya, _ = pe.level_labels(D, a, b) if D['labels'] != 'raw' else (D['Y'][a].copy(), None)
        hg, hgp = gh2[ca], gh2p[ca]
        ok = np.isfinite(hg)
        for mask, tidx in pe.mask_groups(Ya):
            if mask.sum() < 20:
                continue
            xc = Xa[mask] - Xa[mask].mean(0)
            xn = np.sqrt((xc * xc).sum(0)) + 1e-300
            Yc = Ya[mask][:, tidx]; Yc = Yc - Yc.mean(0)
            Rm = np.abs((xc.T @ Yc) / (xn[:, None] * np.sqrt((Yc * Yc).sum(0))[None, :] + 1e-300))
            s, V = eigh(xc @ xc.T)
            s = np.clip(s, 0, None)
            sc = float(np.mean(s[s > 0]))
            PV = V.T @ Yc
            nn = int(mask.sum())
            grid = 10.0 ** np.arange(-3, 3.01, 0.25)
            gcv = np.zeros((len(grid), len(tidx)))
            for gi, g in enumerate(grid):
                fsh = s / (s + g * sc)
                res = Yc - V @ (fsh[:, None] * PV)
                gcv[gi] = nn * (res * res).sum(0) / max(nn - fsh.sum() - 1, 1) ** 2
            gbest = grid[np.argmin(gcv, 0)]
            Alpha = V @ (PV / (s[:, None] + gbest[None, :] * sc))
            Wt = xc.T @ Alpha                       # primal weights on standardised genes (p x targets)
            for q, j in enumerate(tidx):
                ar = Rm[:, q]
                ordr = np.argsort(-np.where(ok, ar, -1), kind='stable')
                acc['maxabsr'][f, j] = float(ar[ordr[0]])
                for k in TOPK:
                    acc[f'h2_top{k}'][f, j] = float(np.mean(hg[ordr[:k]]))
                    acc[f'h2pc_top{k}'][f, j] = float(np.mean(hgp[ordr[:k]]))
                top50[f, j] = ca[ordr[:50]]
                w2 = np.where(ok, Wt[:, q] ** 2, 0)
                acc['h2_wsq'][f, j] = float(np.sum(w2 * np.nan_to_num(hg)) / np.sum(w2))
                acc['h2pc_wsq'][f, j] = float(np.sum(w2 * np.nan_to_num(hgp)) / np.sum(w2))
                ow = np.argsort(-w2, kind='stable')[:50]
                acc['h2_wtop50'][f, j] = float(np.mean(hg[ow]))
                acc['ridge_frac'][f, j] = float(gbest[q])
        log(ds=ds, step='fold', fold=f, kept=int(len(ca)), sec=round(time.time() - t0, 1))
    np.savez_compressed(os.path.join(out, 'top50_genes.npz'), top50=top50, targets=np.asarray(D['targets']))
    # ---- 5. properties of the pooled out-of-fold T prediction
    rows = []
    for j in range(T):
        R = rec[j]
        m = np.isfinite(y[:, j]) & np.isfinite(A['T'][:, j]) & np.isfinite(A['G'][:, j])
        pt, pg, yy = A['T'][m, j], A['G'][m, j], y[m, j]
        R['h2_M'] = h2M[j]; R['h2_M_pc5'] = h2Mp[j]
        if np.std(pt) > 1e-12 and np.std(pg) > 1e-12:
            Kc = D['K'][np.ix_(m, m)]
            R['h2_That'] = float(Spectral(Kc, 0).h2(pt)[0][0])
            R['h2_Ghat_check'] = float(Spectral(Kc, 0).h2(pg)[0][0])
            Z = np.column_stack([np.ones(m.sum()), pg])
            coef, *_ = np.linalg.lstsq(Z, pt, rcond=None)
            res = pt - Z @ coef
            R['corr_That_Ghat'] = float(np.corrcoef(pt, pg)[0, 1])
            R['r_unique'] = pr(yy, res)
            R['share_unique'] = (R['r_unique'] ** 2 / R['r_T'] ** 2) if (R.get('r_T') or 0) > 0 else np.nan
        else:
            for k in ('h2_That', 'h2_Ghat_check', 'corr_That_Ghat', 'r_unique', 'share_unique'):
                R[k] = np.nan
        for k in acc:
            R[k] = float(np.nanmean(acc[k][:, j])) if np.isfinite(acc[k][:, j]).any() else np.nan
        R['dataset'] = ds; R['target'] = D['targets'][j]
        rows.append(R)
    keys = ['dataset', 'target', 'n_lines', 'r_G', 'r_T', 'r_GT', 'r_TG', 'r_TR', 'r_TA', 'h2_M', 'h2_M_pc5', 'h2_That', 'h2_Ghat_check',
            'corr_That_Ghat', 'r_unique', 'share_unique'] + list(acc)
    with open(os.path.join(out, 'per_metabolite.csv'), 'w') as fh:
        fh.write(','.join(keys) + '\n')
        for R in rows:
            fh.write(','.join('' if R.get(k) is None or (isinstance(R.get(k), float) and not np.isfinite(R.get(k))) else (str(R[k]) if isinstance(R[k], str) else f'{R[k]:.6g}') for k in keys) + '\n')
    json.dump(dict(ds=ds, n=n, targets=T, n_genes=int(len(cols)), median_h2=float(np.nanmedian(h2)), median_h2_pc5=float(np.nanmedian(h2p)),
                   share_h2_gt_0p9=float(np.mean(h2 > 0.9)), share_edge=float(np.mean(edge)), h2_check_vs_stored=chk, seconds=time.time() - t0, logd_grid=[float(LOGD[0]), float(LOGD[-1]), 0.02]),
              open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    log(ds=ds, step='done', sec=round(time.time() - t0, 1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True)
    ap.add_argument('--out', default='/work/out')
    a = ap.parse_args()
    run(a.ds, os.path.join(a.out, a.ds))
