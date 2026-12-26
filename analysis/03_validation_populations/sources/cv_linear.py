"""track B, linear worker: reference models (T ridge, GBLUP, G+T NNLS stack), I1 learning-curve subsamples,
I2 targeted training sets, I3 label denoising (WiDiv), A3 GBLUP pseudo-labels (C1 check, C2 test), A4 multi-trait GBLUP,
A5 pathway-prior two-kernel T ridge (WiDiv).  One checkpoint per (dataset, scheme, outer fold).
Usage: python cv_linear.py <dataset> <scheme> <fold> [--synthetic]
"""
import os
import sys
import pickle
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv_core as rc  # noqa: E402
import segment_data as rd  # noqa: E402

WIDE = 10.0 ** np.round(np.arange(-11, 7.0001, 0.25), 2)


# ----------------------------------------------------------------------------- training-set caches
class TrainingSet:
    """Label-independent T kernels for the inner splits and the outer refit of one training set."""

    def __init__(self, D, tr, inner, ev, a5=False):
        self.D, self.tr, self.ev = D, np.asarray(tr), np.asarray(ev)
        self.levels = [(np.asarray(a), np.asarray(b)) for a, b in inner] + [(self.tr, self.ev)]
        self.kT, self.kP, self.n_genes = None, None, []
        self._krr = {}
        if D['has_T']:
            self.kT = []
            self.kP = [] if a5 else None
            for a, b in self.levels:
                Xa, Xb, keep = rc.features(D, a, b)
                self.kT.append(rc.block_kernel(Xa, Xb))
                self.n_genes.append(int(keep.sum()))
                if a5:
                    colmap = -np.ones(len(keep), int)
                    colmap[keep] = np.arange(int(keep.sum()))
                    dct = {}
                    for t in D['targets']:
                        cols = colmap[D['a5_sets'][t]]
                        cols = cols[cols >= 0]
                        src = 'target_pathway_genes'
                        if len(cols) < rc.A5_MIN_GENES:
                            cols = colmap[D['a5_sets']['_enzyme']]
                            cols = cols[cols >= 0]
                            src = 'corncyc_enzyme_genes'
                        dct[t] = (rc.block_kernel(Xa[:, cols], Xb[:, cols]), int(len(cols)), src)
                    self.kP.append(dct)
                del Xa, Xb

    def krr(self, tag, li, k, c, mask):
        key = (tag, li, mask.tobytes())
        if key not in self._krr:
            self._krr[key] = rc.KRR(k, c, mask)
        return self._krr[key]


def ridge_cv(ts, lf, kern_fn, tag):
    """Tuned kernel ridge: fraction by pooled inner MSE (edge extension), inner OOF at the selected fraction,
    outer refit. kern_fn(li) -> (k_train, cross) for level li."""
    items = []
    for li, (a, b) in enumerate(ts.levels[:-1]):
        ya, yb = lf(a, b)
        ma, mb = np.isfinite(ya), np.isfinite(yb)
        k, c = kern_fn(li)
        kr = ts.krr(tag, li, k, c, ma)
        P = kr.path(ya[ma], WIDE)
        items.append((P, yb, mb, b))
    sse_w = sum(np.sum((P[:, mb] - yb[mb][None, :]) ** 2, axis=1) for P, yb, mb, b in items)
    cnt = sum(int(mb.sum()) for P, yb, mb, b in items)
    lw = np.log10(WIDE)

    def inner_fn(fr):
        idx = [int(np.argmin(np.abs(lw - np.log10(f)))) for f in fr]
        assert all(abs(lw[i] - np.log10(f)) < 1e-6 for i, f in zip(idx, fr)), 'fraction outside the precomputed grid'
        return sse_w[idx], cnt
    f, info = rc.tune_fraction(inner_fn)
    j = int(np.argmin(np.abs(np.log10(WIDE) - np.log10(f))))
    tr = ts.levels[-1][0]
    pos = {int(r): i for i, r in enumerate(tr)}
    oof = np.full(len(tr), np.nan)
    for P, yb, mb, b in items:
        oof[[pos[int(r)] for r in b]] = P[j]
    a, b = ts.levels[-1]
    ytr, yev = lf(a, b)
    m = np.isfinite(ytr)
    k, c = kern_fn(len(ts.levels) - 1)
    kr = ts.krr(tag, len(ts.levels) - 1, k, c, m)
    pred = kr.path(ytr[m], [f])[0]
    return dict(pred=pred, oof=oof, ytr=ytr, yev=yev, info=info)


def gblup_cv(D, ts, lf):
    tr = ts.levels[-1][0]
    pos = {int(r): i for i, r in enumerate(tr)}
    oof = np.full(len(tr), np.nan)
    infos = []
    for a, b in ts.levels[:-1]:
        ya, yb = lf(a, b)
        m = np.isfinite(ya)
        fit = D['_reml_cache'](a[m]).fit(ya[m], np.ones((int(m.sum()), 1)))
        oof[[pos[int(r)] for r in b]] = fit['beta'][0] + D['K'][np.ix_(b, a[m])] @ fit['alpha']
        infos.append(fit['log_delta'])
    a, b = ts.levels[-1]
    ytr, yev = lf(a, b)
    m = np.isfinite(ytr)
    fit = D['_reml_cache'](a[m]).fit(ytr[m], np.ones((int(m.sum()), 1)))
    pred = fit['beta'][0] + D['K'][np.ix_(b, a[m])] @ fit['alpha']
    return dict(pred=pred, oof=oof, ytr=ytr, yev=yev, fit=fit,
                info=dict(log_delta=fit['log_delta'], edge=fit['edge'], n_extensions=fit['n_extensions'],
                          inner_log_delta=infos))


STACK_MIN_REL_SD = 1e-4   # erratum 2: a component whose inner OOF predictions are numerically constant gets weight 0


def stack(rT, rG):
    y = rT['ytr']
    m = np.isfinite(y) & np.isfinite(rT['oof']) & np.isfinite(rG['oof'])
    Z = np.column_stack([rT['oof'][m], rG['oof'][m]])
    sd_y = float(np.std(y[m]))
    rel_sd = Z.std(0) / sd_y
    keep = rel_sd > STACK_MIN_REL_SD
    w = np.zeros(2)
    b0 = float(np.mean(y[m]))
    if keep.any():
        b0, wk = rc.nnls_intercept(Z[:, keep], y[m])
        w[keep] = wk
    return b0 + w[0] * rT['pred'] + w[1] * rG['pred'], dict(b0=float(b0), wT=float(w[0]), wG=float(w[1]),
                                                             dropped=[n for n, k in zip(('T', 'G'), keep) if not k],
                                                             rel_sd_T=float(rel_sd[0]), rel_sd_G=float(rel_sd[1]))


def models_for(D, ts, lf, a5_target=None):
    """Reference model set for one label function: T ridge, GBLUP, G+T stack (G only when the dataset has no T)."""
    out = {}
    rG = gblup_cv(D, ts, lf)
    out['G'] = dict(pred=rG['pred'], info=rG['info'])
    out['yev'] = rG['yev']
    if ts.kT is not None:
        rT = ridge_cv(ts, lf, lambda li: ts.kT[li], 'T')
        out['T'] = dict(pred=rT['pred'], info=rT['info'])
        p, w = stack(rT, rG)
        out['GT'] = dict(pred=p, info=w)
        out['_rT'] = rT
    else:
        out['GT'] = dict(pred=rG['pred'], info=dict(note='no T: G+T reference = GBLUP'))
    out['_rG'] = rG
    return out


def a5_fit(ts, lf, target):
    """Two-kernel T ridge (1-w) K_all + w K_pathway, (w, fraction) by pooled inner MSE; ties -> smaller w."""
    best = None
    rec = []
    for w in rc.A5_W:
        def kern(li, w=w):
            (ka, ca) = ts.kT[li]
            (kp, cp), _, _ = ts.kP[li][target]
            return (1 - w) * ka + w * kp, (1 - w) * ca + w * cp
        r = ridge_cv(ts, lf, kern, f'A5_{target}_{w}')
        rec.append(dict(w=w, inner_mse=r['info']['inner_mse'], log10_fraction=r['info']['log10_fraction']))
        if best is None or r['info']['inner_mse'] < best[1]['info']['inner_mse'] - 1e-12 * abs(best[1]['info']['inner_mse']):
            best = (w, r)
    w, r = best
    _, ng, src = ts.kP[-1][target]
    return dict(pred=r['pred'], info=dict(w=w, n_genes=ng, gene_source=src, log10_fraction=r['info']['log10_fraction'],
                                          at_edge=r['info']['at_edge'], grid=rec))


def pseudo_label(D, tr, te, lf):
    """C1 fixed-point check and C2 test. Pool = outer test lines + outer training lines without the target label."""
    ytr, yte = lf(tr, te)
    m = np.isfinite(ytr)
    trm = tr[m]
    pool = np.r_[te, tr[~m]]
    fit = D['_reml_cache'](trm).fit(ytr[m], np.ones((len(trm), 1)))
    K = D['K']
    base_te = fit['beta'][0] + K[np.ix_(te, trm)] @ fit['alpha']
    pseudo = fit['beta'][0] + K[np.ix_(pool, trm)] @ fit['alpha']
    rows = np.r_[trm, pool]
    yy = np.r_[ytr[m], pseudo]
    c1, _ = rc.gblup_fixed(K, rows, te, yy, fit['log_delta'])
    R = rc.REMLX(K[np.ix_(rows, rows)])
    f2 = R.fit(yy, np.ones((len(rows), 1)))
    c2 = f2['beta'][0] + K[np.ix_(te, rows)] @ f2['alpha']
    return dict(C2=c2, base=base_te, C1_max_abs_change=float(np.max(np.abs(c1 - base_te))),
                info=dict(log_delta_train=fit['log_delta'], log_delta_C2=f2['log_delta'], n_pool=len(pool),
                          n_pool_train_missing=int((~m).sum())))


# ----------------------------------------------------------------------------- A4 multi-trait GBLUP
def st_blups(D, rows, Y):
    """In-sample single-trait REML BLUPs for many traits sharing one eigendecomposition (finite rows; missing values in
    candidate columns are mean-filled for ranking only)."""
    R = D['_reml_cache'](rows)
    Ym = np.where(np.isfinite(Y), Y, np.nanmean(Y, 0))
    yt = R.U.T @ Ym
    h = R.U.T @ np.ones(len(rows))
    best_ll = np.full(Y.shape[1], -np.inf)
    best_g = np.zeros_like(Ym)
    grid = rc.LOG_DELTA
    n = len(rows)
    for ld in grid:
        w = 1.0 / (R.d + 10.0 ** ld)
        A = float(np.sum(h * h * w))
        beta = (h * w) @ yt / A
        r = yt - h[:, None] * beta[None, :]
        Q = np.sum(r * r * w[:, None], 0)
        ll = -0.5 * ((n - 1) * np.log(Q / (n - 1)) + np.sum(np.log(R.d + 10.0 ** ld)) + np.log(A))
        better = ll > best_ll
        if better.any():
            g = R.U @ ((R.d * w)[:, None] * r[:, better])
            best_g[:, better] = g
            best_ll[better] = ll[better]
    return best_g


def mt_predict(D, rows, Yc, ev):
    """Fit MT REML on complete rows (columns: target first) and predict the target for ev rows (mu + genetic BLUP)."""
    K = D['K']
    R = D['_reml_cache'](rows)
    fit = rc.mt_fit(R.d, R.U, Yc)
    pred = fit['mu'][0] + K[np.ix_(ev, rows)] @ fit['coef'][:, 0]
    return pred, fit


def a4_fit(D, levels, target, lf_all, cand_names):
    """Multi-trait GBLUP: auxiliaries ranked by |r| of in-sample single-trait BLUPs (training rows of each fit),
    top m with m in MT_M chosen by pooled inner MSE (m = 0 is single-trait GBLUP); ties -> smaller m."""
    sse = {m: 0.0 for m in rc.MT_M}
    cnt = 0
    recs = []

    def one_level(a, b, ms):
        yt_a, yt_b = lf_all[target](a, b)
        fa = np.isfinite(yt_a)
        A = np.column_stack([lf_all[c](a, b)[0] for c in cand_names])
        ok = np.isfinite(A[fa]).mean(0) >= rc.MT_MIN_FINITE
        rows = a[fa]
        G = st_blups(D, rows, np.column_stack([yt_a[fa], A[fa][:, ok]]))
        gt, gc = G[:, 0], G[:, 1:]
        r = np.array([abs(np.corrcoef(gt, gc[:, j])[0, 1]) if gc[:, j].std() > 0 else 0.0 for j in range(gc.shape[1])])
        order = np.argsort(-r, kind='stable')
        names_ok = [c for c, o in zip(cand_names, ok) if o]
        preds = {}
        fits = {}
        for m in ms:
            if m == 0:
                fit = D['_reml_cache'](rows).fit(yt_a[fa], np.ones((len(rows), 1)))
                preds[0] = fit['beta'][0] + D['K'][np.ix_(b, rows)] @ fit['alpha']
                continue
            sel = order[:m]
            Aa = A[fa][:, ok][:, sel]
            cc_ = np.isfinite(Aa).all(1)
            p, fit = mt_predict(D, rows[cc_], np.column_stack([yt_a[fa][cc_], Aa[cc_]]), b)
            preds[m] = p
            fits[m] = dict(aux=[names_ok[i] for i in sel], n_rows=int(cc_.sum()), em_iter=fit['em_iter'],
                           polish_success=fit['polish_success'], polish_gain=fit['polish_gain'],
                           rg=float(fit['Sg'][0, 1] / np.sqrt(fit['Sg'][0, 0] * fit['Sg'][1, 1])))
        return preds, yt_b, fits
    for a, b in levels[:-1]:
        preds, yb, fits = one_level(a, b, rc.MT_M)
        mb = np.isfinite(yb)
        for m in rc.MT_M:
            sse[m] += float(np.sum((preds[m][mb] - yb[mb]) ** 2))
        cnt += int(mb.sum())
        recs.append(fits)
    mse = {m: sse[m] / cnt for m in rc.MT_M}
    best_m = min(rc.MT_M, key=lambda m: (round(mse[m], 12), m))
    a, b = levels[-1]
    preds, yb, fits = one_level(a, b, sorted({0, best_m}))
    return dict(MT=preds[best_m], ST=preds[0], info=dict(m=best_m, inner_mse=mse, outer=fits.get(best_m), inner=recs))


# ----------------------------------------------------------------------------- worker
def run(ds, scheme, fold, synthetic=False):
    t0 = time.time()
    D = rd.load(ds)
    if synthetic:
        g = np.random.default_rng(99)
        D['Y'] = D['Y'].apply(lambda c: np.where(np.isfinite(c), g.standard_normal(len(c)), np.nan))
        D['Yall'] = D['Yall'].apply(lambda c: np.where(np.isfinite(c), g.standard_normal(len(c)), np.nan))
        D['Y'] = D['Yall'][D['targets']].copy()
    outdir = (rc.ROOT / 'dryrun' if synthetic else rc.OUT) / 'linear'
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f'{ds}_{scheme}_{fold}.pkl'
    if path.exists():
        return
    logf = rc.LOGS / f'linear_{ds}.log'
    part = D['parts'][scheme][fold]
    tr, te, inner = part['train'], part['test'], part['inner']
    arms = D['design']['arms'][f'{scheme}|{fold}']
    targets = D['targets']
    res = dict(ds=ds, scheme=scheme, fold=fold, test=te, train=tr, targets=targets, ref={}, I3={}, A5={}, C={}, A4={},
               arms={}, timing={})
    ts = TrainingSet(D, tr, inner, te, a5=(ds == 'WiDiv'))
    res['n_genes'] = ts.n_genes
    for t in targets:
        lf = rc.label_fn(D, t, 'L1')
        mo = models_for(D, ts, lf)
        res['ref'][t] = {k: v for k, v in mo.items() if not k.startswith('_')}
        if ds == 'WiDiv':
            res['A5'][t] = a5_fit(ts, lf, t)
            for ver in ['L2_true'] + [f'L2_perm{k}' for k in range(1, rc.I3_N_PERM + 1)]:
                m2 = models_for(D, ts, rc.label_fn(D, t, ver))
                res['I3'].setdefault(t, {})[ver] = {k: v for k, v in m2.items() if not k.startswith('_')}
        res['C'][t] = pseudo_label(D, tr, te, lf)
    res['timing']['ref_I3_A5_C'] = time.time() - t0
    rc.log(logf, f'{scheme} f{fold}: reference/I3/A5/C done {time.time()-t0:.0f}s')
    # A4 multi-trait GBLUP
    lf_all = {c: rc.label_fn(dict(D, Y=D['Yall'], targets=list(D['Yall'].columns)), c, 'L1') for c in D['Yall'].columns}
    for t in targets:
        cands = [c for c in D['Yall'].columns if c != t]
        res['A4'][t] = a4_fit(D, ts.levels, t, lf_all, cands)
    res['timing']['A4'] = time.time() - t0
    rc.log(logf, f'{scheme} f{fold}: A4 done {time.time()-t0:.0f}s')
    # I1 / I2 training subsets (labels refitted on each subset's own rows; scored on the reference test labels)
    for name, a in arms.items():
        rows = np.array(a['rows'])
        inner_a = [(np.array(x), np.array(y)) for x, y in a['inner']]
        tsa = TrainingSet(D, rows, inner_a, te)
        res['arms'][name] = {}
        for t in targets:
            mo = models_for(D, tsa, rc.label_fn(D, t, 'L1'))
            res['arms'][name][t] = {k: dict(pred=v['pred'], info=v['info']) for k, v in mo.items() if k in ('T', 'G', 'GT')}
        del tsa
    res['timing']['total'] = time.time() - t0
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'wb') as fh:
        pickle.dump(res, fh, protocol=4)
    os.replace(tmp, path)
    rc.log(logf, f'{scheme} f{fold}: saved {path.name} total {time.time()-t0:.0f}s')


if __name__ == '__main__':
    from threadpoolctl import threadpool_limits
    ds, scheme, folds = sys.argv[1], sys.argv[2], sys.argv[3]
    synth = '--synthetic' in sys.argv
    nthr = int(os.environ.get('R17_THREADS', '1'))
    with threadpool_limits(nthr):
        for f in [int(x) for x in folds.split(',')]:
            run(ds, scheme, f, synthetic=synth)
