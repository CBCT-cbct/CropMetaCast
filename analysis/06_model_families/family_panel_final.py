"""family_panel_final.py -- recompute every SD1 model-panel table (S2a panel rows, S9a, S9b, S9c, S9d, S9f,
S9g counts, S8c gain_flexible, S10 panel rows) from pooled out-of-fold predictions.

Prediction source per (unit, family): 'old' = stored predictions from an earlier analysis (out_krrfix / out_v2),
'new' = 2026-11-25 rerun (stackfix_20261125). Usage:
    python family_panel_final.py <exports_dir> <out_dir> <mode>
mode 'stored'  : every family from the stored predictions (validation against SD1)
mode 'final'   : ENET and STACK from the rerun in the 5 units whose stored ENET cannot be reproduced
                 (Rice210 G/T/GT, IPK_canola G/T); STACK from the rerun in the other 4 rerun units;
                 everything else stored (all other stored components reproduce in the rerun).
Statistics are those of the code that produced SD1:
  S9a: per-target r (pearson_nan) and R2 on the pooled OOF vector; median per-target difference from
       LIN with 2,000 bootstrap resamples of metabolites (seed 20261118); class = 95% interval excludes 0.
  S9b/S2a: medians / quartiles / shares over targets.
  S9c: optimism = median over (outer fold, target) of [1 - inner_mse / var(y_train)] - outer-fold R2.
  S9d: median R2 difference from LIN; fraction of targets where the family has the highest R2 of the
       six single families; admitted if median >= 0.005 or fraction >= 0.20 (8 rice/canola units).
       Also the r version (same rule on r).
  S9f: STACK - LIN in R2 with the paired line bootstrap (B = 2000, seed 20261130); STACK minus best
       single family (outer oracle) and minus the family with the lowest inner MSE per fold and target.
"""
import os, sys, json
import numpy as np
import pandas as pd

EXP, OUT, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
UNITS = [('CUBIC_leaf', 'G'), ('CUBIC_leaf', 'T'), ('CUBIC_leaf', 'GT'), ('Rice210', 'G'), ('Rice210', 'T'),
         ('Rice210', 'GT'), ('HZAU_leaf', 'G'), ('HZAU_grain', 'G'), ('IPK_canola', 'G'), ('IPK_canola', 'T'),
         ('IPK_canola', 'GT')]
FAM6 = ['LIN', 'ENET', 'RF', 'GBM', 'KRR', 'MLP']
FAMS = FAM6 + ['STACK']
ENET_UNITS = {('Rice210', 'G'), ('Rice210', 'T'), ('Rice210', 'GT'), ('IPK_canola', 'G'), ('IPK_canola', 'T')}
RICE_CANOLA = [u for u in UNITS if u[0] != 'CUBIC_leaf']


def source(u, fam, z):
    if MODE == 'stored':
        return 'old'
    if fam == 'STACK' and 'new_STACK' in z.files:
        return 'new'
    if fam == 'ENET' and u in ENET_UNITS:
        return 'new'
    return 'old'


def pearson_nan(Y, P):
    n = Y.shape[0]; r = np.zeros(n); r2 = np.full(n, np.nan)
    for i in range(n):
        m = np.isfinite(Y[i]) & np.isfinite(P[i])
        if m.sum() < 3: continue
        y = Y[i, m]; p = P[i, m]; ys = y.std()
        if ys <= 0: continue
        yc = y - y.mean(); pc = p - p.mean(); syy = yc @ yc
        r[i] = 0.0 if np.ptp(p) <= 1e-9 * max(1.0, ys) else (yc @ pc) / np.sqrt(syy * (pc @ pc))
        r2[i] = 1 - ((y - p) ** 2).sum() / syy
    return r, r2


def boot_med_diff(d, B=2000, seed=20261118):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    rg = np.random.default_rng(seed)
    meds = np.median(d[rg.integers(0, len(d), (B, len(d)))], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return float(np.median(d)), float(lo), float(hi)


def cls(lo, hi):
    return 'linear_better' if hi < 0 else ('nonlinear_better' if lo > 0 else 'no_clear')


def r2_score(yt, yp):
    m = np.isfinite(yt) & np.isfinite(yp)
    if m.sum() < 3: return np.nan
    yt, yp = yt[m], yp[m]; ss = np.sum((yt - yt.mean()) ** 2)
    if ss < 1e-12: return np.nan
    return float(1 - np.sum((yt - yp) ** 2) / ss)


def agg_boot(Y, P, PL, B=2000, seed=20261130):
    rng = np.random.default_rng(seed); n, T = Y.shape
    point = np.nanmedian([r2_score(Y[:, t], P[:, t]) - r2_score(Y[:, t], PL[:, t]) for t in range(T)])
    boots = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        boots[b] = np.nanmedian([r2_score(Y[idx, t], P[idx, t]) - r2_score(Y[idx, t], PL[idx, t]) for t in range(T)])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


S9a, S2a, S9b, S9c, S9d, S9f, SRC, PT = [], [], [], [], [], [], [], []
for u in UNITS:
    ds, lay = u; un = f'{ds}_{lay}'
    z = np.load(os.path.join(EXP, f'{ds}_{lay}.npz'))
    Y = z['Y']; fo = z['fold_of']; T = Y.shape[1]
    P, MSE = {}, {}
    for f in FAMS:
        s = source(u, f, z); SRC.append(dict(unit=un, family=f, source=s))
        P[f] = z[f'{s}_{f}']
        if f != 'STACK':
            MSE[f] = z[f'{s}_mse_{f}']
    r, R2 = {}, {}
    for f in FAMS:
        r[f], R2[f] = pearson_nan(Y.T, P[f].T)
        for t in range(T):
            PT.append(dict(unit=un, family=f, target_idx=t, r=r[f][t], R2=R2[f][t]))
    for f in FAMS[1:]:
        mk = np.isfinite(R2[f]) & np.isfinite(R2['LIN'])
        a = boot_med_diff(R2[f][mk] - R2['LIN'][mk]); b = boot_med_diff(r[f][mk] - r['LIN'][mk])
        S9a.append(dict(dataset=ds, layer=lay, family=f, n=int(mk.sum()), dR2=a[0], dR2_lo=a[1], dR2_hi=a[2],
                        dr=b[0], dr_lo=b[1], dr_hi=b[2], medR2_fam=np.nanmedian(R2[f]), medR2_LIN=np.nanmedian(R2['LIN']),
                        medr_fam=np.median(r[f]), medr_LIN=np.median(r['LIN']), cls_R2=cls(a[1], a[2]), cls_r=cls(b[1], b[2])))
    for f in FAMS:
        S2a.append(dict(dataset=ds, layer=lay, model=f, n_targets=T, median_r=np.median(r[f]), r_q25=np.percentile(r[f], 25),
                        r_q75=np.percentile(r[f], 75), share_r_ge_0_3=np.mean(r[f] >= 0.3), share_r_ge_0_5=np.mean(r[f] >= 0.5),
                        median_R2=np.nanmedian(R2[f])))
    # outer R2 via family_panel_lib.r2_score on the pooled vector (S9b, S9d, S9f use this)
    R2p = {f: np.array([r2_score(Y[:, t], P[f][:, t]) for t in range(T)]) for f in FAMS}
    S9b.append(dict(unit=un, **{f: float(np.nanmedian(R2p[f])) for f in FAMS},
                    frac_best_beats_lin=float(np.nanmean((np.nanmax(np.vstack([R2p[f] for f in ['ENET', 'RF', 'GBM', 'KRR', 'MLP']]), axis=0) - R2p['LIN']) >= 0.02))))
    # S9c optimism
    for f in FAM6:
        vals = []
        for k in range(5):
            tr = fo != k; te = fo == k
            for t in range(T):
                v = np.nanvar(Y[tr, t]); mse = MSE[f][k, t]
                if not (np.isfinite(v) and v > 1e-12 and np.isfinite(mse)): continue
                o = r2_score(Y[te, t], P[f][te, t])
                if np.isfinite(o): vals.append((1 - mse / v) - o)
        S9c.append(dict(unit=un, family=f, optimism_R2=float(np.median(vals)), median_R2=float(np.nanmedian(R2p[f]))))
    # S9d admission (R2 and r versions)
    if u in RICE_CANOLA:
        best = np.array([max(FAM6, key=lambda f: R2p[f][t] if np.isfinite(R2p[f][t]) else -np.inf) for t in range(T)])
        bestr = np.array([max(FAM6, key=lambda f: r[f][t]) for t in range(T)])
        for f in ['ENET', 'RF', 'GBM', 'KRR', 'MLP']:
            md = float(np.nanmedian(R2p[f] - R2p['LIN'])); fb = float(np.mean(best == f))
            mdr = float(np.median(r[f] - r['LIN'])); fbr = float(np.mean(bestr == f))
            S9d.append(dict(unit=un, family=f, median_delta=md, frac_best_of_6=fb, admitted=(md >= 0.005) or (fb >= 0.20),
                            median_delta_r=mdr, frac_best_of_6_r=fbr, admitted_r=(mdr >= 0.005) or (fbr >= 0.20)))
    # S9f
    p_, lo_, hi_ = agg_boot(Y, P['STACK'], P['LIN'])
    oracle = np.nanmax(np.vstack([R2p[f] for f in FAM6]), axis=0)
    comp = np.full_like(Y, np.nan, dtype=float)
    for k in range(5):
        rows = np.flatnonzero(fo == k)
        for t in range(T):
            j = int(np.nanargmin([MSE[f][k, t] for f in FAM6])); comp[rows, t] = P[FAM6[j]][rows, t]
    comp_r2 = np.array([r2_score(Y[:, t], comp[:, t]) for t in range(T)])
    rc, _ = pearson_nan(Y.T, comp.T)
    S9f.append(dict(unit=un, stack_vs_LIN_median=p_, stack_vs_LIN_ci_lo=lo_, stack_vs_LIN_ci_hi=hi_,
                    stack_vs_best_oracle_median=float(np.nanmedian(R2p['STACK'] - oracle)),
                    stack_vs_best_inner_score_median=float(np.nanmedian(R2p['STACK'] - comp_r2)),
                    stack_vs_inner_r_median=float(np.median(r['STACK'] - rc)),
                    line_boot_cls=cls(lo_, hi_)))
for name, rows in [('S9a', S9a), ('S2a', S2a), ('S9b', S9b), ('S9c', S9c), ('S9d', S9d), ('S9f', S9f), ('sources', SRC),
                   ('per_target', PT)]:
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'{name}_{MODE}.csv'), index=False)
print('done', MODE)
