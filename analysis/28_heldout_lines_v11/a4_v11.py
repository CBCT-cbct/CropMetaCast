"""a4_v11.py -- rice flag-leaf panel (amendment A4): the G-only production candidates (LIN-G, ENET, KRR) under the 2:2:6 design and
the final production-procedure refit, re-run with the grids of the final rice G-only production configuration (HZAU v1.2b:
REML log10 delta in [-3.1, 3.1]; ENET 6 + 2 lower alphas; KRR gamma multiplier 2^[-7, 7], alpha 10^[-8, 4]) -- or, with
A4_GRID=v1.0, with the original grids (gate: must reproduce the stored A4 units and tables exactly).
The A4 code (a4_models.py, r33_lib.py, r37s2.py) is imported read-only from /r37/stage2; only the grid constants are replaced.
Outputs: /work/out/a4_v11/<grid>/ (units, r37_A4_dev_models.csv, r37_A4_blind_predictions.csv, r37_A4_flagleaf_blind.csv,
r37_A4_estimands_rows.csv). No file under /r37 is written.
Commands: models NPROC | gate | evaluate | evalgate
  evaluate: reads the blind values and writes r37_A4_flagleaf_blind.csv and r37_A4_estimands_rows.csv to OUT, with the code of
            /r37/stage2/a4/a4_run.py cmd_evaluate (step-1 table E_D/A0/A1 unchanged, from /r37/stage2/out/a4); evalgate: with A4_GRID=v1.0,
            both tables must equal the stored ones.
"""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, json, math, pickle, time, hashlib, glob
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, '/r37/stage2')
sys.path.insert(0, '/r37/stage2/a4')
import r37s2 as D          # noqa: E402
import r33_lib as L        # noqa: E402
import a4_models as M      # noqa: E402

A4 = Path('/r37/stage2/a4')
OA4 = Path('/r37/stage2/out/a4')
GRID = os.environ.get('A4_GRID', 'v1.2b')
OUT = Path('/work/out/a4_v11') / GRID
TRAITS = ('WW', 'WL', 'DELTA')
POPNAME = {'WW': 'Flagleaf_WW', 'WL': 'Flagleaf_WL', 'DELTA': 'Flagleaf_WLminusWW'}


def apply_grid():
    if GRID == 'v1.0':
        return
    assert GRID == 'v1.2b'
    L.KRR_GAMMA_MULT = tuple(float(2.0 ** k) for k in range(-7, 8))
    L.KRR_ALPHA_GRID = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4)
    g = np.round(np.concatenate([[-3.1, -3.05], np.round(np.linspace(-3.0, 3.0, 121), 10), [3.05, 3.1]]), 10)
    L.REML_LOG_DELTA_GRID = g
    L.REMLEigen.__init__.__defaults__ = (g,)
    orig = L._enet_alpha_grid

    def ext(Xa_std, yobs, l1_ratio=L.ENET_L1_RATIO, n_alpha=L.ENET_N_ALPHA, min_ratio=L.ENET_ALPHA_MIN_RATIO):
        grid = orig(Xa_std, yobs, l1_ratio, n_alpha, min_ratio)
        step = grid[-1] / grid[-2]
        return np.concatenate([grid, grid[-1] * step ** np.arange(1, 3)])
    L._enet_alpha_grid = ext

    def enet_fit_ext(feature_of, y, levels, l1_ratio=L.ENET_L1_RATIO, n_alpha=L.ENET_N_ALPHA):
        """r33_lib.enet_fit with the loss vector and the no-inner-fold fallback sized by the extended grid (as in the rice
        production code, rice_production_lib.enet_fit_multi: loss over len(grid) points, fallback index len(grid) // 2)."""
        y = np.asarray(y, float)
        outer_train, outer_test = levels[-1]
        Xa_full, Xb_full = feature_of(outer_train, outer_test)
        ma_full = np.isfinite(y[outer_train])
        grid = L._enet_alpha_grid(Xa_full[ma_full], y[outer_train][ma_full], l1_ratio, n_alpha)
        items, loss, count = [], np.zeros(len(grid)), 0
        for a, b in levels[:-1]:
            ya, yb = y[a], y[b]
            ma, mb = np.isfinite(ya), np.isfinite(yb)
            if ma.sum() < 3 or not mb.any():
                continue
            Xa, Xb = feature_of(a, b)
            models = L._enet_path_fit(Xa[ma], ya[ma], grid, l1_ratio)
            preds = np.vstack([m.predict(Xb) for m in models])
            loss += np.sum((preds[:, mb] - yb[mb][None, :]) ** 2, axis=1)
            count += int(mb.sum())
            items.append((preds, a, b))
        j = int(np.argmin(loss)) if count > 0 else len(grid) // 2
        best_alpha = float(grid[j])
        pos = {int(r): i for i, r in enumerate(outer_train)}
        oof = np.full(len(outer_train), np.nan)
        for preds, a, b in items:
            oof[[pos[int(r)] for r in b]] = preds[j]
        final_models = L._enet_path_fit(Xa_full[ma_full], y[outer_train][ma_full], grid, l1_ratio)
        pred_test = final_models[j].predict(Xb_full)
        return dict(pred=pred_test, oof=oof, inner_mse=float(loss[j] / count) if count else np.nan,
                    alpha=best_alpha, l1_ratio=l1_ratio, final_model=final_models[j], family="ENET")
    L.enet_fit = enet_fit_ext


apply_grid()


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def sets():
    sp = pd.read_csv(A4 / 'r37_A4_split.csv', dtype={'irgc': str})
    return sp.irgc.tolist(), np.flatnonzero(sp.set == 'development'), np.flatnonzero(sp.set == 'blind')


def load_G(dev):
    g = np.load(A4 / 'data' / 'a4_geno_int8.npy')
    G = np.where(g < 0, np.nan, g).astype(np.float32)
    Gd = G[dev]
    ok = np.isfinite(Gd)
    p = np.where(ok, Gd, 0).sum(0) / np.maximum(ok.sum(0), 1) / 2
    idx = np.flatnonzero((ok.mean(0) >= D.CALL_MIN) & (np.minimum(p, 1 - p) >= D.MAF_MIN))
    idx = idx[D.every_k(len(idx))]
    return G[:, idx]


def unit(args):
    tr, cols, ui = args
    dest = OUT / 'units' / f'{tr}_{ui:03d}.pkl'
    if dest.exists():
        return ui, 'cached'
    ids, dev, blind = sets()
    G = load_G(dev)
    K = M.grm_dev_freq(G, dev)
    Yd = np.asarray(np.load(A4 / 'data' / 'a4_dev_Y.npz', allow_pickle=True)[tr], float)
    ys = []
    for col in cols:
        y = np.full(len(ids), np.nan)
        y[dev] = Yd[:, col]
        ys.append(y)
    n = len(ids)
    res = [dict(col=col, internal={c: np.full((2, n), np.nan) for c in M.CANDS}, internal_sel=np.full((2, n), np.nan),
                sel_cands=[], val_mse=[], hp=[]) for col in cols]
    t0 = time.time()
    for rep in range(2):
        for fi, (trn, va, te) in enumerate(M.folds_226(dev, rep)):
            fc = M.FoldCache(G, trn, va, te)
            for r, y in zip(res, ys):
                fits = M.cand_fits(y, fc, K)
                best, rec = M.select_226(y, fc, fits)
                for cnd in M.CANDS:
                    r['internal'][cnd][rep, te] = rec[cnd]['test_pred']
                r['internal_sel'][rep, te] = rec[best]['test_pred']
                r['sel_cands'].append(best)
                r['val_mse'].append({cnd: rec[cnd]['val_mse'] for cnd in M.CANDS})
                r['hp'].append({cnd: rec[cnd]['hp'] for cnd in M.CANDS})
            del fc
    for r, y in zip(res, ys):
        sel, fin = M.final_fit(y, dev, blind, G, K)
        r['final_sel'] = sel
        r['final_pred'] = {cnd: np.asarray(fin[cnd]['pred'], float) for cnd in fin}
        r['final_inner_mse'] = {cnd: float(fin[cnd]['inner_mse']) for cnd in fin}
        r['final_hp'] = {cnd: {k: v for k, v in fin[cnd].items() if k in ('alpha', 'gamma_mult', 'frac')} for cnd in fin}
    (OUT / 'units').mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.tmp')
    pickle.dump(res, open(tmp, 'wb'))
    tmp.replace(dest)
    return ui, round(time.time() - t0, 1)


def cmd_models(nproc):
    S1 = pd.read_csv(OA4 / 'r37_A4_step1_predictions.csv')
    jobs = []
    for tr in TRAITS:
        cols = S1[S1.trait == tr].source_column.astype(int).tolist()
        for ui, ch in enumerate(np.array_split(np.arange(len(cols)), max(1, math.ceil(len(cols) / 4)))):
            jobs.append((tr, [cols[i] for i in ch], ui))
    t0 = time.time()
    with mp.get_context('fork').Pool(nproc) as pool:
        for k, (ui, t) in enumerate(pool.imap_unordered(unit, jobs, chunksize=1)):
            if k % 10 == 0:
                print(json.dumps(dict(grid=GRID, done=k + 1, total=len(jobs), wall=round(time.time() - t0))), flush=True)
    ids, dev, blind = sets()
    dev_rows, bl_rows = [], []
    for tr in TRAITS:
        cols = S1[S1.trait == tr].source_column.astype(int).tolist()
        res = []
        for ui in range(len(set(j[2] for j in jobs if j[0] == tr))):
            res += pickle.load(open(OUT / 'units' / f'{tr}_{ui:03d}.pkl', 'rb'))
        assert [r['col'] for r in res] == cols
        Yd = np.asarray(np.load(A4 / 'data' / 'a4_dev_Y.npz', allow_pickle=True)[tr], float)
        for r, (_, s) in zip(res, S1[S1.trait == tr].iterrows()):
            y = np.full(len(ids), np.nan)
            y[dev] = Yd[:, r['col']]
            obs = np.isfinite(y)
            r2s = [M.pooled_r2(y[dev], r['internal_sel'][k, dev]) for k in range(2)]
            r2g = [M.pooled_r2(y[dev], r['internal']['LIN-G'][k, dev]) for k in range(2)]
            r2c = {c: float(np.nanmean([M.pooled_r2(y[dev], r['internal'][c][k, dev]) for k in range(2)])) for c in M.CANDS}
            absres = np.abs(y[dev][None, :] - r['internal_sel'][:, dev]).ravel()
            q = M.conformal_q(absres, 0.90)
            fc = pd.Series(r['sel_cands']).value_counts(normalize=True)
            dev_rows.append(dict(trait=tr, compound=s.compound, source_column=r['col'], N=int(obs[dev].sum()),
                                 internal_R2_selected=float(np.nanmean(r2s)), internal_R2_LING=float(np.nanmean(r2g)),
                                 internal_R2_ENET=r2c['ENET'], internal_R2_KRR=r2c['KRR'],
                                 frac_fold_sel_LING=float(fc.get('LIN-G', 0)), frac_fold_sel_ENET=float(fc.get('ENET', 0)),
                                 frac_fold_sel_KRR=float(fc.get('KRR', 0)), final_candidate=r['final_sel'],
                                 final_inner_mse_LING=r['final_inner_mse']['LIN-G'], final_inner_mse_ENET=r['final_inner_mse']['ENET'],
                                 final_inner_mse_KRR=r['final_inner_mse']['KRR'], conformal_q90=q, n_resid=int(np.isfinite(absres).sum())))
            ps = r['final_pred'][r['final_sel']]
            for i, b in enumerate(blind):
                bl_rows.append(dict(trait=tr, compound=s.compound, source_column=r['col'], irgc=ids[b], pred=float(ps[i]),
                                    lo90=float(ps[i] - q), hi90=float(ps[i] + q), pred_LING=float(r['final_pred']['LIN-G'][i]),
                                    final_candidate=r['final_sel']))
    pd.DataFrame(dev_rows).to_csv(OUT / 'r37_A4_dev_models.csv', index=False, lineterminator='\n', float_format='%.12g')
    pd.DataFrame(bl_rows).to_csv(OUT / 'r37_A4_blind_predictions.csv', index=False, lineterminator='\n', float_format='%.12g')
    json.dump(dict(grid=GRID, sha256_dev_models=sha(OUT / 'r37_A4_dev_models.csv'), sha256_blind_predictions=sha(OUT / 'r37_A4_blind_predictions.csv'),
                   wall=round(time.time() - t0)), open(OUT / 'models_summary.json', 'w'), indent=1)
    print('models done', GRID, flush=True)


def cmd_gate():
    """v1.0 run against the stored A4 tables: identical values expected."""
    res = {}
    for f in ('r37_A4_dev_models.csv', 'r37_A4_blind_predictions.csv'):
        a = pd.read_csv(OUT / f)
        b = pd.read_csv(OA4 / f)
        same_cols = list(a.columns) == list(b.columns) and a.shape == b.shape
        num = [c for c in a.columns if a[c].dtype.kind == 'f']
        maxd = float(np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)))) if same_cols else np.inf
        nonnum = [c for c in a.columns if c not in num]
        same_text = bool((a[nonnum].astype(str) == b[nonnum].astype(str)).all().all()) if same_cols else False
        res[f] = dict(same_shape_and_columns=same_cols, max_abs_numeric_diff=maxd, same_non_numeric=same_text)
    print(json.dumps(res))
    json.dump(res, open(OUT / 'gate.json', 'w'), indent=1)


def _r2(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 10:
        return np.nan
    yy = y[m]
    sst = np.sum((yy - yy.mean()) ** 2)
    return float(1 - np.sum((yy - p[m]) ** 2) / sst) if sst > 1e-12 else np.nan


def cmd_evaluate():
    """a4_run.cmd_evaluate with OUT for the model tables (D.load_frozen and D.log not called: no frozen rule enters the evaluation)."""
    ms = json.load(open(OUT / 'models_summary.json'))
    assert sha(OUT / 'r37_A4_blind_predictions.csv') == ms['sha256_blind_predictions'], 'blind predictions changed after hashing'
    S1 = pd.read_csv(OA4 / 'r37_A4_step1_predictions.csv')
    DM = pd.read_csv(OUT / 'r37_A4_dev_models.csv')
    BP = pd.read_csv(OUT / 'r37_A4_blind_predictions.csv', dtype={'irgc': str})
    ids, dev, blind = sets()
    zb = np.load(str(A4 / 'data' / 'a4_blind_Y.npz'), allow_pickle=True)
    assert [str(i) for i in zb['ids']] == [ids[i] for i in blind]
    rows = []
    for tr in TRAITS:
        Yb = np.asarray(zb[tr], float)
        for _, s in S1[S1.trait == tr].iterrows():
            d = DM[(DM.trait == tr) & (DM.source_column == s.source_column)].iloc[0]
            b = BP[(BP.trait == tr) & (BP.source_column == s.source_column)]
            assert b.irgc.tolist() == [ids[i] for i in blind]
            y = Yb[:, int(s.source_column)]
            p, lo, hi, pg = (b[k].to_numpy(float) for k in ('pred', 'lo90', 'hi90', 'pred_LING'))
            m = np.isfinite(y)
            cov = float(np.mean((y[m] >= lo[m]) & (y[m] <= hi[m]))) if m.sum() >= 10 else np.nan
            rows.append(dict(trait=tr, population=POPNAME[tr], compound=s.compound, source_column=int(s.source_column), class3=s.class3,
                             N_dev=int(s.N), h2=s.h2, M_e=s.M_e, E_D=s.E_D, pred_A0=s.pred_A0, pred_A1=s.pred_A1,
                             internal_R2_selected=d.internal_R2_selected, internal_R2_LING=d.internal_R2_LING,
                             final_candidate=d.final_candidate, conformal_q90=d.conformal_q90,
                             n_blind_obs=int(m.sum()), blind_R2=_r2(y, p), blind_R2_LING=_r2(y, pg),
                             blind_cover90=cov, blind_halfwidth_over_sd=float(d.conformal_q90 / np.nanstd(y[m])) if m.sum() >= 10 else np.nan))
    V = pd.DataFrame(rows)
    V.to_csv(OUT / 'r37_A4_flagleaf_blind.csv', index=False, lineterminator='\n', float_format='%.12g')
    est = []

    def add(pop, estimand, rule, stat, n, value, lohi=(np.nan, np.nan), note=''):
        est.append(dict(population=pop, estimand=estimand, rule=rule, statistic=stat, n=int(n), estimate=float(value),
                        ci_lo=float(lohi[0]), ci_hi=float(lohi[1]), note=note))

    def bootstat(fn, n, key):
        rng = np.random.default_rng([D.SEED, key])
        return np.array([fn(rng.integers(0, n, n)) for _ in range(D.NBOOT)])

    from scipy import stats
    for k, tr in enumerate(TRAITS):
        pop = POPNAME[tr]
        dall = V[V.trait == tr]
        d = dall[np.isfinite(dall.E_D) & np.isfinite(dall.blind_R2)].reset_index(drop=True)
        n = len(d)
        add(pop, 'summary', '', 'n_metabolites_after_QC', len(dall), len(dall))
        add(pop, 'summary', '', 'n_metabolites_with_blind_R2', n, n)
        for stat, val in (('M_e', d.M_e.iloc[0]), ('median_h2', d.h2.median()), ('median_E_D', d.E_D.median()),
                          ('median_internal_R2_selected', d.internal_R2_selected.median()), ('median_blind_R2', d.blind_R2.median()),
                          ('median_N_dev', d.N_dev.median()), ('median_blind_n_obs', d.n_blind_obs.median())):
            add(pop, 'summary', '', stat, n, val)
        for tgt, col, note0 in (('', 'blind_R2', ''), ('LING', 'blind_R2_LING', 'secondary: blind R2 of LIN-G alone (the target definition of the frozen rules)')):
            dd = d[np.isfinite(d[col])].reset_index(drop=True)
            o, p0, p1 = dd[col].to_numpy(float), dd.pred_A0.to_numpy(float), dd.pred_A1.to_numpy(float)
            key = 12000 + 100 * k + (50 if tgt else 0)
            bt = D.boot(o, {'A0': p0, 'A1': p1}, key)
            e0, e1 = D.met(o, p0), D.met(o, p1)
            lab = ('V1' if not tgt else 'V1_LING')
            add(pop, lab, 'E_D', 'spearman_rho(E_D, blind R2)', len(dd), e0[0], D.ci(bt['A0'][:, 0]), note0)
            for rule, e, bb in (('A1', e1, bt['A1']), ('A0', e0, bt['A0'])):
                lab2 = 'V2' if not tgt else 'V2_LING'
                add(pop, lab2, rule, 'calibration_slope(obs on pred)', len(dd), e[1], D.ci(bb[:, 1]), note0)
                add(pop, lab2, rule, 'median_absolute_error', len(dd), e[2], D.ci(bb[:, 2]), note0)
                add(pop, lab2, rule, 'median_bias(pred - obs)', len(dd), e[3], D.ci(bb[:, 3]), note0)
            dd_, bd = e1 - e0, bt['A1'] - bt['A0']
            lab3 = 'secondary_A1_vs_A0' if not tgt else 'secondary_A1_vs_A0_LING'
            add(pop, lab3, 'A1-A0', 'slope_difference', len(dd), dd_[1], D.ci(bd[:, 1]), note0)
            add(pop, lab3, 'A1-A0', 'mae_difference', len(dd), dd_[2], D.ci(bd[:, 2]), note0)
        ir, br = d.internal_R2_selected.to_numpy(float), d.blind_R2.to_numpy(float)
        rho = lambda i: stats.spearmanr(ir[i], br[i])[0]
        bt = bootstat(rho, n, 12000 + 100 * k + 20)
        add(pop, 'T1_transfer', 'internal->blind', 'spearman_rho(internal R2, blind R2)', n, rho(np.arange(n)), D.ci(bt))
        dif = br - ir
        bt = bootstat(lambda i: np.median(dif[i]), n, 12000 + 100 * k + 21)
        add(pop, 'T1_transfer', 'internal->blind', 'median(blind R2 - internal R2)', n, np.median(dif), D.ci(bt))
        bt = bootstat(lambda i: np.median(np.abs(dif[i])), n, 12000 + 100 * k + 22)
        add(pop, 'T1_transfer', 'internal->blind', 'median_absolute_difference', n, np.median(np.abs(dif)), D.ci(bt))
        dc = d[np.isfinite(d.blind_cover90)].reset_index(drop=True)
        cv, nobs = dc.blind_cover90.to_numpy(float), dc.n_blind_obs.to_numpy(float)
        bt = bootstat(lambda i: np.sum(cv[i] * nobs[i]) / np.sum(nobs[i]), len(dc), 12000 + 100 * k + 30)
        add(pop, 'C1_coverage90', 'conformal', 'pooled_coverage_over_metabolites_x_lines', len(dc), np.sum(cv * nobs) / np.sum(nobs), D.ci(bt))
        bt = bootstat(lambda i: np.median(cv[i]), len(dc), 12000 + 100 * k + 31)
        add(pop, 'C1_coverage90', 'conformal', 'median_per_metabolite_coverage', len(dc), np.median(cv), D.ci(bt))
        add(pop, 'C1_coverage90', 'conformal', 'fraction_metabolites_coverage_ge_0.80', len(dc), float(np.mean(cv >= 0.80)))
        for ci_, cl in enumerate(('primary', 'secondary', 'unannotated')):
            x = d[d.class3 == cl]
            if len(x):
                add(pop, 'by_class', cl, 'median_blind_R2', len(x), x.blind_R2.median(), note='descriptive')
                add(pop, 'by_class', cl, 'median_E_D', len(x), x.E_D.median(), note='descriptive')
    pd.DataFrame(est).to_csv(OUT / 'r37_A4_estimands_rows.csv', index=False, lineterminator='\n', float_format='%.12g')
    print(json.dumps(dict(grid=GRID, evaluate='done', n_rows=len(est))), flush=True)


def cmd_evalgate():
    assert GRID == 'v1.0'
    res = {}
    for f in ('r37_A4_flagleaf_blind.csv', 'r37_A4_estimands_rows.csv'):
        a, b = pd.read_csv(OUT / f), pd.read_csv(OA4 / f)
        same = list(a.columns) == list(b.columns) and a.shape == b.shape
        num = [c for c in a.columns if a[c].dtype.kind == 'f']
        maxd = float(np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)))) if same else np.inf
        nonnum = [c for c in a.columns if c not in num]
        same_text = bool((a[nonnum].astype(str) == b[nonnum].astype(str)).all().all()) if same else False
        res[f] = dict(same_shape_and_columns=same, max_abs_numeric_diff=maxd, same_non_numeric=same_text)
    print(json.dumps(res))
    json.dump(res, open(OUT / 'evalgate.json', 'w'), indent=1)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'models':
        cmd_models(int(sys.argv[2]))
    elif cmd == 'gate':
        cmd_gate()
    elif cmd == 'evaluate':
        cmd_evaluate()
    elif cmd == 'evalgate':
        cmd_evalgate()
    else:
        raise ValueError(cmd)
