"""Amendment A4: rice flag-leaf panel (271 indica accessions, WW and WL), 100-line blind test of the fixed rules.
Imports the fixed stage-2 driver validation_populations.py and the fixed feature code expectation_features.py unchanged. Subcommands (inside lane_exec expectation;
/work = node003_lane/tasks/expectation; A4 dir = /work/stage2/a4):
  step1            development lines only: genotype QC, metabolite QC, h2 (REML), M_e, E_D, A0, A1 -> out/a4/expectation_A4_step1_predictions.csv
  models NP        development lines only: 2:2:6 CV of LIN-G / ENET / KRR (selection on validation folds), internal-test R2, conformal q;
                   final refit on all 171 development lines, predictions + 90 % intervals for the 100 blind lines (no blind value read)
  evaluate         reads the blind values (a4_blind_Y.npz); R2, coverage, estimands
"""
import hashlib, json, math, multiprocessing as mp, os, pickle, sys, time, traceback
from pathlib import Path
sys.path.insert(0, '/work/stage2')
sys.path.insert(0, '/work/stage2/a4')
import numpy as np
import pandas as pd
import validation_populations as D

A4 = D.S2 / 'a4'
OA4 = D.OUT / 'a4'
TRAITS = ('WW', 'WL', 'DELTA')
POPNAME = {'WW': 'Flagleaf_WW', 'WL': 'Flagleaf_WL', 'DELTA': 'Flagleaf_WLminusWW'}
NOTE = D.FRZ / 'POSTFREEZE_A4_flagleaf.txt'
SEED = 20261118


def sets():
    sp = pd.read_csv(A4 / 'expectation_A4_split.csv', dtype={'irgc': str})
    return sp.irgc.tolist(), np.flatnonzero(sp.set == 'development'), np.flatnonzero(sp.set == 'blind')


def sha(p):
    return D.sha(p)


def load_G(dev):
    g = np.load(A4 / 'data' / 'a4_geno_int8.npy')
    G = np.where(g < 0, np.nan, g).astype(np.float32)
    Gd = G[dev]
    ok = np.isfinite(Gd)
    p = np.where(ok, Gd, 0).sum(0) / np.maximum(ok.sum(0), 1) / 2
    idx = np.flatnonzero((ok.mean(0) >= D.CALL_MIN) & (np.minimum(p, 1 - p) >= D.MAF_MIN))
    npass = len(idx)
    idx = idx[D.every_k(npass)]
    chk, q = D.qc_thin(Gd)
    assert chk.shape == (len(dev), len(idx)) and np.array_equal(chk, Gd[:, idx], equal_nan=True)
    return G[:, idx], dict(snps_in=int(G.shape[1]), snps_pass_qc=int(npass), snps_used=int(len(idx)), qc_dev_lines=int(len(dev)))


def cmd_step1():
    D.load_frozen()
    assert NOTE.exists(), 'A4 note missing'
    frz = json.load(open(D.FRZ / 'expectation_frozen_rules.json'))
    a, c = frz['rule_A1']['a'], frz['rule_A1']['c']
    import expectation_features as F
    C, Mo = F.bind_runtime(str(D.W), None)
    ids, dev, blind = sets()
    G, gq = load_G(dev)
    z = np.load(A4 / 'data' / 'a4_dev_Y.npz', allow_pickle=True)
    assert [str(i) for i in z['ids']] == [ids[i] for i in dev]
    names = [str(n) for n in z['names']]
    rows = []
    for k, tr in enumerate(TRAITS):
        ds = f'A4_{tr}_dev'
        Y = np.asarray(z[tr], float)
        elig = F.prepare_population(C, ds, [ids[i] for i in dev], names, Y, G[dev], seed=SEED + k, boot_seed=SEED + 10 + k,
                                    extra=dict(expectation_population=POPNAME[tr], amendment='A4'))
        md = C.read(C.OUT / 'setup' / ds / 'metadata.json')
        keep = [int(j) for j in md['source_columns']]
        Dd = C.load(ds)
        h = F.reml_h2(C, Mo, Dd)
        me = F.m_e(Dd['K'])
        for j, (hh, col) in enumerate(zip(h, keep)):
            lab = D.safe_class(F, names[col])
            c3 = F.class3('atlas', lab)
            ed = float(F.expected_r2(hh['h2'], hh['N'], me['M_e']))
            rows.append(dict(trait=tr, population=POPNAME[tr], compound=names[col], source_column=col, N=hh['N'], h2=hh['h2'],
                             h2_at_grid_edge=hh['h2_at_grid_edge'], M_e=me['M_e'], E_D=ed, pred_A0=ed, pred_A1=a * ed + c,
                             class_label=lab, class3=c3))
        D.log('A4 step1', trait=tr, eligible=elig, M_e=me['M_e'], genotype_qc=gq)
    OA4.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OA4 / 'expectation_A4_step1_predictions.csv', index=False, lineterminator='\n', float_format='%.12g')
    D.jdump(dict(genotype_qc=gq, n_dev=int(len(dev)), n_blind=int(len(blind)), rule_A1=dict(a=a, c=c),
                 sha256_predictions=sha(OA4 / 'expectation_A4_step1_predictions.csv')), OA4 / 'step1_summary.json')
    D.log('A4 step1 done', n_rows=len(df), sha=sha(OA4 / 'expectation_A4_step1_predictions.csv'))


def unit(args):
    tr, cols, ui = args
    import flagleaf_models as M
    dest = OA4 / 'units' / f'{tr}_{ui:03d}.pkl'
    if dest.exists():
        return ui, 'cached'
    ids, dev, blind = sets()
    G, _ = load_G(dev)
    K = M.grm_dev_freq(G, dev)
    z = np.load(A4 / 'data' / 'a4_dev_Y.npz', allow_pickle=True)
    Yd = np.asarray(z[tr], float)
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
    (OA4 / 'units').mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.tmp')
    pickle.dump(res, open(tmp, 'wb'))
    tmp.replace(dest)
    return ui, round(time.time() - t0, 1)


def cmd_models(nproc):
    D.load_frozen()
    assert NOTE.exists() and (OA4 / 'step1_summary.json').exists()
    st = json.load(open(OA4 / 'step1_summary.json'))
    S1 = pd.read_csv(OA4 / 'expectation_A4_step1_predictions.csv')
    assert sha(OA4 / 'expectation_A4_step1_predictions.csv') == st['sha256_predictions'], 'step-1 predictions changed after hashing'
    jobs = []
    for tr in TRAITS:
        cols = S1[S1.trait == tr].source_column.astype(int).tolist()
        for ui, ch in enumerate(np.array_split(np.arange(len(cols)), max(1, math.ceil(len(cols) / 4)))):
            jobs.append((tr, [cols[i] for i in ch], ui))
    D.log('A4 models start', n_units=len(jobs), nproc=nproc)
    with mp.get_context('fork').Pool(nproc) as pool:
        for ui, t in pool.imap_unordered(unit, jobs, chunksize=1):
            D.log('unit done', ui=ui, secs=t)
    # compile
    import flagleaf_models as M
    ids, dev, blind = sets()
    dev_rows, bl_rows = [], []
    for tr in TRAITS:
        cols = S1[S1.trait == tr].source_column.astype(int).tolist()
        res = []
        for ui in range(len(set(j[2] for j in jobs if j[0] == tr))):
            res += pickle.load(open(OA4 / 'units' / f'{tr}_{ui:03d}.pkl', 'rb'))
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
    pd.DataFrame(dev_rows).to_csv(OA4 / 'expectation_A4_dev_models.csv', index=False, lineterminator='\n', float_format='%.12g')
    pd.DataFrame(bl_rows).to_csv(OA4 / 'expectation_A4_blind_predictions.csv', index=False, lineterminator='\n', float_format='%.12g')
    D.jdump(dict(sha256_dev_models=sha(OA4 / 'expectation_A4_dev_models.csv'), sha256_blind_predictions=sha(OA4 / 'expectation_A4_blind_predictions.csv'),
                 written_utc=D.now()), OA4 / 'models_summary.json')
    D.log('A4 models done', sha_blind=sha(OA4 / 'expectation_A4_blind_predictions.csv'))


def _r2(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 10:
        return np.nan
    yy = y[m]
    sst = np.sum((yy - yy.mean()) ** 2)
    return float(1 - np.sum((yy - p[m]) ** 2) / sst) if sst > 1e-12 else np.nan


def cmd_evaluate():
    frz = D.load_frozen()
    ms = json.load(open(OA4 / 'models_summary.json'))
    assert sha(OA4 / 'expectation_A4_blind_predictions.csv') == ms['sha256_blind_predictions'], 'blind predictions changed after hashing'
    S1 = pd.read_csv(OA4 / 'expectation_A4_step1_predictions.csv')
    DM = pd.read_csv(OA4 / 'expectation_A4_dev_models.csv')
    BP = pd.read_csv(OA4 / 'expectation_A4_blind_predictions.csv', dtype={'irgc': str})
    ids, dev, blind = sets()
    zb = np.load(os.environ.get('A4_BLIND_FILE', str(A4 / 'data' / 'a4_blind_Y.npz')), allow_pickle=True)   # A4_BLIND_FILE: dry run with dummy values only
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
    OA4.mkdir(parents=True, exist_ok=True)
    EO = Path(os.environ['A4_EVAL_OUT']) if 'A4_EVAL_OUT' in os.environ else OA4
    EO.mkdir(parents=True, exist_ok=True)
    V.to_csv(EO / 'expectation_A4_flagleaf_blind.csv', index=False, lineterminator='\n', float_format='%.12g')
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
        for tgt, col, note0 in (('', 'blind_R2', ''), ('LING', 'blind_R2_LING', 'secondary: blind R2 of LIN-G alone (the target definition of the fixed rules)')):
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
        # transfer of internal accuracy
        ir, br = d.internal_R2_selected.to_numpy(float), d.blind_R2.to_numpy(float)
        rho = lambda i: stats.spearmanr(ir[i], br[i])[0]
        bt = bootstat(rho, n, 12000 + 100 * k + 20)
        add(pop, 'T1_transfer', 'internal->blind', 'spearman_rho(internal R2, blind R2)', n, rho(np.arange(n)), D.ci(bt))
        dif = br - ir
        bt = bootstat(lambda i: np.median(dif[i]), n, 12000 + 100 * k + 21)
        add(pop, 'T1_transfer', 'internal->blind', 'median(blind R2 - internal R2)', n, np.median(dif), D.ci(bt))
        bt = bootstat(lambda i: np.median(np.abs(dif[i])), n, 12000 + 100 * k + 22)
        add(pop, 'T1_transfer', 'internal->blind', 'median_absolute_difference', n, np.median(np.abs(dif)), D.ci(bt))
        # coverage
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
    pd.DataFrame(est).to_csv(EO / 'expectation_A4_estimands_rows.csv', index=False, lineterminator='\n', float_format='%.12g')
    D.log('A4 evaluate done', n_rows=len(est))


if __name__ == '__main__':
    cmd = sys.argv[1]
    try:
        {'step1': cmd_step1, 'models': lambda: cmd_models(int(sys.argv[2])), 'evaluate': cmd_evaluate}[cmd]()
    except Exception as e:
        D.log('A4 FAILED', cmd=' '.join(sys.argv[1:]), error=repr(e), tb=traceback.format_exc()[-3000:])
        raise
