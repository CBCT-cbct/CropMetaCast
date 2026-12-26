"""hol_v11_summary.py -- held-out-line summaries for the final grids (Supplementary Data 1, Table 4) and their original gates.

Rules. A constant held-out prediction is scored r = 0 and kept (Methods; the stored v1.0 per-metabolite tables wrote r = NaN for
it and are converted here). A metabolite enters the estimands when its held-out R2 and E_D are finite (at least 10 observed
held-out lines). Estimands: estimands_lib.estimands (the estimand code of heldout_run.py).
Bootstrap keys (main split only; 2,000 resamples of metabolites; rng = numpy default_rng([20261120, key]), pooled coverage
default_rng([20261120, key, 9])):
  maize and canola (S5a): running index of the (dataset, seed, layer) groups in the order of the v1.0 per-metabolite table of
      heldout_run.py (CUBIC_leaf, CUBIC_kernel, IPK x seeds 20261120-20261130 x layers G, T, GT and, for IPK, TOOL); the IPK
      production procedure on the main split is key 48;
  rice (S5c): 100 + 10 x dataset index (HZAU_leaf 0, HZAU_grain 1, Rice210 2) + layer index (G 0, T 1, GT 2, production 3).
With these keys every v1.0 interval of SD1 S5a and S5c is reproduced exactly (command gate).

Commands (container via bin/exec_ro_hol.sh: /work = tasks/cmcfix; /hol = tasks/hol, /r33 = tasks/r33, /audit read-only):
  stage         copies the v1.0 inputs read below into out/hol_v11/in (sha256 in SHA256SUMS_summary_inputs.txt): the stored
                per-metabolite tables of 04/heldout_rice.py and 04/heldout_run.py, the IPK development-stage tables and splits,
                the rice tissue splits, the v1.0 model-card table, and sd1_v10_S5_targets.json (shipped with this script: every
                value of Supplementary Data 1 v1.0, Table S5a-S5d, read from the workbook; used by gate)
  evaluate_ipk  held-out per-metabolite metrics of the IPK production procedure, final grid v1.3a and nested v1.0
                (frozen tables of hol_v11_ipk.py assemble; hashes checked before any held-out value is read)
  gate          v1.0 reproduction: (1) nested-v1.0 per-metabolite metrics equal the stored v1.0 tables (rice and IPK);
                (2) SD1 S5a-S5d v1.0 values from the stored tables with this script's estimands and keys;
                (3) family agreement of the re-selected family with the v1.0 model cards (661, 657, 531, 123)
  summary       release v1.1 rows: S5a and S5b (IPK production procedure), S5c and S5d (rice), family agreement with the
                v1.1 model cards, lowest single-metabolite coverage of the production procedure
"""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import sys, json, time, hashlib, shutil
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estimands_lib import estimands, MAIN_SEED  # noqa: E402

OUT = os.environ.get('HOLV11_OUT', '/work/out/hol_v11')
IN, EV, FR = OUT + '/in', OUT + '/eval', OUT + '/frozen'
HOL_MC, HOL_RICE = '/hol/out', '/hol/rice_20261124/out'
IPK_NPZ = '/audit/canola/data/ipk/ipk_data.npz'
CARDS_V10 = '/r33/cards_final_and_signal_20261119/tables/signal_stats_all_models.csv'
REG_V11 = os.path.join(os.environ.get('CROPMETACAST_MODELS', '/work/release/PlantMPA_models_v1.0'), 'registry')
SEEDS11 = [MAIN_SEED + i for i in range(11)]
RICE = ('HZAU_leaf', 'HZAU_grain', 'Rice210')
RICE_LIN = {'HZAU_leaf': ('G',), 'HZAU_grain': ('G',), 'Rice210': ('G', 'T', 'GT')}
RICE_TOOL_SEEDS = {'HZAU_leaf': [20261120, 20261124, 20261128], 'HZAU_grain': [20261120, 20261124, 20261128], 'Rice210': SEEDS11}
LAYER_INDEX = {'G': 0, 'T': 1, 'GT': 2, 'production': 3}
KEY_IPK_TOOL = 48
RICE_MODEL = {'G': 'LIN-G', 'T': 'LIN-T', 'GT': 'LIN-GT', 'production': 'rice production procedure refitted on development lines'}
REN = dict(heldout_R2='R2', heldout_r='r', cover90='cov', n_heldout_obs='n_obs', halfwidth_over_sd='hw_sd')
CMP = ['n_heldout_obs', 'E_D', 'A1', 'internal_R2', 'heldout_r', 'heldout_R2', 'cover90', 'q90', 'halfwidth_over_sd']
POINT = ['n_metabolites', 'rho_ED_R2', 'A1_slope', 'A1_intercept', 'median_r', 'median_R2', 'triage_top25_share_r03',
         'all_share_r03', 'coverage_pooled', 'coverage_median_per_metabolite']


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def log(msg, **kw):
    os.makedirs(OUT + '/logs', exist_ok=True)
    rec = json.dumps(dict(t=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), pid=os.getpid(), msg=msg, **kw), default=str)
    with open(OUT + '/logs/driver_log_summary.jsonl', 'a') as f:
        f.write(rec + '\n')
    print(rec, flush=True)


def rice_key(ds, layer):
    return 100 + 10 * RICE.index(ds) + LAYER_INDEX[layer]


def new_rule(PM):
    """Stored v1.0 tables: constant prediction -> r = NaN (R2 finite). Methods and SD1: r = 0, kept."""
    PM = PM.copy()
    const = PM.heldout_r.isna() & np.isfinite(PM.heldout_R2)
    PM['constant_prediction'] = const
    PM.loc[const, 'heldout_r'] = 0.0
    return PM


def frame(g):
    return g[np.isfinite(g.heldout_R2) & np.isfinite(g.E_D)].rename(columns=REN)


def n_lines(ds, seed):
    sp = pd.read_csv(IN + '/splits/%s_seed%d.csv' % (ds, seed), dtype={'line_id': str})
    return int((sp.set == 'heldout').sum()), int((sp.set == 'development').sum())


def same(a, b, rtol=1e-8, atol=1e-10):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    ok = both_nan | np.isclose(a, b, rtol=rtol, atol=atol)
    return bool(ok.all()), float(np.nanmax(np.abs(a - b))) if np.isfinite(a - b).any() else 0.0


# ------------------------------------------------------------------------------------------------------------------ stage
def cmd_stage():
    """Copies of the v1.0 inputs read by gate/summary (all label-free or v1.0 results), with sha256."""
    os.makedirs(IN + '/frozen_dev', exist_ok=True)
    rows = []

    def cp(src, dst):
        if os.path.exists(dst):
            assert sha(src) == sha(dst), 'staged copy differs: ' + dst
        else:
            shutil.copyfile(src, dst)
        rows.append((sha(dst), os.path.relpath(dst, IN), src))
    cp(HOL_MC + '/eval/per_metabolite_all_seeds.csv', IN + '/hol_mc_per_metabolite_all_seeds.csv')
    cp(HOL_RICE + '/eval/per_metabolite_all_seeds.csv', IN + '/hol_per_metabolite_all_seeds.csv')
    cp(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sd1_v10_S5_targets.json'), IN + '/sd1_v10_S5_targets.json')
    for seed in SEEDS11:
        cp(HOL_MC + '/frozen/IPK_s%d_dev.csv' % seed, IN + '/frozen_dev/IPK_s%d_dev.csv' % seed)
        cp(HOL_MC + '/splits/IPK_seed%d.csv' % seed, IN + '/splits/IPK_seed%d.csv' % seed)
        for ds in RICE:
            cp(HOL_RICE + '/splits/%s_seed%d.csv' % (ds, seed), IN + '/splits/%s_seed%d.csv' % (ds, seed))
    cp(CARDS_V10, IN + '/cards_v10_signal_stats_all_models.csv')
    # IPK held-out values: the npz read by hol_v11_ipk.py equals the M.npy of the v1.0 run
    a = np.load(IPK_NPZ)['M'].astype(float)
    b = np.load('/hol/in/ipk/M.npy').astype(float)
    assert a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])
    with open(IN + '/SHA256SUMS_summary_inputs.txt', 'w') as f:
        for h, p, src in rows:
            f.write('%s  %s  (from %s)\n' % (h, p, src))
    log('stage done', n=len(rows), ipk_M_equal=True)


# ----------------------------------------------------------------------------------------------------------- evaluate_ipk
def r_r2(y, p):
    """r and R2 on held-out values; a constant prediction is scored r = 0 (Methods), R2 as computed."""
    m = np.isfinite(y) & np.isfinite(p)
    n = int(m.sum())
    if n < 10:
        return np.nan, np.nan, n, False
    yt, yp = y[m], p[m]
    sst = float(np.sum((yt - yt.mean()) ** 2))
    if sst <= 1e-12:
        return np.nan, np.nan, n, False
    const = not np.std(yp) > 1e-12
    r = 0.0 if const else float(np.corrcoef(yt, yp)[0, 1])
    return r, float(1 - np.sum((yt - yp) ** 2) / sst), n, const


def cmd_evaluate_ipk():
    man = json.load(open(FR + '/FROZEN_MANIFEST_IPK.json'))['files']
    for f, h in man.items():
        assert sha(FR + '/' + f) == h, 'frozen file changed: ' + f
    M = np.load(IPK_NPZ)['M'].astype(float)
    per = []
    for seed in SEEDS11:
        sp = pd.read_csv(IN + '/splits/IPK_seed%d.csv' % seed, dtype={'line_id': str})
        H = np.flatnonzero(sp.set == 'heldout')
        DV = pd.read_csv(IN + '/frozen_dev/IPK_s%d_dev.csv' % seed).set_index('col')
        for tag in ('final', 'v10'):
            f1 = FR + '/IPK_s%d_tool_dev_%s.csv' % (seed, tag)
            if not os.path.exists(f1):
                continue
            assert os.path.basename(f1) in man
            TD = pd.read_csv(f1).set_index('col')
            P = pd.read_csv(FR + '/IPK_s%d_tool_heldout_predictions_%s.csv' % (seed, tag), dtype={'line_id': str})
            for j, pp in P.groupby('col'):
                assert pp.row.tolist() == H.tolist()
                yH = M[H, j]
                p, lo, hi = (pp[k].to_numpy(float) for k in ('pred', 'lo90', 'hi90'))
                r, r2, nn, const = r_r2(yH, p)
                m = np.isfinite(yH)
                cov = float(np.mean((yH[m] >= lo[m]) & (yH[m] <= hi[m]))) if m.sum() >= 10 and np.all(np.isfinite(hi[m])) else np.nan
                sd = float(np.std(yH[m])) if m.sum() >= 10 else np.nan
                dv = DV.loc[j]
                per.append(dict(dataset='IPK', seed=seed, main_split=seed == MAIN_SEED, grid=tag, col=int(j), target=dv.target,
                                n_heldout_obs=nn, N_dev=dv.N_dev, h2_dev=dv.h2, M_e_dev=dv.M_e, E_D=dv.E_D, A1=dv.A1,
                                internal_R2=TD.loc[j, 'cv_R2_dev'], heldout_r=r, heldout_R2=r2, constant_prediction=const,
                                cover90=cov, q90=float((hi[0] - lo[0]) / 2),
                                halfwidth_over_sd=float((hi[0] - lo[0]) / 2 / sd) if sd and sd > 0 else np.nan,
                                tool_family_dev=TD.loc[j, 'final_family'], tool_hyperparameters=TD.loc[j, 'final_hyperparameters']))
    PM = pd.DataFrame(per)
    os.makedirs(EV, exist_ok=True)
    PM.to_csv(EV + '/per_metabolite_tool_ipk.csv', index=False, lineterminator='\n', float_format='%.10g')
    log('evaluate_ipk done', n=len(PM), seeds=sorted(PM.seed.unique().tolist()))


# ---------------------------------------------------------------------------------------------------------- shared tables
def rice_lin():
    PM = new_rule(pd.read_csv(IN + '/hol_per_metabolite_all_seeds.csv'))
    return PM


def tool_rows(ds_list, grid):
    parts = []
    if any(ds in RICE for ds in ds_list):
        R = pd.read_csv(EV + '/per_metabolite_tool.csv')
        parts.append(R[R.dataset.isin(ds_list) & (R.grid == grid)])
    if 'IPK' in ds_list:
        I = pd.read_csv(EV + '/per_metabolite_tool_ipk.csv')
        parts.append(I[I.grid == grid])
    return pd.concat(parts, ignore_index=True)


def est(g, key, boot):
    d = frame(g)
    e = estimands(d, key, boot=boot)
    e['n_constant_predictions'] = int(d.constant_prediction.astype(bool).sum()) if 'constant_prediction' in d else 0
    e['coverage_min_per_metabolite'] = float(d['cov'].min()) if 'cov' in d and d['cov'].notna().any() else np.nan
    return e


def card_families(version):
    """Primary (non-fallback) model-card family per (dataset, target)."""
    out = {}
    if version == 'v1.0':
        C = pd.read_csv(IN + '/cards_v10_signal_stats_all_models.csv', encoding='utf-8-sig')
        C = C[(C.is_fallback.astype(str) == 'False') & C.dataset.isin(RICE + ('IPK',))]
        for _, c in C.iterrows():
            pre = 'IPK_' if c.dataset == 'IPK' else 'r33_%s_' % c.dataset
            assert c.model_id.startswith(pre)
            out[(c.dataset, c.model_id[len(pre):])] = c.family
    else:
        for sp in ('rice', 'canola'):
            for m in json.load(open(REG_V11 + '/index_%s.json' % sp))['models']:
                if not m['is_fallback']:
                    out[(m['dataset'], str(m['target']))] = m['family']
    return out


def card_key(ds, target, version):
    """v1.0 IPK model IDs write the metabolite name with ', ' and ' ' as '_' and other commas dropped."""
    if version == 'v1.0' and ds == 'IPK':
        return str(target).replace(', ', '_').replace(',', '').replace(' ', '_')
    return str(target)


def family_agreement(T, version):
    fam = card_families(version)
    rows = []
    for ds, g in T[T.seed == MAIN_SEED].groupby('dataset', sort=False):
        card = [fam.get((ds, card_key(ds, t, version))) for t in g.target]
        assert all(c is not None for c in card), 'card missing for ' + ds
        agree = (g.tool_family_dev.astype(str).to_numpy() == np.asarray(card, str))
        ct = pd.crosstab(g.tool_family_dev.astype(str).to_numpy(), np.asarray(card, str))
        rows.append(dict(dataset=ds, cards=version, n_metabolites=len(g), n_agree=int(agree.sum()),
                         crosstab=json.dumps({a: {b: int(v) for b, v in r.items() if v} for a, r in ct.iterrows()})))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------------- gate
def cmd_gate(parts=('per_metabolite', 'sd1', 'family')):
    res = {}
    L = rice_lin()
    MC = new_rule(pd.read_csv(IN + '/hol_mc_per_metabolite_all_seeds.csv'))
    if 'per_metabolite' in parts:
        gate_per_metabolite(res, L, MC)
    if 'sd1' in parts:
        gate_sd1(res, L, MC)
    if 'family' in parts:
        gate_family(res)
    ok = True
    if 'per_metabolite' in parts:
        pm = res['rice_per_metabolite'], res['ipk_per_metabolite']
        ok &= all((v[0] if isinstance(v, tuple) else v) for d in pm for v in d.values())
        ok &= res['ipk_rows']['joined'] == res['ipk_rows']['new'] == res['ipk_rows']['stored'] == 11 * 154
    if 'sd1' in parts:
        ok &= not res['sd1_v10_mismatches']
    if 'family' in parts:
        ok &= res['family_agreement_v10'] == {'HZAU_leaf': [661, 840], 'HZAU_grain': [657, 837], 'Rice210': [531, 683], 'IPK': [123, 154]}
    res['passed'] = bool(ok)
    res['parts'] = list(parts)
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(EV + '/summary_gate_v10%s.json' % ('' if len(parts) == 3 else '_' + '_'.join(parts)), 'w'), indent=1, default=str)
    log('gate', parts=list(parts), passed=res['passed'], mismatches=res.get('sd1_v10_mismatches'), family=res.get('family_agreement_v10'))
    return res['passed']


def gate_per_metabolite(res, L, MC):
    """(1) nested-v1.0 per-metabolite metrics equal the stored v1.0 rows (rice and IPK)."""
    st = L[L.layer == 'TOOL']
    new = tool_rows(RICE, 'v10')
    j = new.merge(st, on=['dataset', 'seed', 'col'], suffixes=('', '_st'))
    assert len(j) == len(new) == len(st), (len(j), len(new), len(st))
    res['rice_per_metabolite'] = {c: same(j[c], j[c + '_st']) for c in CMP}
    res['rice_per_metabolite']['tool_family_dev'] = bool((j.tool_family_dev.astype(str) == j.tool_family_dev_st.astype(str)).all())
    res['rice_per_metabolite']['constant_prediction'] = bool((j.constant_prediction.astype(bool) == j.constant_prediction_st.astype(bool)).all())
    if not os.path.exists(EV + '/per_metabolite_tool_ipk.csv'):
        res['ipk_rows'] = dict(new=0, stored=0, joined=-1, note='per_metabolite_tool_ipk.csv not written yet')
        res['ipk_per_metabolite'] = {'available': False}
        return
    sti = MC[(MC.dataset == 'IPK') & (MC.layer == 'TOOL')]
    newi = tool_rows(['IPK'], 'v10')
    ji = newi.merge(sti, on=['dataset', 'seed', 'col'], suffixes=('', '_st'))
    res['ipk_rows'] = dict(new=len(newi), stored=len(sti), joined=len(ji), seeds=sorted(newi.seed.unique().tolist()))
    res['ipk_per_metabolite'] = {c: same(ji[c], ji[c + '_st']) for c in CMP}
    res['ipk_per_metabolite']['tool_family_dev'] = bool((ji.tool_family_dev.astype(str) == ji.tool_family_dev_st.astype(str)).all())


def gate_sd1(res, L, MC):
    """(2) SD1 S5a-S5d v1.0 values (4 decimals in S5a/S5c, full precision in S5b/S5d) from the stored tables with this script's keys."""
    T = json.load(open(IN + '/sd1_v10_S5_targets.json'))
    worst = {}

    def chk(name, e, tgt, nd):
        for k, v in tgt.items():
            if k not in e or v is None or isinstance(v, str) or isinstance(v, bool):
                continue
            x, v = float(e[k]), float(v)
            ok = (abs(round(x, nd) - v) < 1e-12) if nd is not None else (abs(x - v) <= 1e-9 * max(1.0, abs(v)) or (np.isnan(x) and np.isnan(v)))
            if not ok:
                worst.setdefault(name, []).append((k, float(e[k]), v))
    key = 0
    spreads = {}
    for (ds, seed, layer), g in MC.groupby(['dataset', 'seed', 'layer'], sort=False):
        key += 1
        if seed == MAIN_SEED:
            e = est(g, key, True)
            chk('S5a|%s|%s' % (ds, layer), e, T['S5a']['%s|%s' % (ds, layer)], 4)
            res.setdefault('S5a_keys', {})['%s|%s' % (ds, layer)] = key
        e = est(g, key, False)
        chk('S5b|%s|%s|%d' % (ds, layer, seed), e, T['S5b']['%s|%s|%d' % (ds, layer, seed)], None)
        spreads.setdefault((ds, layer), []).append(e)
    for (ds, layer), es in spreads.items():   # S5b summary rows: median [minimum, maximum] over the 11 splits
        E_ = pd.DataFrame(es)
        tgt = T['S5b_spread']['%s|%s' % (ds, layer)]
        for k in POINT:
            if k in tgt and spread(E_[k]) != tgt[k]:
                worst.setdefault('S5b_spread|%s|%s' % (ds, layer), []).append((k, spread(E_[k]), tgt[k]))
        if tgt['seed'] != 'spread over %d splits' % len(E_):
            worst.setdefault('S5b_spread|%s|%s' % (ds, layer), []).append(('seed', len(E_), tgt['seed']))
    for ds in RICE:
        for layer in RICE_LIN[ds] + ('production',):
            Lr = L[(L.dataset == ds) & (L.layer == ('TOOL' if layer == 'production' else layer))]
            per = []
            for seed, g in Lr.groupby('seed'):
                e = est(g, rice_key(ds, layer), seed == MAIN_SEED)
                per.append(dict(e, seed=seed))
                if seed == MAIN_SEED:
                    chk('S5c|%s|%s' % (ds, layer), e, T['S5c']['%s|%s' % (ds, layer)], 4)
                    res.setdefault('v10_coverage_min_per_metabolite_main', {})['%s|%s' % (ds, layer)] = e['coverage_min_per_metabolite']
                chk('S5d|%s|%s|%d' % (ds, layer, seed), e, T['S5d']['%s|%s|%d' % (ds, layer, seed)], None)
            S = pd.DataFrame(per)
            tc = T['S5c']['%s|%s' % (ds, layer)]
            if tc.get('n_splits') != len(S):
                worst.setdefault('S5c|%s|%s' % (ds, layer), []).append(('n_splits', len(S), tc.get('n_splits')))
            for k in ('median_r', 'rho_ED_R2', 'A1_slope', 'coverage_pooled'):
                med, rg = round(float(S[k].median()), 4), '%.4f–%.4f' % (S[k].min(), S[k].max())
                if abs(med - float(tc[k + '_split_median'])) > 1e-9 or rg != tc[k + '_split_range']:
                    worst.setdefault('S5c|%s|%s' % (ds, layer), []).append((k + '_split', med, rg, tc[k + '_split_median'], tc[k + '_split_range']))
    res['sd1_v10_mismatches'] = worst


def gate_family(res):
    """(3) family re-selected on the development lines (nested v1.0 grid, main split) against the v1.0 model cards."""
    parts = [family_agreement(tool_rows(RICE, 'v10'), 'v1.0')]
    if os.path.exists(EV + '/per_metabolite_tool_ipk.csv'):
        parts.append(family_agreement(tool_rows(['IPK'], 'v10'), 'v1.0'))
    FA = pd.concat(parts)
    res['family_agreement_v10'] = {r.dataset: [int(r.n_agree), int(r.n_metabolites)] for r in FA.itertuples()}
    res['family_crosstab_v10'] = {r.dataset: json.loads(r.crosstab) for r in FA.itertuples()}


# ---------------------------------------------------------------------------------------------------------------- summary
def spread(vals, nd=3):
    v = np.asarray(vals, float)
    return '%.*f [%.*f, %.*f]' % (nd, np.median(v), nd, v.min(), nd, v.max())


def cmd_summary():
    L = rice_lin()
    P = tool_rows(RICE, 'final').copy()
    P['layer'] = 'production'
    rows_all, s5c, s5d = [], [], []
    for ds in RICE:
        for layer in RICE_LIN[ds] + ('production',):
            src = P[P.dataset == ds] if layer == 'production' else L[(L.dataset == ds) & (L.layer == layer)]
            per_seed = []
            for seed, g in src.groupby('seed'):
                e = est(g, rice_key(ds, layer), seed == MAIN_SEED)
                nh, nd_ = n_lines(ds, seed)
                e.update(dataset=ds, crop='rice', layer=layer, model=RICE_MODEL[layer], seed=int(seed), main_split=bool(seed == MAIN_SEED),
                         n_heldout_lines=nh, n_development_lines=nd_, bootstrap_key=rice_key(ds, layer) if seed == MAIN_SEED else None,
                         n_metabolites_total=len(g))
                per_seed.append(e)
            rows_all += per_seed
            S = pd.DataFrame(per_seed)
            m = S[S.main_split].iloc[0].to_dict()
            seeds = S.seed.tolist()
            row = dict(m)
            row.update(n_splits=len(S), split_seeds=('%d–%d' % (min(seeds), max(seeds))) if len(S) == 11 else ', '.join(map(str, seeds)))
            for k in ('median_r', 'rho_ED_R2', 'A1_slope', 'coverage_pooled'):
                row[k + '_split_median'] = float(S[k].median())
                row[k + '_split_range'] = '%.4f–%.4f' % (S[k].min(), S[k].max())
            row['coverage_min_per_metabolite_all_splits'] = float(S.coverage_min_per_metabolite.min())
            s5c.append(row)
    A = pd.DataFrame(rows_all)
    C = pd.DataFrame(s5c)
    os.makedirs(EV, exist_ok=True)
    A.to_csv(EV + '/S5cd_rice_all_rows_v11.csv', index=False, lineterminator='\n', float_format='%.10g')
    C.to_csv(EV + '/S5c_rice_v11.csv', index=False, lineterminator='\n', float_format='%.10g')
    FA = family_agreement(P, 'v1.1')
    log('summary rice done', rice_rows=len(A), s5c=len(C), family={r.dataset: [int(r.n_agree), int(r.n_metabolites)] for r in FA.itertuples()},
        production_main={r.dataset: dict(cov=round(r.coverage_pooled, 4), lo=round(r.coverage_pooled_lo, 4), hi=round(r.coverage_pooled_hi, 4),
                                         rho=round(r.rho_ED_R2, 4), slope=round(r.A1_slope, 4), median_r=round(r.median_r, 4),
                                         min_cov=round(r.coverage_min_per_metabolite, 4), nconst=int(r.n_constant_predictions))
                         for r in C[C.layer == 'production'].itertuples()})
    if not os.path.exists(EV + '/per_metabolite_tool_ipk.csv'):
        FA.to_csv(EV + '/family_agreement_v11.csv', index=False, lineterminator='\n')
        log('summary: IPK per-metabolite table not written yet; IPK rows skipped')
        return
    # IPK production procedure (final grid v1.3a): S5a main-split row (key 48) and S5b point estimates of 11 splits
    I = tool_rows(['IPK'], 'final')
    ipk = []
    for seed, g in I.groupby('seed'):
        e = est(g, KEY_IPK_TOOL, seed == MAIN_SEED)
        nh, nd_ = n_lines('IPK', seed)
        e.update(dataset='IPK', crop='canola', layer='TOOL', model='production procedure (refit on development lines)', seed=int(seed),
                 main_split=bool(seed == MAIN_SEED), n_heldout_lines=nh, n_development_lines=nd_,
                 bootstrap_key=KEY_IPK_TOOL if seed == MAIN_SEED else None, n_metabolites_total=len(g))
        ipk.append(e)
    B = pd.DataFrame(ipk)
    spread_row = {k: spread(B[k]) for k in POINT if k in B}
    spread_row.update(dataset='IPK', crop='canola', layer='TOOL', seed='spread over %d splits' % len(B), main_split=False,
                      n_heldout_lines=int(B.n_heldout_lines.iloc[0]))
    # family agreement with the v1.1 cards; lowest single-metabolite coverage
    FA = pd.concat([FA, family_agreement(I, 'v1.1')], ignore_index=True)
    B.to_csv(EV + '/S5ab_ipk_tool_v11.csv', index=False, lineterminator='\n', float_format='%.10g')
    pd.DataFrame([spread_row]).to_csv(EV + '/S5b_ipk_tool_spread_v11.csv', index=False, lineterminator='\n')
    FA.to_csv(EV + '/family_agreement_v11.csv', index=False, lineterminator='\n')
    m = B[B.main_split].iloc[0]
    log('summary done', ipk_rows=len(B), family={r.dataset: [int(r.n_agree), int(r.n_metabolites)] for r in FA.itertuples()},
        ipk_main=dict(cov=round(m.coverage_pooled, 4), lo=round(m.coverage_pooled_lo, 4), hi=round(m.coverage_pooled_hi, 4), rho=round(m.rho_ED_R2, 4),
                      slope=round(m.A1_slope, 4), median_r=round(m.median_r, 4), min_cov=round(m.coverage_min_per_metabolite, 4),
                      nconst=int(m.n_constant_predictions)))


if __name__ == '__main__':
    cmd = sys.argv[1]
    try:
        if cmd == 'stage':
            cmd_stage()
        elif cmd == 'evaluate_ipk':
            cmd_evaluate_ipk()
        elif cmd == 'gate':
            sys.exit(0 if cmd_gate(tuple(sys.argv[2].split(',')) if len(sys.argv) > 2 else ('per_metabolite', 'sd1', 'family')) else 4)
        elif cmd == 'summary':
            cmd_summary()
        else:
            raise ValueError(cmd)
    except Exception as e:  # noqa: BLE001
        import traceback
        log('FAILED', cmd=' '.join(sys.argv[1:]), error=repr(e), tb=traceback.format_exc()[-3000:])
        raise
