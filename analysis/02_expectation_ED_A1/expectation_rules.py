"""Stage 1, lane step 2 (not locked): merge N / M_e / E_D into the training table, fit Rule A, A0 and B,
leave-one-dataset-out (LODO) with bootstrap 95% CIs over the held-out dataset's metabolites (B = 2,000, rule fixed),
and set up Rule C (atlas transfer) on matched compounds between different training populations."""
import json
import re

import numpy as np
import pandas as pd
from scipy import stats

W = '/work'
RES = f'{W}/res'
SEED = 20261137
B = 2000

T = pd.read_csv(f'{W}/expectation_training_table_base.csv')
me = json.load(open(f'{RES}/expectation_me.json'))['datasets']

# ---------------------------------------------------------------- N (IPK counted on the lane), M_e, E_D
ip = T.dataset == 'IPK'
col = T.loc[ip, 'compound_id'].str[3:].astype(int).to_numpy()
assert [me['IPK']['M_ids'][k] for k in col] == T.loc[ip, 'compound'].tolist()
T.loc[ip, 'N'] = np.asarray(me['IPK']['N_per_metabolite_by_column'], float)[col]
T['M_e'] = T.dataset.map({k: v['M_e'] for k, v in me.items()})
T['src_M_e'] = T.dataset.map({k: v['K_source'] + ' | ' + v['construction'] for k, v in me.items()})
T['src_N'] = np.where(ip, 'lane count of observed lines in tasks/ipk/data/M.npy', 'n_observed / n_lines of the Y_G source')
nh = T.N * T.h2
T['E_D'] = T.h2 * nh / (nh + T.M_e)
T['in_rule_A'] = T.in_rule_A & np.isfinite(T.E_D)
T.to_csv(f'{RES}/expectation_training_table.csv', index=False)


# ---------------------------------------------------------------- helpers
def weights(g):
    return (1.0 / g.map(g.value_counts())).to_numpy(float)   # equal total weight per dataset


def wls(X, y, w):
    s = np.sqrt(w)
    return np.linalg.lstsq(X * s[:, None], np.asarray(y, float) * s, rcond=None)[0]


def XA(d):
    return np.c_[d.E_D.to_numpy(float), d.s1.to_numpy(float), np.ones(len(d))]


def XB(d):
    p, m = d.primary.to_numpy(float), d.matched.to_numpy(float)
    return np.c_[np.ones(len(d)), p, m, p * m]


def met(o, p):
    o, p = np.asarray(o, float), np.asarray(p, float)
    vp, vo = np.var(p), np.var(o)
    rho = stats.spearmanr(p, o)[0] if vp > 0 and vo > 0 else np.nan
    slope = np.cov(p, o, bias=True)[0, 1] / vp if vp > 0 else np.nan
    return rho, slope, float(np.median(np.abs(o - p)))


def boot(o, preds, key):
    rng = np.random.default_rng([SEED, key])
    n = len(o)
    out = {k: np.full((B, 3), np.nan) for k in preds}
    for b in range(B):
        i = rng.integers(0, n, n)
        for k, p in preds.items():
            out[k][b] = met(o[i], p[i])
    return out


def row(rule, ds, n, est, ci, note=''):
    return dict(rule=rule, held_out=ds, n=n, rho=est[0], rho_lo=ci[0, 0], rho_hi=ci[1, 0], slope=est[1],
                slope_lo=ci[0, 1], slope_hi=ci[1, 1], mae=est[2], mae_lo=ci[0, 2], mae_hi=ci[1, 2], note=note)


pct = lambda x: np.nanpercentile(x, [2.5, 97.5], axis=0)

# ---------------------------------------------------------------- full fits
A = T[T.in_rule_A].copy()
Bt = T[T.in_rule_B].copy()
cA = wls(XA(A), A.Y_G, weights(A.dataset))
cB = wls(XB(Bt), Bt.Y_T, weights(Bt.dataset))

# ---------------------------------------------------------------- LODO: Rule A and A0
rows, preds, lodoA, lodoB = [], [], {}, {}
for k, ds in enumerate(dict.fromkeys(A.dataset)):
    tr, te = A[A.dataset != ds], A[A.dataset == ds]
    c = wls(XA(tr), tr.Y_G, weights(tr.dataset))
    lodoA[ds] = dict(a=c[0], b=c[1], c=c[2])
    o, pa, p0 = te.Y_G.to_numpy(float), XA(te) @ c, te.E_D.to_numpy(float)
    bt = boot(o, {'A': pa, 'A0': p0}, k)
    ea, e0 = met(o, pa), met(o, p0)
    rows.append(row('A', ds, len(te), ea, pct(bt['A'])))
    rows.append(row('A0', ds, len(te), e0, pct(bt['A0'])))
    rows.append(row('A_minus_A0', ds, len(te), np.subtract(ea, e0), pct(bt['A'] - bt['A0']), 'paired bootstrap; slope column = slope(A) - slope(A0)'))
    preds.append(pd.DataFrame(dict(dataset=ds, compound_id=te.compound_id, Y_G=o, pred_A_lodo=pa, pred_A0=p0)))

# ---------------------------------------------------------------- LODO: Rule B
predsB = []
for k, ds in enumerate(dict.fromkeys(Bt.dataset)):
    tr, te = Bt[Bt.dataset != ds], Bt[Bt.dataset == ds]
    if tr.matched.nunique() == 2:
        c = wls(XB(tr), tr.Y_T, weights(tr.dataset))
        p, rule, note = XB(te) @ c, 'B', ''
        lodoB[ds] = dict(zip(['d0', 'd1', 'd2', 'd3'], c))
    else:
        c = wls(XB(tr)[:, :2], tr.Y_T, weights(tr.dataset))
        p, rule = XB(te)[:, :2] @ c, 'B_reduced'
        note = 'd2, d3 not identifiable without an unmatched training dataset; reduced rule d0 + d1*primary fitted on matched datasets'
        lodoB[ds] = dict(d0=c[0], d1=c[1], note=note)
    o = te.Y_T.to_numpy(float)
    bt = boot(o, {rule: p}, 100 + k)
    rows.append(row(rule, ds, len(te), met(o, p), pct(bt[rule]),
                    note + ('; ' if note else '') + 'n primary %d, secondary %d' % (int(te.primary.sum()), int((1 - te.primary).sum()))))
    predsB.append(pd.DataFrame(dict(dataset=ds, compound_id=te.compound_id, Y_T=o, pred_B_lodo=p)))

pd.DataFrame(rows).to_csv(f'{RES}/expectation_lodo.csv', index=False)
P = pd.concat(preds).merge(pd.concat(predsB), on=['dataset', 'compound_id'], how='outer')
P.to_csv(f'{RES}/expectation_lodo_predictions.csv', index=False)

# ---------------------------------------------------------------- Rule B implied cells and observed class medians
d0, d1, d2, d3 = cB
cells = {'matched_primary': d0 + d1 + d2 + d3, 'matched_secondary': d0 + d2, 'unmatched_primary': d0 + d1, 'unmatched_secondary': d0}
obs_med = (T[T.T_design.isin(['matched', 'unmatched']) & np.isfinite(T.Y_T)]
           .groupby(['dataset', 'T_design', 'class3']).Y_T.agg(['median', 'size']).reset_index())

# ---------------------------------------------------------------- Rule C set-up (training pairs across populations)
POP = {'CUBIC_leaf': 'CUBIC', 'CUBIC_kernel': 'CUBIC', 'WiDiv': 'WiDiv', 'AMP_kernel': 'AMP', 'Rice210': 'Rice210',
       'HZAU_leaf': 'HZAU', 'HZAU_grain': 'HZAU', 'IPK': 'IPK'}
nm = T[T.has_valid_G & np.isfinite(T.E_D) & (T.compound_key.fillna('').astype(str) != '')
       & ~T.compound.astype(str).str.match(r'(?i)^(m\d{4}-[ls]|mr\d+)$')].copy()
nm['nkey'] = nm.compound.astype(str).str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
nm['ik'] = nm.inchikey.fillna('').astype(str).map(lambda s: frozenset(x.split('-')[0] for x in re.split(r'[;|,\s]+', s) if len(x) >= 14))
nm['hydro'] = nm.compound.astype(str).str.lower().str.startswith('hydrolysed')
pairs = []
for s in POP:
    for t in POP:
        if POP[s] == POP[t]:
            continue
        S, Tt = nm[nm.dataset == s], nm[nm.dataset == t]
        for _, a in S.iterrows():
            hit = Tt[(Tt.nkey == a.nkey) | (Tt.ik.map(lambda z: bool(z & a.ik)) & ~Tt.hydro & (not a.hydro))]
            for _, b in hit.iterrows():
                ed_t = a.h2 * (b.N * a.h2) / (b.N * a.h2 + b.M_e)   # E_D(new) from the training h2 (no new metabolite data)
                pairs.append(dict(source=s, target=t, compound_source=a.compound, compound_target=b.compound,
                                  R2_source=a.Y_G, E_D_source=a.E_D, E_D_target_from_source_h2=ed_t,
                                  pred_C=a.Y_G * ed_t / a.E_D if a.E_D > 0 else np.nan, Y_G_target=b.Y_G))
PC = pd.DataFrame(pairs)
PC.to_csv(f'{RES}/expectation_ruleC_pairs.csv', index=False)
csum = []
if len(PC):
    for (s, t), g in PC.groupby(['source', 'target']):
        g = g[np.isfinite(g.pred_C)]
        csum.append(dict(source=s, target=t, n=len(g),
                         spearman=float(stats.spearmanr(g.pred_C, g.Y_G_target)[0]) if len(g) >= 10 else None))

fits = dict(
    status='NOT LOCKED - stage 1 draft; coefficients will be refitted when the remaining training datasets are added',
    rule_A=dict(form='Y_G = a*E_D + b*s1 + c', a=cA[0], b=cA[1], c=cA[2], n_metabolites=int(len(A)),
                n_per_dataset=A.dataset.value_counts().to_dict(), weighting='weighted least squares, w = 1/n_dataset (equal total weight per dataset)'),
    rule_A0=dict(form='Y_G = E_D (no fitted parameters)'),
    rule_B=dict(form='Y_T = d0 + d1*primary + d2*matched + d3*primary*matched', d0=d0, d1=d1, d2=d2, d3=d3,
                implied_cells=cells, n_per_dataset=Bt.dataset.value_counts().to_dict(),
                n_per_cell={'%s_%s' % k: int(v) for k, v in Bt.groupby(['T_design', 'class3']).size().items()},
                weighting='weighted least squares, w = 1/n_dataset; unannotated metabolites not used',
                observed_class_medians=obs_med.to_dict('records')),
    rule_C=dict(form='pred Y_G(new) = R2(training) * E_D(new) / E_D(training), E_D(new) from the training h2 with N and M_e of the new population',
                matching='normalised full name, or shared InChIKey first block (AMP hydrolysed amino acids not matched by InChIKey to free amino acids); only pairs of different populations',
                training_pairs=csum),
    definitions=dict(E_D='h2 * N h2 / (N h2 + M_e)', M_e='1 / var(off-diagonal of K / mean(diag K)), K = production GRM of the dataset',
                     s1='clip(P7 / h2, 0, 1), P7 = mean over the 5 outer random training folds of the largest single-marker EMMAX share (atlas Genetics.largest_share)',
                     N='lines with the metabolite measured'),
    M_e={k: v['M_e'] for k, v in me.items()},
    lodo_coefficients=dict(A=lodoA, B=lodoB), bootstrap=dict(B=B, seed=SEED, unit='metabolites of the held-out dataset; rule held fixed'))
json.dump(fits, open(f'{RES}/expectation_rule_fits.json', 'w'), indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
L = pd.DataFrame(rows)
print('A', np.round(cA, 4), 'B', np.round(cB, 4))
print(L[['rule', 'held_out', 'n', 'rho', 'slope', 'mae']].round(3).to_string(index=False))
