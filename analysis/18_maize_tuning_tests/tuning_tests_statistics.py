"""Statistics of the maize tuning tests (Supplementary Table 7f-i, Supplementary Fig. 7; the output files keep the earlier
labels S11-S13).

Inputs (see collect_arm_predictions.py and the step-12 / step-18 pipelines in this folder):
  arms_step12.json.gz, arms_step18.json.gz, inner_outer_units.csv   collected arm predictions
  contrasts_step12.csv        R2 contrasts of the 50 primary step-12 tests (tuning_recompute.py)
  bootstrap_weights_{leaf,kernel}.npy, cohort_ids_{leaf,kernel}.json
                              10,000 cluster-bootstrap weight vectors over the evaluated lines and the
                              line order they refer to (step-12 inputs)
  module_contributions.csv    standalone and unique module contributions (tuning_ext_stats.py, step 18)

Usage: python tuning_tests_statistics.py <input_dir> <out_dir>

Outputs:
  S11a_step12_tests.csv           50 primary tests: r and R2 of both arms, weighted-bootstrap interval
                                  and one-sided P of the r difference, Holm correction within family,
                                  verdict under r next to the R2 verdict
  S11b_step12_family_medians.csv  per-family median difference (r and R2) with a bootstrap interval
                                  over tests, and verdict counts
  S12a_step18_tests.csv           242 step-18 tests with r and R2 differences and intervals
  S12b_module_contributions.csv   copied from the step-18 statistics
  S12c_step18_summaries.csv       summary rows of S12a
  S13a_inner_optimism.csv         median inner-loop optimism and outer R2 by tissue and family
  S13b_rank_agreement.csv         within-fold Spearman correlation between inner-loop loss and outer R2
"""
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SEED = 20261118
# verdict labels as written by the step-18 statistics (older outputs used Chinese labels)
VERDICT = {'\u6539\u5584': 'improved', '\u53d8\u5dee': 'worse', '\u65e0\u660e\u786e\u53d8\u5316': 'no clear change'}


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p, kind='stable'); out = np.empty_like(p); prev = 0.0
    for rank, i in enumerate(o):
        prev = max(prev, (len(p) - rank) * p[i]); out[i] = min(1.0, prev)
    return out


def wr(w, y, P):
    """Weighted Pearson r of each prediction column; w: (B, n) bootstrap weights, P: (n, k)."""
    m = w.sum(1); cy = (w @ y) / m; vy = (w @ (y * y)) / m - cy ** 2
    cp = (w @ P) / m[:, None]; vp = (w @ (P * P)) / m[:, None] - cp ** 2
    cov = (w @ (P * y[:, None])) / m[:, None] - cy[:, None] * cp
    with np.errstate(all='ignore'):
        r = cov / np.sqrt(vy[:, None] * vp)
    return np.where(vp > 1e-20, r, 0.0)


def wr2(w, y, P):
    """Weighted R2 (1 - SSE/SST around the weighted mean) of each prediction column."""
    m = w.sum(1); cy = (w @ y) / m; vy = (w @ (y * y)) / m - cy ** 2
    err = (P - y[:, None]) ** 2
    return 1 - ((w @ err) / m[:, None]) / vy[:, None]


def r_and_R2(y, p):
    yc = y - y.mean(); pc = p - p.mean()
    r = float(yc @ pc / np.sqrt((yc @ yc) * (pc @ pc))) if (pc @ pc) > 1e-24 else 0.0
    return r, float(1 - np.sum((y - p) ** 2) / np.sum(yc ** 2))


def boot_med(d, B=2000, seed=SEED):
    """Median of per-test differences with a percentile bootstrap interval over tests."""
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    meds = np.median(d[idx], axis=1); lo, hi = np.percentile(meds, [2.5, 97.5])
    return float(np.median(d)), float(lo), float(hi), len(d)


def resolve(t, side):
    lt = t['train_labels']
    label = dict(p.split(':') for p in lt.split(';'))[side] if ':' in lt else lt
    model = t['arm_' + side].replace('(with G11)', '').strip(); w = model.rsplit(' ', 1)
    if len(w) == 2 and w[1] in ('L1', 'L2'):
        model = w[0].strip()
    return '|'.join((t['tissue'], t['target'], t['scheme'], label, model))


def step12(inp, W):
    D = json.load(gzip.open(os.path.join(inp, 'arms_step12.json.gz'), 'rt'))
    tests, arms = D['tests'], D['arms']
    off = pd.read_csv(os.path.join(inp, 'contrasts_step12.csv'))
    rows = []
    for i, t in enumerate(tests):
        a, b = arms[resolve(t, 'A')], arms[resolve(t, 'B')]
        assert a['rows'] == b['rows'] and np.allclose(a['y'], b['y'])
        y = np.array(a['y']); idx = np.array(a['rows'])
        pa, pb = np.array(a['p'], float), np.array(b['p'], float)
        rA, R2A = r_and_R2(y, pa); rB, R2B = r_and_R2(y, pb)
        P = np.column_stack([pa, pb]); w = np.asarray(W[t['tissue']][:, idx], float)
        bs = np.vstack([wr(w[s:s + 1000], y, P) for s in range(0, w.shape[0], 1000)])
        d = bs[:, 0] - bs[:, 1]; lo, hi = np.quantile(d, [.025, .975])
        rows.append(dict(test_index=i, **t, r_A=rA, R2_A=R2A, n=len(y), r_B=rB, R2_B=R2B, dR2=R2A - R2B,
                         dr_lo=lo, dr_hi=hi, p_r=(np.sum(d <= 0) + 1) / (len(d) + 1), dr=rA - rB))
    r12 = pd.DataFrame(rows)
    r12['p_holm_r'] = np.nan
    for _, g in r12.groupby('family'):
        r12.loc[g.index, 'p_holm_r'] = holm(g.p_r.values)

    def verdict(x):
        if x.p_holm_r < .05 and x.dr >= .01 and x.dr_lo > 0:
            return 'improved'
        if x.dr_hi < 0:
            return 'worse'
        return 'no clear change'
    r12['verdict_r'] = r12.apply(verdict, axis=1)
    r12 = r12.merge(off[['test_index', 'verdict', 'dR2_lo', 'dR2_hi', 'p_holm']], on='test_index')
    fam = []
    for f, g in r12.groupby('family', sort=True):
        m, lo, hi, n = boot_med(g.dr.values)
        fam.append(dict(family=f, tissue=g.tissue.iloc[0], n_tests=n, median_dR2=float(g.dR2.median()),
                        median_dr=m, median_dr_lo=lo, median_dr_hi=hi))
    v = r12.verdict.value_counts(); vr = r12.verdict_r.value_counts()
    fam.append(dict(family='all', tissue='leaf+kernel', n_tests=len(r12),
                    verdicts_R2=' / '.join(f'{k} {int(v.get(k, 0))}' for k in ('improved', 'worse', 'no clear change')),
                    verdicts_r=' / '.join(f'{k} {int(vr.get(k, 0))}' for k in ('improved', 'worse', 'no clear change'))))
    return r12, pd.DataFrame(fam)


def step18(inp, W, pos):
    D = json.load(gzip.open(os.path.join(inp, 'arms_step18.json.gz'), 'rt'))
    arms, pairs, em = D['arms'], D['pairs'], pd.DataFrame(D['evidence_matrix'])
    for c in ('dR2', 'dR2_lo', 'dR2_hi'):
        em[c] = pd.to_numeric(em[c])
    for c in ('verdict_pm002', 'verdict_r12'):
        em[c] = em[c].replace(VERDICT)
    out = []
    for row, pr in zip(em.itertuples(), pairs):
        assert row.id == pr['id']
        a, b = arms[pr['A']], arms[pr['B']]; t = row.tissue
        ia = np.array([pos[t][l] for l in a['line']]); ib = np.array([pos[t][l] for l in b['line']])
        o = np.argsort(ia); ia = ia[o]; y = np.array(a['y'])[o]; pa = np.array(a['p'], float)[o]
        ob = np.argsort(ib); assert np.array_equal(ib[ob], ia)
        pb = np.array(b['p'], float)[ob]; assert np.allclose(np.array(b['y'])[ob], y)
        P = np.column_stack([pa, pb]); rA, R2A = r_and_R2(y, pa); rB, R2B = r_and_R2(y, pb)
        w = np.asarray(W[t][:, ia], float)
        br = np.vstack([wr(w[s:s + 2500], y, P) for s in range(0, w.shape[0], 2500)])
        b2 = np.vstack([wr2(w[s:s + 2500], y, P) for s in range(0, w.shape[0], 2500)])
        d_r = br[:, 0] - br[:, 1]; d_2 = b2[:, 0] - b2[:, 1]; B = len(d_r)
        out.append(dict(id=row.id, test_type=row.test_type, family=row.family, tissue=t, target=row.target,
                        scheme=row.scheme, module=row.module, R2_A=R2A, R2_B=R2B, dR2=R2A - R2B, r_A=rA, r_B=rB,
                        dr=rA - rB, dR2_lo=np.quantile(d_2, .025), dR2_hi=np.quantile(d_2, .975),
                        dr_lo=np.quantile(d_r, .025), dr_hi=np.quantile(d_r, .975),
                        p_r=(np.sum(d_r <= 0) + 1) / (B + 1), p_R2=(np.sum(d_2 <= 0) + 1) / (B + 1), n=len(y)))
    o18 = pd.DataFrame(out).merge(em[['id', 'dR2', 'dR2_lo', 'dR2_hi', 'verdict_pm002', 'verdict_r12']].rename(
        columns={'dR2': 'dR2_matrix', 'dR2_lo': 'lo_m', 'dR2_hi': 'hi_m', 'verdict_pm002': 'verdict_R2_margin_0.02',
                 'verdict_r12': 'verdict_R2'}), on='id')
    o18['worse_R2'] = o18.dR2_hi < 0; o18['worse_r'] = o18.dr_hi < 0
    o18['better_R2'] = o18.dR2_lo > 0; o18['better_r'] = o18.dr_lo > 0
    o18['p_holm_r'] = np.nan
    for _, g in o18.groupby('family'):
        o18.loc[g.index, 'p_holm_r'] = holm(g.p_r.values)

    def verdict(x):
        if x.p_holm_r < .05 and x.dr >= .01 and x.dr_lo > 0:
            return 'improved'
        if x.dr_hi < 0:
            return 'worse'
        return 'no clear change'
    o18['verdict_r'] = o18.apply(verdict, axis=1)
    summ = []
    g = o18[o18.test_type == 'P1']
    summ.append(dict(item='full sub-model vs reference (all classes)', n_tests=len(g),
                     verdict_R2=g['verdict_R2'].value_counts().to_dict(), verdict_r=g.verdict_r.value_counts().to_dict(),
                     improved_r_by_family=g[g.verdict_r == 'improved'].family.value_counts().to_dict()))
    for fam_, gg in g.groupby('family'):
        summ.append(dict(item='full sub-model vs reference | ' + fam_, n_tests=len(gg),
                         n_worse_R2=int(gg.worse_R2.sum()), n_worse_r=int(gg.worse_r.sum()),
                         median_dR2=float(gg.dR2.median()), median_dr=float(gg.dr.median())))
    for m_ in ('M_T', 'M_nonlin', 'M_Gext', 'M_fam', 'M_GWAS'):
        gg = o18[o18.module == m_]
        summ.append(dict(item='module ablation ' + m_, n_tests=len(gg), median_dR2=float(gg.dR2.median()), mean_dR2=float(gg.dR2.mean()),
                         median_dr=float(gg.dr.median()), n_worse_R2=int(gg.worse_R2.sum()), n_worse_r=int(gg.worse_r.sum()),
                         n_better_R2=int(gg.better_R2.sum()), n_better_r=int(gg.better_r.sum())))
    return o18, pd.DataFrame(summ)


def inner_optimism(inp):
    io = pd.read_csv(os.path.join(inp, 'inner_outer_units.csv'))
    for c in ('mean_inner_loss', 'outer_R2'):
        io[c] = pd.to_numeric(io[c], errors='coerce')
    io = io.dropna(subset=['mean_inner_loss', 'outer_R2'])
    io['optimism'] = (1 - io.mean_inner_loss) - io.outer_R2
    fam = io.groupby(['tissue', 'family']).agg(opt=('optimism', 'median'), outer=('outer_R2', 'median'),
                                               n=('optimism', 'size')).round(3).reset_index()
    rho = io.groupby(['tissue', 'target', 'scheme', 'label', 'outer'])[['mean_inner_loss', 'outer_R2']].apply(
        lambda d: spearmanr(d.mean_inner_loss, d.outer_R2)[0] if len(d) > 5 else np.nan).dropna()
    rk = pd.DataFrame([dict(n_units=len(io), n_folds=len(rho), median_spearman=float(rho.median()),
                            share_folds_opposite=float((rho > 0).mean()))])
    return fam, rk


def main(inp, out):
    os.makedirs(out, exist_ok=True)
    W = {t: np.load(os.path.join(inp, f'bootstrap_weights_{t}.npy'), mmap_mode='r') for t in ('leaf', 'kernel')}
    coh = {t: json.load(open(os.path.join(inp, f'cohort_ids_{t}.json'))) for t in ('leaf', 'kernel')}
    pos = {t: {l: i for i, l in enumerate(v)} for t, v in coh.items()}
    a, b = step12(inp, W)
    a.to_csv(os.path.join(out, 'S11a_step12_tests.csv'), index=False)
    b.to_csv(os.path.join(out, 'S11b_step12_family_medians.csv'), index=False)
    c, d = step18(inp, W, pos)
    c.to_csv(os.path.join(out, 'S12a_step18_tests.csv'), index=False)
    d.to_csv(os.path.join(out, 'S12c_step18_summaries.csv'), index=False)
    mc = pd.read_csv(os.path.join(inp, 'module_contributions.csv'))
    for col in [c for c in mc.columns if 'verdict' in c]:
        mc[col] = mc[col].replace(VERDICT)
    mc.columns = [c.replace('_r12', '_R2') for c in mc.columns]
    mc.to_csv(os.path.join(out, 'S12b_module_contributions.csv'), index=False)
    e, f = inner_optimism(inp)
    e.to_csv(os.path.join(out, 'S13a_inner_optimism.csv'), index=False)
    f.to_csv(os.path.join(out, 'S13b_rank_agreement.csv'), index=False)
    print(b.to_string()); print(d.to_string()); print(f.to_string())


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
