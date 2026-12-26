"""Estimands of the held-out tests: copy of heldout_run.py (release 04_heldout_lines) slope_int/topmask/auc/estimands with one
addition: only_cov=True computes the coverage bootstrap alone (used for a fast bootstrap-key search)."""
import numpy as np
MAIN_SEED = 20261120
NBOOT = 2000


def topmask(E, q):
    k = int(np.ceil(q * len(E)))
    m = np.zeros(len(E), bool)
    m[np.argsort(-E, kind='stable')[:k]] = True
    return m


def auc(score, lab):
    from scipy.stats import rankdata
    n1 = int(lab.sum()); n0 = len(lab) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    R = rankdata(score)
    return float((R[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def slope_int(o, p):
    v = np.var(p)
    s = float(np.cov(p, o, bias=True)[0, 1] / v) if v > 0 else np.nan
    return s, float(np.mean(o) - s * np.mean(p))


def estimands(d, key, boot=True, only_cov=False):
    from scipy.stats import spearmanr
    d = d[np.isfinite(d.r)]
    E, A, o, r = (d[c].to_numpy(float) for c in ('E_D', 'A1', 'R2', 'r'))
    n = len(d)
    out = dict(n_metabolites=n, median_r=float(np.median(r)), median_R2=float(np.median(o)))

    def stats_(i):
        rho = spearmanr(E[i], o[i])[0]
        s, b = slope_int(o[i], A[i])
        s0, _ = slope_int(o[i], E[i])
        hit = r[i] >= 0.3
        m = topmask(E[i], 0.25)
        return np.array([rho, s, b, s0, float(np.median(np.abs(A[i] - o[i]))), float(np.median(A[i] - o[i])),
                         float(hit[m].mean()), float(hit.mean()), float(np.median(r[i])), float(np.median(o[i]))])
    names = ['rho_ED_R2', 'A1_slope', 'A1_intercept', 'A0_slope', 'A1_MAE', 'A1_bias', 'triage_top25_share_r03', 'all_share_r03',
             'median_r', 'median_R2']
    if not only_cov:
        out.update({k: float(v) for k, v in zip(names, stats_(np.arange(n)))})
        out['triage_top25_n'] = int(topmask(E, 0.25).sum())
        out['AUC_ED_r03'] = auc(E, r >= 0.3)
        if boot and n >= 10:
            rng = np.random.default_rng([MAIN_SEED, key])
            B = np.array([stats_(rng.integers(0, n, n)) for _ in range(NBOOT)])
            for k, col in zip(names, B.T):
                out[k + '_lo'], out[k + '_hi'] = (float(x) for x in np.nanpercentile(col, [2.5, 97.5]))
    if 'cov' in d and d['cov'].notna().any():
        dc = d[d['cov'].notna()]
        cv, no = dc['cov'].to_numpy(float), dc.n_obs.to_numpy(float)
        out['coverage_pooled'] = float(np.sum(cv * no) / np.sum(no))
        out['coverage_median_per_metabolite'] = float(np.median(cv))
        out['frac_metabolites_coverage_ge_0.80'] = float(np.mean(cv >= 0.80))
        out['median_halfwidth_over_sd'] = float(dc['hw_sd'].median())
        if boot and len(dc) >= 10:
            rng = np.random.default_rng([MAIN_SEED, key, 9])
            bt = [np.sum(cv[i] * no[i]) / np.sum(no[i]) for i in (rng.integers(0, len(dc), len(dc)) for _ in range(NBOOT))]
            out['coverage_pooled_lo'], out['coverage_pooled_hi'] = (float(x) for x in np.percentile(bt, [2.5, 97.5]))
    return out
