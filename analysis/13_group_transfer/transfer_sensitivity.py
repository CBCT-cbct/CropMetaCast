"""Sensitivities (protocol section 6): heading-date (HD) covariate adjustment and common-support
restriction (grain, and leaf for comparison), and the grain per-year (2012 vs 2013) sensitivity. These are
explicitly "reported as sensitivity" (not primary estimands); to keep them tractable they reuse the SAME
reduced G-arm structure already used for the refit bootstrap and SIM (2 repeats x 5 subsamples for S0 and S2,
engineering choice, logged as a deviation) rather than the full main-analysis grid (5 repeats, 5/20
subsamples).
Usage: python transfer_sensitivity.py <tissue> <direction> <which>   which in {hd_covariate, hd_common_support,
grain_year2012, grain_year2013} (the grain_year* options apply to tissue=grain only)
"""
from __future__ import annotations
import os, sys, json, time
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import transfer_lib as L
import cv_core as rc

ROOT = os.environ.get("R27_ROOT", "work/rice_transfer")
OUT = os.path.join(ROOT, "out")
PREP = os.environ.get("R27_PREP", os.path.join(OUT, "prepared"))
TABLES = os.path.join(OUT, "tables")
os.makedirs(TABLES, exist_ok=True)
SEARCH = "data/cubic/external/r25_rice_search"
LEAFDIR = "data/cubic/external/step18/r21c_downloads/root/rice_chen2014"
GENO_DOSAGE = os.environ.get("R27_GENO_DOSAGE", os.path.join(SEARCH, "geno529", "geno529_dosage_int8.npy"))
PHENOS_CSV = os.environ.get("R27_PHENOS_CSV", os.path.join(PREP, "ricevarmap_phenos_529.csv"))
GRAIN_SRC = os.environ.get("R27_GRAIN_SRC", os.path.join(PREP, "grain_src"))

TISSUE_ID = {'leaf': 0, 'grain': 1}
DIR_ID = {'ind2jap': 0, 'jap2ind': 1}
N_REPEATS_SENS, N_FOLDS, N_SUB_SENS = 2, 5, 5


def load_tissue(tissue):
    d = np.load(os.path.join(PREP, f"{tissue}_data.npz"), allow_pickle=True)
    dosage = np.load(GENO_DOSAGE)
    K, n_markers = L.build_K(dosage, d['geno_rows'])
    return dict(M=d['M'], groups=d['groups'], K=K, geno_rows=d['geno_rows'], feat_ids=d['feat_ids'], ids=d['ids'])


def load_heading_date(ids):
    phenos = pd.read_csv(PHENOS_CSV)
    hd_map = dict(zip(phenos['id_name'], phenos['Heading_date']))
    return np.array([hd_map.get(i, np.nan) for i in ids], float)


def load_grain_year_matrices():
    """Recomputes mean2012/mean2013 (not persisted in the step-0 checkpoint, which only kept the primary
    equal-weight-of-years average) directly from the fixed source files."""
    sheets = {}
    csv_paths = {sn: os.path.join(GRAIN_SRC, f"ncomms12767-s4_{sn}.csv")
                 for sn in ('2012-rep1', '2012-rep2', '2013-rep1', '2013-rep2')}
    if all(os.path.exists(p) for p in csv_paths.values()):
        for sn, p in csv_paths.items():
            sheets[sn] = pd.read_csv(p)
    else:
        path = os.path.join(GRAIN_SRC, 'ncomms12767-s4.xlsx')
        sheets['2012-rep1'] = pd.read_excel(path, sheet_name='2012-rep1', header=1, engine='openpyxl')
        for sn in ('2012-rep2', '2013-rep1', '2013-rep2'):
            sheets[sn] = pd.read_excel(path, sheet_name=sn, header=0, engine='openpyxl')
    ids = sheets['2012-rep1']['ID'].values
    feat_cols = [c for c in sheets['2012-rep1'].columns if c != 'ID']
    arrs = {sn: sheets[sn][feat_cols].to_numpy(float) for sn in sheets}
    year2012 = np.stack([arrs['2012-rep1'], arrs['2012-rep2']], 0)
    year2013 = np.stack([arrs['2013-rep1'], arrs['2013-rep2']], 0)
    with np.errstate(invalid='ignore'):
        mean2012 = np.nanmean(year2012, axis=0)
        mean2013 = np.nanmean(year2013, axis=0)
    mean2012[np.all(np.isnan(year2012), axis=0)] = np.nan
    mean2013[np.all(np.isnan(year2013), axis=0)] = np.nan
    return ids, np.asarray(feat_cols), mean2012, mean2013


def build_outer_partitions(avail_target, tid, did):
    out = []
    for rep in range(N_REPEATS_SENS):
        rng = L.content_seed(L.ROLE_OUTER, tid, did, rep, idx=avail_target)
        perm = rng.permutation(avail_target)
        folds = np.array_split(perm, N_FOLDS)
        rep_folds = []
        for fo in range(N_FOLDS):
            test = np.sort(folds[fo])
            train = np.sort(np.setdiff1d(avail_target, test))
            rep_folds.append(dict(train=train, test=test))
        out.append(rep_folds)
    return out


def subsample(idx_pool, n_draw, role, *parts):
    rng = L.content_seed(role, *parts, idx=idx_pool)
    if n_draw >= len(idx_pool):
        return np.sort(idx_pool)
    return np.sort(rng.choice(idx_pool, size=n_draw, replace=False))


def panel_c1(K, partitions, avail_source, n_star, Y, tid, did, label_fn=None):
    """label_fn(train_idx, eval_idx, y) -> (y_train_adj, y_eval_adj_back_to_original_scale) for HD-covariate
    adjustment; default None = no adjustment (plain labels)."""
    n_feat = Y.shape[1]
    c1 = np.full(n_feat, np.nan)
    for j in range(n_feat):
        y = Y[:, j]
        if not np.isfinite(y).all():
            continue
        fold_r0, fold_r2, fold_w = [], [], []
        for rep in range(N_REPEATS_SENS):
            for fo in range(N_FOLDS):
                train, test = partitions[rep][fo]['train'], partitions[rep][fo]['test']
                s0_draws = [subsample(train, n_star, L.ROLE_S0, tid, did, rep, fo, d) for d in range(N_SUB_SENS)]
                s2_draws = [subsample(avail_source, n_star, L.ROLE_S2, tid, did, rep, fo, d) for d in range(N_SUB_SENS)]

                def fit_one(strain, role_extra):
                    levels = L.inner_levels(strain, 3, extra_role=role_extra) + [(strain, test)]
                    cache = L.KernelCache(K, levels)
                    if label_fn is None:
                        def lf(a, b):
                            return y[a], y[b]
                    else:
                        def lf(a, b):
                            return label_fn(a, b, y)
                    pred = L.tune_predict_g(levels, lf, cache)['pred']
                    return pred
                r0s = [L.pearson_r(fit_one(s, 100 + d), y[test])[0] for d, s in enumerate(s0_draws)]
                r2s = [L.pearson_r(fit_one(s, 200 + d), y[test])[0] for d, s in enumerate(s2_draws)]
                fold_r0.append(np.mean(r0s)); fold_r2.append(np.mean(r2s)); fold_w.append(len(test))
        fold_r0, fold_r2, fold_w = np.array(fold_r0), np.array(fold_r2), np.array(fold_w)
        per_rep0, per_rep2 = [], []
        for r in range(N_REPEATS_SENS):
            sl = slice(r * N_FOLDS, (r + 1) * N_FOLDS)
            per_rep0.append(np.sum(fold_r0[sl] * fold_w[sl]) / np.sum(fold_w[sl]))
            per_rep2.append(np.sum(fold_r2[sl] * fold_w[sl]) / np.sum(fold_w[sl]))
        c1[j] = float(np.mean(per_rep2) - np.mean(per_rep0))
    return c1


def make_hd_covariate_label_fn(hd):
    """G with heading date as a fixed covariate fitted in the training set: residualise y on intercept+HD
    (training-standardised) via rc.ols_residual_labels (unchanged cv_core), feed the RESIDUAL to the G arm,
    and the per-fold r is then evaluated against the ORIGINAL y using pred = G(residual) + HD-linear-part.
    BUGFIX (caught in the first run of this path): rc.ols_residual_labels(y, X)(tr, ev) returns FULL-LENGTH
    (len(y)) arrays scattered at positions tr/ev (NaN elsewhere) -- this is a different convention from the
    lf(a, b) contract used everywhere else in transfer_lib (tune_predict_g expects arrays positionally ALIGNED to
    a/b, length len(a)/len(b), matching the default lf(a, c) = y[a], y[c]). Gathering back with full_tr[tr],
    full_ev[ev] recovers that positional alignment; without it, KernelRidgeG's internal mask/index arithmetic
    runs against a length-len(y) array sized for len(tr), raising an IndexError for any tr/ev smaller than
    len(y) (always true here, since tr/ev are always proper subsets)."""
    def label_fn(tr, ev, y):
        fn = rc.ols_residual_labels(y, hd[:, None])
        full_tr, full_ev = fn(tr, ev)
        return full_tr[tr], full_ev[ev]
    return label_fn


def run(tissue, direction, which):
    t0 = time.time()
    tid, did = TISSUE_ID[tissue], DIR_ID[direction]
    D = load_tissue(tissue)
    M, groups, K, ids = D['M'], D['groups'], D['K'], D['ids']
    source_name, target_name = ('indica', 'japonica') if direction == 'ind2jap' else ('japonica', 'indica')
    avail_target = np.flatnonzero(groups == target_name)
    avail_source = np.flatnonzero(groups == source_name)

    extra = {}
    if which == 'hd_covariate':
        hd = load_heading_date(ids)
        valid = np.isfinite(hd)
        at = np.intersect1d(avail_target, np.flatnonzero(valid))
        as_ = np.intersect1d(avail_source, np.flatnonzero(valid))
        partitions = build_outer_partitions(at, tid, did)
        min_train = min(len(partitions[r][f]['train']) for r in range(N_REPEATS_SENS) for f in range(N_FOLDS))
        n_star = int(min(len(as_), min_train))
        label_fn = make_hd_covariate_label_fn(hd)
        c1 = panel_c1(K, partitions, as_, n_star, M, tid, did, label_fn=label_fn)
        extra['n_lines_with_hd'] = int(valid.sum())
    elif which == 'hd_common_support':
        hd = load_heading_date(ids)
        ind_hd = hd[groups == 'indica']; jap_hd = hd[groups == 'japonica']
        ind_hd_f, jap_hd_f = ind_hd[np.isfinite(ind_hd)], jap_hd[np.isfinite(jap_hd)]
        lo, hi = max(ind_hd_f.min(), jap_hd_f.min()), min(ind_hd_f.max(), jap_hd_f.max())
        in_range = np.isfinite(hd) & (hd >= lo) & (hd <= hi)
        at = np.intersect1d(avail_target, np.flatnonzero(in_range))
        as_ = np.intersect1d(avail_source, np.flatnonzero(in_range))
        partitions = build_outer_partitions(at, tid, did)
        min_train = min(len(partitions[r][f]['train']) for r in range(N_REPEATS_SENS) for f in range(N_FOLDS))
        n_star = int(min(len(as_), min_train))
        c1 = panel_c1(K, partitions, as_, n_star, M, tid, did)
        extra['common_support_range'] = [float(lo), float(hi)]
        extra['n_lines_in_common_support'] = int(in_range.sum())
    elif which.startswith('grain_year'):
        assert tissue == 'grain'
        year = which.replace('grain_year', '')
        ids_g, feat_cols, mean2012, mean2013 = load_grain_year_matrices()
        assert np.array_equal(ids_g, ids), "grain line order mismatch between year matrices and main M"
        Y = mean2012 if year == '2012' else mean2013
        partitions = build_outer_partitions(avail_target, tid, did)
        min_train = min(len(partitions[r][f]['train']) for r in range(N_REPEATS_SENS) for f in range(N_FOLDS))
        n_star = int(min(len(avail_source), min_train))
        c1 = panel_c1(K, partitions, avail_source, n_star, Y, tid, did)
        extra['year'] = year
        extra['n_features_with_data'] = int(np.isfinite(Y).all(axis=0).sum())
    else:
        raise ValueError(which)

    out = dict(tissue=tissue, direction=direction, which=which,
               median_C1=float(np.nanmedian(c1)), n_features=int(np.isfinite(c1).sum()),
               c1_distribution=c1.tolist(), elapsed_s=time.time() - t0, **extra,
               label="sensitivity; not a primary estimand; covariate adjustment changes the estimand and "
                     "cannot remove confounding outside the common support")
    out_path = os.path.join(TABLES, f"sensitivity_{tissue}_{direction}_{which}.json")
    tmp = out_path + '.tmp'
    json.dump(out, open(tmp, 'w', encoding='utf-8'), indent=1)
    os.replace(tmp, out_path)
    print(f"[{tissue}/{direction}/{which}] median_C1={out['median_C1']:.4f} n_feat={out['n_features']}")
    print("saved", out_path)
    return out


if __name__ == '__main__':
    tissue, direction, which = sys.argv[1], sys.argv[2], sys.argv[3]
    run(tissue, direction, which)
