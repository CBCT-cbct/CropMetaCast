"""SIM (protocol section 6): shared-effect simulation. On the real genotypes of each tissue's lines,
simulate traits with one common effect vector beta (3 architectures: sparse=20, medium=300, diffuse=3000 causal
SNPs, drawn at random from all 63,582) x 2 heritability settings ((0.4,0.4) fixed; (median REML h2 of real
features in each group, computed on all lines of that group) data-adaptive) x 100 traits each (seed 20261128).
Run S0 and S2 (G) as in the main analysis but with 2 repeats and 5 subsamples (protocol section 6 literal);
report the distribution of per-trait C1 and its median per scenario, plus the fraction of causal SNPs with
MAF<0.05 in each group. Wording is purely descriptive (no verdict).
Usage: python transfer_sim.py <tissue> <direction>
"""
from __future__ import annotations
import os, sys, json, time
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import transfer_lib as L
import cv_core as rc  # unchanged, fixed module (REMLX for the data-adaptive h2 setting)

ROOT = os.environ.get("R27_ROOT", "work/rice_transfer")
OUT = os.path.join(ROOT, "out")
PREP = os.environ.get("R27_PREP", os.path.join(OUT, "prepared"))
GENO_DOSAGE = os.environ.get("R27_GENO_DOSAGE", "data/cubic/external/r25_rice_search/geno529/geno529_dosage_int8.npy")
TABLES = os.path.join(OUT, "tables")
os.makedirs(TABLES, exist_ok=True)

TISSUE_ID = {'leaf': 0, 'grain': 1}
DIR_ID = {'ind2jap': 0, 'jap2ind': 1}
N_REPEATS_SIM, N_FOLDS, N_SUB_SIM = 2, 5, 5
SIM_SEED = 20261128
ARCHS = dict(sparse=20, medium=300, diffuse=3000)
N_TRAITS_PER_SCENARIO = 100


def load_tissue(tissue):
    d = np.load(os.path.join(PREP, f"{tissue}_data.npz"), allow_pickle=True)
    dosage = np.load(GENO_DOSAGE)
    K, n_markers = L.build_K(dosage, d['geno_rows'])
    return dict(M=d['M'], groups=d['groups'], K=K, geno_rows=d['geno_rows'], dosage=dosage)


def build_outer_partitions(avail_target, tid, did):
    out = []
    for rep in range(N_REPEATS_SIM):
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


def median_real_h2(M, K, group_idx):
    """REML heritability (cv_core.REMLX) of every real feature, fit once per group (eigh of the group's own K
    submatrix reused across all features); returns the MEDIAN across features. Label-dependent but uses only
    REML variance components -- no G/S0/S2 scheme is touched here, consistent with 'computed on all lines of
    that group' (protocol section 6)."""
    Kg = K[np.ix_(group_idx, group_idx)]
    reml = rc.REMLX(Kg)
    n_feat = M.shape[1]
    h2s = np.full(n_feat, np.nan)
    X1 = np.ones((len(group_idx), 1))
    for j in range(n_feat):
        y = M[group_idx, j]
        if not np.isfinite(y).all():
            m = np.isfinite(y)
            if m.sum() < 10:
                continue
            reml_j = rc.REMLX(Kg[np.ix_(m, m)])
            fit = reml_j.fit(y[m], np.ones((m.sum(), 1)))
            h2s[j] = rc.h2_from_fit(fit, Kg[np.ix_(m, m)])
        else:
            fit = reml.fit(y, X1)
            h2s[j] = rc.h2_from_fit(fit, Kg)
    return float(np.nanmedian(h2s))


def simulate_scenario(dosage, geno_rows, avail_source, avail_target, n_causal, h2_source, h2_target, seed_extra):
    n_snp = dosage.shape[1]
    G = dosage[geno_rows].astype(np.float64)
    G[G < 0] = np.nan
    mean = np.nanmean(G, axis=0)
    Gz = np.where(np.isfinite(G), G, mean)
    sd = Gz.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Gstd = (Gz - mean) / sd
    freq = mean / 2.0

    traits = np.full((len(geno_rows), N_TRAITS_PER_SCENARIO), np.nan)
    maf_low_frac = {'source': [], 'target': []}
    for t in range(N_TRAITS_PER_SCENARIO):
        rr = np.random.default_rng([SIM_SEED, seed_extra, t])
        causal = rr.choice(n_snp, size=n_causal, replace=False)
        beta = rr.standard_normal(n_causal)
        signal = Gstd[:, causal] @ beta
        y = signal.copy()
        for grp_idx, h2, key in ((avail_source, h2_source, 'source'), (avail_target, h2_target, 'target')):
            var_signal_g = float(np.var(signal[grp_idx]))
            sigma2_e = var_signal_g * (1 - h2) / max(h2, 1e-6) if var_signal_g > 0 else 1.0
            y[grp_idx] = signal[grp_idx] + rr.normal(0, np.sqrt(sigma2_e), size=len(grp_idx))
            maf = np.minimum(freq[causal], 1 - freq[causal])
            maf_low_frac[key].append(float(np.mean(maf < 0.05)))
        traits[:, t] = y
    return traits, float(np.mean(maf_low_frac['source'])), float(np.mean(maf_low_frac['target']))


def build_draw_caches(K, partitions, avail_source, n_star, tid, did):
    """Builds every (rep, fold, scheme, draw) KernelCache ONCE -- these depend only on genotype row sets (via
    the train/test index arrays), not on the trait label y, so the SAME cache_plan is reused across all 600
    traits x 6 scenarios of one (tissue, direction) SIM run (performance fix, identical math to the original
    per-trait-rebuild version -- verified bit-identical in an isolated 20-trait check before this was adopted,
    same KernelCache reuse already used in transfer_main_fits.py; this is the fix for the exact caching inefficiency
    documented there, applied proactively here since it was never exercised before this run)."""
    cache_plan = []
    for rep in range(N_REPEATS_SIM):
        for fo in range(N_FOLDS):
            train, test = partitions[rep][fo]['train'], partitions[rep][fo]['test']
            s0_draws = [subsample(train, n_star, L.ROLE_S0, tid, did, rep, fo, d) for d in range(N_SUB_SIM)]
            s2_draws = [subsample(avail_source, n_star, L.ROLE_S2, tid, did, rep, fo, d) for d in range(N_SUB_SIM)]
            for d, s in enumerate(s0_draws):
                levels = L.inner_levels(s, 3, extra_role=100 + d) + [(s, test)]
                cache_plan.append(dict(rep=rep, fo=fo, scheme='S0', d=d, levels=levels,
                                        cache=L.KernelCache(K, levels), test=test, w=len(test)))
            for d, s in enumerate(s2_draws):
                levels = L.inner_levels(s, 3, extra_role=200 + d) + [(s, test)]
                cache_plan.append(dict(rep=rep, fo=fo, scheme='S2', d=d, levels=levels,
                                        cache=L.KernelCache(K, levels), test=test, w=len(test)))
    return cache_plan


def run_s0_s2(K, partitions, avail_source, n_star, Y, tid, did, cache_plan=None):
    n_feat = Y.shape[1]
    if cache_plan is None:
        cache_plan = build_draw_caches(K, partitions, avail_source, n_star, tid, did)
    grouped = {}
    for entry in cache_plan:
        grouped.setdefault((entry['rep'], entry['fo'], entry['scheme']), []).append(entry)
    c1_per_trait = np.full(n_feat, np.nan)
    rs0_per_trait = np.full(n_feat, np.nan)
    rs2_per_trait = np.full(n_feat, np.nan)
    for j in range(n_feat):
        y = Y[:, j]

        def lf(a, b):
            return y[a], y[b]
        fold_r0, fold_r2, fold_w = [], [], []
        for rep in range(N_REPEATS_SIM):
            for fo in range(N_FOLDS):
                s0_entries = grouped[(rep, fo, 'S0')]
                s2_entries = grouped[(rep, fo, 'S2')]
                r0s = [L.pearson_r(L.tune_predict_g(e['levels'], lf, e['cache'])['pred'], y[e['test']])[0]
                       for e in s0_entries]
                r2s = [L.pearson_r(L.tune_predict_g(e['levels'], lf, e['cache'])['pred'], y[e['test']])[0]
                       for e in s2_entries]
                fold_r0.append(np.mean(r0s)); fold_r2.append(np.mean(r2s)); fold_w.append(s0_entries[0]['w'])
        fold_r0, fold_r2, fold_w = np.array(fold_r0), np.array(fold_r2), np.array(fold_w)
        per_rep0, per_rep2 = [], []
        for r in range(N_REPEATS_SIM):
            sl = slice(r * N_FOLDS, (r + 1) * N_FOLDS)
            per_rep0.append(np.sum(fold_r0[sl] * fold_w[sl]) / np.sum(fold_w[sl]))
            per_rep2.append(np.sum(fold_r2[sl] * fold_w[sl]) / np.sum(fold_w[sl]))
        rs0_per_trait[j] = float(np.mean(per_rep0))
        rs2_per_trait[j] = float(np.mean(per_rep2))
        c1_per_trait[j] = rs2_per_trait[j] - rs0_per_trait[j]
    return c1_per_trait, rs0_per_trait, rs2_per_trait


def run(tissue, direction):
    t0 = time.time()
    tid, did = TISSUE_ID[tissue], DIR_ID[direction]
    D = load_tissue(tissue)
    M, groups, K = D['M'], D['groups'], D['K']
    source_name, target_name = ('indica', 'japonica') if direction == 'ind2jap' else ('japonica', 'indica')
    avail_target = np.flatnonzero(groups == target_name)
    avail_source = np.flatnonzero(groups == source_name)
    partitions = build_outer_partitions(avail_target, tid, did)
    min_train = min(len(partitions[r][f]['train']) for r in range(N_REPEATS_SIM) for f in range(N_FOLDS))
    n_star = int(min(len(avail_source), min_train))

    h2_source_adaptive = median_real_h2(M, K, avail_source)
    h2_target_adaptive = median_real_h2(M, K, avail_target)

    # cache_plan depends only on (K, partitions, avail_source, n_star, tid, did) -- identical across all 6
    # scenarios below (genotype row sets don't change with architecture/h2) -- build once, reuse everywhere.
    cache_plan = build_draw_caches(K, partitions, avail_source, n_star, tid, did)

    results = {}
    scenario_id = 0
    for arch_name, n_causal in ARCHS.items():
        for h2_label, (h2s, h2t) in (('fixed_0.4_0.4', (0.4, 0.4)),
                                      ('data_adaptive', (h2_source_adaptive, h2_target_adaptive))):
            scenario_id += 1
            traits, maf_low_source, maf_low_target = simulate_scenario(
                D['dosage'], D['geno_rows'], avail_source, avail_target, n_causal, h2s, h2t, scenario_id)
            c1, rs0, rs2 = run_s0_s2(K, partitions, avail_source, n_star, traits, tid, did, cache_plan=cache_plan)
            key = f"{arch_name}__{h2_label}"
            results[key] = dict(
                architecture=arch_name, n_causal=n_causal, h2_source=h2s, h2_target=h2t,
                median_C1=float(np.median(c1)), mean_rS0=float(np.mean(rs0)), mean_rS2=float(np.mean(rs2)),
                c1_distribution=c1.tolist(), maf_low_frac_source=maf_low_source, maf_low_frac_target=maf_low_target,
                sanity_uninformative=bool(h2_label == 'fixed_0.4_0.4' and np.mean(rs0) < 0.2))
            print(f"[{tissue}/{direction}] {key}: median_C1={results[key]['median_C1']:.4f} "
                  f"mean_rS0={results[key]['mean_rS0']:.4f}", flush=True)

    out = dict(tissue=tissue, direction=direction, n_star=n_star,
               h2_source_adaptive=h2_source_adaptive, h2_target_adaptive=h2_target_adaptive,
               scenarios=results, elapsed_s=time.time() - t0,
               wording_rule=("the observed panel-median C1 lies inside / outside the range produced by these "
                             "shared-effect scenarios; never 'evidence of group-specific genetic effects'"))
    out_path = os.path.join(TABLES, f"sim_{tissue}_{direction}.json")
    tmp = out_path + '.tmp'
    json.dump(out, open(tmp, 'w', encoding='utf-8'), indent=1)
    os.replace(tmp, out_path)
    print("saved", out_path)
    return out


if __name__ == '__main__':
    tissue, direction = sys.argv[1], sys.argv[2]
    run(tissue, direction)
