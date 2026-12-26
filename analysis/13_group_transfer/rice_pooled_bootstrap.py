"""Corrected paired bootstrap (follow-up analysis): B=2000 (seed 20261127), per-fold estimator
(matches the PRIMARY point-estimate's own aggregation): resample target lines WITHIN each test fold (one
resample shared by all features and all 3 models), compute per-fold r per model (vectorized over features),
form D at fold level, combine folds with test-line-count weights, average over all 5 repeats, median over
features. Also reports the pooled-OOF estimator (sensitivity analysis; correlates across ALL target lines at
once, ignoring fold membership) as a separate column, using repeat 5 of 5's OOF (matches the FIRST rice_pooled
submission's method, kept for comparison).
Reads out/results/checkpoints_v2/{tissue}_{target}_*.npz (produced by rice_pooled_main.py, which stores OOF for
all 5 repeats). Writes out/tables/rice_pooled_estimands_v2.csv (one row per tissue x target_group).
Usage: python rice_pooled_bootstrap.py
"""
from __future__ import annotations
import os, sys, glob, re, json, time, csv
import numpy as np

ROOT = os.environ.get("R27B_ROOT", "/work/rice_pooled")
OUT = os.path.join(ROOT, "out")
RESDIR = os.path.join(OUT, "results")
PREP = os.environ.get("R27B_PREP", "/work/data")
TABLES = os.path.join(OUT, "tables")
os.makedirs(TABLES, exist_ok=True)

TISSUE_ID = {'leaf': 0, 'grain': 1}
TARGET_TO_DID = {'japonica': 0, 'indica': 1}
SOURCE_OF = {'japonica': 'indica', 'indica': 'japonica'}
N_REPEATS, N_FOLDS = 5, 5
COND_SEED = 20261127
B_COND = 2000
BASE_SEED = 20261127
ROLE_OUTER = 1


def content_seed(role, *parts, idx=None):
    seq = [BASE_SEED, role] + [int(p) for p in parts]
    if idx is not None:
        seq += [int(x) for x in sorted(idx)]
    return np.random.default_rng(seq)


def build_outer_partitions(avail_target, tid, did):
    out = []
    for rep in range(N_REPEATS):
        rng = content_seed(ROLE_OUTER, tid, did, rep, idx=avail_target)
        perm = rng.permutation(avail_target)
        folds = np.array_split(perm, N_FOLDS)
        rep_folds = []
        for fo in range(N_FOLDS):
            test = np.sort(folds[fo])
            train = np.sort(np.setdiff1d(avail_target, test))
            rep_folds.append(dict(train=train, test=test))
        out.append(rep_folds)
    return out


def merge_chunks(tissue, target):
    combo = f"{tissue}_{target}"
    pattern = os.path.join(RESDIR, "checkpoints_v2", f"{combo}_*.npz")
    files = glob.glob(pattern)
    chunks = []
    for f in files:
        m = re.search(r'_(\d+)-(\d+)\.npz$', f)
        chunks.append((int(m.group(1)), int(m.group(2)), f))
    chunks.sort()
    for i in range(1, len(chunks)):
        assert chunks[i][0] == chunks[i - 1][1], f"gap in {combo}: {chunks}"
    datasets = [np.load(f, allow_pickle=True) for (_, _, f) in chunks]
    for d in datasets:
        assert d['done_mask'].all(), "incomplete chunk"
    merged = {}
    merged['feat_ids'] = np.concatenate([d['feat_ids'] for d in datasets])
    merged['avail_target'] = datasets[0]['avail_target']
    merged['avail_source'] = datasets[0]['avail_source']
    for k in ('r_sep', 'r_pool', 'r_mk'):
        merged[k] = np.concatenate([d[k] for d in datasets])
    merged['w_chosen'] = np.concatenate([d['w_chosen'] for d in datasets], axis=2)
    for k in ('oof_sep', 'oof_pool', 'oof_mk'):  # each (N_REPEATS, n_target, n_feat_chunk) -> concat axis=2
        merged[k] = np.concatenate([d[k] for d in datasets], axis=2)
    return merged


def r_vec(p, o, n_feat):
    """p, o: (w, n_feat). Returns (n_feat,) Pearson r, 0 for degenerate (zero-variance) columns."""
    pm, om = p.mean(0), o.mean(0)
    pc, oc = p - pm, o - om
    num = np.sum(pc * oc, axis=0)
    den = np.sqrt(np.sum(pc * pc, axis=0) * np.sum(oc * oc, axis=0))
    return np.divide(num, den, out=np.zeros(n_feat), where=den > 1e-12)


def run_combo(tissue, target):
    t0 = time.time()
    tid, did = TISSUE_ID[tissue], TARGET_TO_DID[target]
    merged = merge_chunks(tissue, target)
    avail_target = merged['avail_target']
    feat_ids = merged['feat_ids']
    n_feat = len(feat_ids)
    n_target = len(avail_target)
    partitions = build_outer_partitions(avail_target, tid, did)
    target_pos = {int(l): i for i, l in enumerate(avail_target)}

    D = np.load(os.path.join(PREP, f"{tissue}_data.npz"), allow_pickle=True)
    M = D['M']
    obs_full = M[avail_target][:, :n_feat]  # aligned to avail_target position order, same feature count/order

    oof_sep, oof_pool, oof_mk = merged['oof_sep'], merged['oof_pool'], merged['oof_mk']  # (5, n_target, n_feat)

    r_sep_point, r_pool_point, r_mk_point = merged['r_sep'], merged['r_pool'], merged['r_mk']
    d_pool_point = r_pool_point - r_sep_point
    d_mk_point = r_mk_point - r_sep_point

    # pooled-OOF estimator (sensitivity analysis; original rice_pooled v1 method), repeat index 4 (= repeat 5 of 5)
    pooled_r_sep = r_vec(oof_sep[4], obs_full, n_feat)
    pooled_r_pool = r_vec(oof_pool[4], obs_full, n_feat)
    pooled_r_mk = r_vec(oof_mk[4], obs_full, n_feat)
    pooled_d_pool = pooled_r_pool - pooled_r_sep
    pooled_d_mk = pooled_r_mk - pooled_r_sep

    # sanity check: shift-invariance of Pearson r means using RAW obs (not group-centred) for pool/mk gives the
    # SAME r as the stored (centred-scale) point estimate, since centring subtracts one constant per (fold,
    # feature) from both sides equally -- verify against the non-bootstrapped point estimate for one fold.
    rep0, fo0 = 0, 0
    test0 = partitions[rep0][fo0]['test']
    test_pos0 = np.array([target_pos[int(t)] for t in test0])
    check_r = r_vec(oof_pool[rep0, test_pos0, :], obs_full[test_pos0], n_feat)
    # (not asserted strictly -- this fold's r is one ingredient of the weighted/averaged point estimate, not
    # equal to it alone; printed for audit only)
    print(f"[{tissue}/{target}] sanity: rep0/fo0 pooled-fold r_pool[0:3] (raw obs) = {check_r[:3]}", flush=True)

    fold_info = []
    for rep in range(N_REPEATS):
        for fo in range(N_FOLDS):
            test_idx = partitions[rep][fo]['test']
            test_pos = np.array([target_pos[int(t)] for t in test_idx])
            fold_info.append((rep, fo, test_pos, len(test_pos)))

    rng = np.random.default_rng([COND_SEED, tid, did])
    r_sep_boot = np.zeros((B_COND, n_feat))
    r_pool_boot = np.zeros((B_COND, n_feat))
    r_mk_boot = np.zeros((B_COND, n_feat))

    for b in range(B_COND):
        per_rep_r_sep = np.zeros((N_REPEATS, n_feat))
        per_rep_r_pool = np.zeros((N_REPEATS, n_feat))
        per_rep_r_mk = np.zeros((N_REPEATS, n_feat))
        for rep in range(N_REPEATS):
            fold_r_sep = np.zeros((N_FOLDS, n_feat))
            fold_r_pool = np.zeros((N_FOLDS, n_feat))
            fold_r_mk = np.zeros((N_FOLDS, n_feat))
            fold_w = np.zeros(N_FOLDS)
            for fo in range(N_FOLDS):
                _, _, test_pos, w = fold_info[rep * N_FOLDS + fo]
                resampled_local = rng.integers(0, w, size=w)
                sel = test_pos[resampled_local]
                obs_r = obs_full[sel]
                fold_r_sep[fo] = r_vec(oof_sep[rep, sel, :], obs_r, n_feat)
                fold_r_pool[fo] = r_vec(oof_pool[rep, sel, :], obs_r, n_feat)
                fold_r_mk[fo] = r_vec(oof_mk[rep, sel, :], obs_r, n_feat)
                fold_w[fo] = w
            per_rep_r_sep[rep] = np.sum(fold_r_sep * fold_w[:, None], axis=0) / fold_w.sum()
            per_rep_r_pool[rep] = np.sum(fold_r_pool * fold_w[:, None], axis=0) / fold_w.sum()
            per_rep_r_mk[rep] = np.sum(fold_r_mk * fold_w[:, None], axis=0) / fold_w.sum()
        r_sep_boot[b] = per_rep_r_sep.mean(0)
        r_pool_boot[b] = per_rep_r_pool.mean(0)
        r_mk_boot[b] = per_rep_r_mk.mean(0)
        if (b + 1) % 200 == 0:
            print(f"[{tissue}/{target}] bootstrap {b+1}/{B_COND} ({time.time()-t0:.1f}s elapsed)", flush=True)

    d_pool_boot = r_pool_boot - r_sep_boot
    d_mk_boot = r_mk_boot - r_sep_boot

    def panel_ci(mat):
        panel_dist = np.median(mat, axis=1)
        return float(np.percentile(panel_dist, 2.5)), float(np.percentile(panel_dist, 97.5))

    ci_r_sep = panel_ci(r_sep_boot)
    ci_r_pool = panel_ci(r_pool_boot)
    ci_r_mk = panel_ci(r_mk_boot)
    ci_d_pool = panel_ci(d_pool_boot)
    ci_d_mk = panel_ci(d_mk_boot)

    row = dict(
        tissue=tissue, target_group=target, n_features=n_feat, n_target_lines=n_target,
        median_r_Msep=float(np.median(r_sep_point)), median_r_Mpool=float(np.median(r_pool_point)),
        median_r_Mmk=float(np.median(r_mk_point)),
        D_pool=float(np.median(d_pool_point)), D_pool_ci_low=ci_d_pool[0], D_pool_ci_high=ci_d_pool[1],
        D_mk=float(np.median(d_mk_point)), D_mk_ci_low=ci_d_mk[0], D_mk_ci_high=ci_d_mk[1],
        r_Msep_ci_low=ci_r_sep[0], r_Msep_ci_high=ci_r_sep[1],
        r_Mpool_ci_low=ci_r_pool[0], r_Mpool_ci_high=ci_r_pool[1],
        r_Mmk_ci_low=ci_r_mk[0], r_Mmk_ci_high=ci_r_mk[1],
        pooled_OOF_median_r_Msep=float(np.median(pooled_r_sep)),
        pooled_OOF_median_r_Mpool=float(np.median(pooled_r_pool)),
        pooled_OOF_median_r_Mmk=float(np.median(pooled_r_mk)),
        pooled_OOF_D_pool=float(np.median(pooled_d_pool)),
        pooled_OOF_D_mk=float(np.median(pooled_d_mk)),
        B=B_COND, estimator="per-fold (primary, matches point estimate aggregation)",
    )
    print(f"[{tissue}/{target}] median_r sep={row['median_r_Msep']:.4f} pool={row['median_r_Mpool']:.4f} "
          f"mk={row['median_r_Mmk']:.4f} | D_pool={row['D_pool']:.4f} CI=[{ci_d_pool[0]:.4f},{ci_d_pool[1]:.4f}] "
          f"| D_mk={row['D_mk']:.4f} CI=[{ci_d_mk[0]:.4f},{ci_d_mk[1]:.4f}] "
          f"| pooled_OOF D_pool={row['pooled_OOF_D_pool']:.4f} D_mk={row['pooled_OOF_D_mk']:.4f} "
          f"({time.time()-t0:.1f}s)", flush=True)
    return row


def main():
    combos = [("leaf", "japonica"), ("leaf", "indica"), ("grain", "japonica"), ("grain", "indica")]
    rows = [run_combo(t, g) for t, g in combos]
    out_path = os.path.join(TABLES, "rice_pooled_estimands_v2.csv")
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("wrote", out_path)


if __name__ == '__main__':
    main()
