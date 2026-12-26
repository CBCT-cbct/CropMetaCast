"""Refit bootstrap (protocol section 5, primary intervals): B outer resamples (seed 20261129); each
resamples source+target lines WITH REPLACEMENT within group (one resample shared by all features), rebuilds
partitions/subsamples with the fixed seeds (20261127) applied to the resampled index (duplicate copies of a
line are kept in the same fold via rc.make_partitions' group-aware, size-balanced folding -- unchanged cv_core
code), refits G for S0 and S2 with 2 repeats x 5 subsamples/fold, and recomputes the panel median C1, r(S0),
r(S2) for that resample. Percentile 95% CI over B resamples.
Usage: python transfer_bootstrap.py <tissue> <direction> <b_start> <b_end>
"""
from __future__ import annotations
import os, sys, json, time
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import transfer_lib as L
import cv_core as rc  # unchanged fixed module (make_partitions, used here for the group-aware outer fold)

ROOT = os.environ.get("R27_ROOT", "work/rice_transfer")
OUT = os.path.join(ROOT, "out")
PREP = os.environ.get("R27_PREP", os.path.join(OUT, "prepared"))
GENO_DOSAGE = os.environ.get("R27_GENO_DOSAGE", "data/cubic/external/r25_rice_search/geno529/geno529_dosage_int8.npy")
RESDIR = os.path.join(OUT, "results")
BOOTDIR = os.path.join(OUT, "results", "bootstrap")
os.makedirs(BOOTDIR, exist_ok=True)

TISSUE_ID = {'leaf': 0, 'grain': 1}
DIR_ID = {'ind2jap': 0, 'jap2ind': 1}
N_REPEATS_BOOT, N_FOLDS_BOOT, N_SUB_BOOT = 2, 5, 5

_JOB_TAG = None


def log_status(msg):
    tag = _JOB_TAG or f"pid{os.getpid()}"
    path = os.path.join(OUT, f"status_boot_{tag}.json")
    s = {}
    if os.path.exists(path):
        try:
            s = json.load(open(path, encoding='utf-8'))
        except Exception:
            s = {}
    s.setdefault('log', [])
    s['log'].append(dict(t=time.strftime('%Y-%m-%dT%H:%M:%S'), msg=msg))
    s['log'] = s['log'][-300:]
    s['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    tmp = path + f'.{os.getpid()}.tmp'
    json.dump(s, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    print(msg, flush=True)


def load_tissue(tissue):
    d = np.load(os.path.join(PREP, f"{tissue}_data.npz"), allow_pickle=True)
    dosage = np.load(GENO_DOSAGE)
    K, n_markers = L.build_K(dosage, d['geno_rows'])
    return dict(M=d['M'], groups=d['groups'], K=K, feat_ids=d['feat_ids'])


def fold_metrics_r(pred, obs):
    r, deg = L.pearson_r(pred, obs)
    return r


def one_bootstrap(tid, did, b, M, K, avail_target, avail_source, n_feat):
    n_t, n_s = len(avail_target), len(avail_source)
    rng = np.random.default_rng([L.BOOT_SEED, tid, did, b])
    counts_t = np.bincount(rng.integers(0, n_t, size=n_t), minlength=n_t)
    counts_s = np.bincount(rng.integers(0, n_s, size=n_s), minlength=n_s)
    expanded_target = np.repeat(avail_target, counts_t)
    group_id_target = np.repeat(np.arange(n_t), counts_t)
    expanded_source = np.repeat(avail_source, counts_s)

    # build the 2 x 5 fold plan (group-aware: all copies of a line stay in the same fold)
    fold_plan = []
    for rep in range(N_REPEATS_BOOT):
        seed_val = int(L.content_seed(L.ROLE_OUTER_BOOT, tid, did, rep, idx=expanded_target)
                        .integers(0, 2**31 - 1))
        parts = rc.make_partitions(len(expanded_target), seed_val, groups=group_id_target,
                                    n_outer=N_FOLDS_BOOT, n_inner=3)
        for fo, p in enumerate(parts):
            train = expanded_target[p['train']]
            test = expanded_target[p['test']]
            fold_plan.append(dict(rep=rep, fo=fo, train=train, test=test))

    min_train = min(len(p['train']) for p in fold_plan)
    n_star_b = int(min(len(expanded_source), min_train))

    # subsample draws per fold instance (content-seeded; positional / duplicate-safe via subsample() below)
    def subsample_dupsafe(pool, n_draw, role, *parts):
        rng_ = L.content_seed(role, *parts, idx=pool)
        if n_draw >= len(pool):
            return pool.copy()
        pos = rng_.choice(len(pool), size=n_draw, replace=False)
        return pool[pos]

    r_S0_feat = np.zeros(n_feat); r_S2_feat = np.zeros(n_feat)
    w_S0_rep = {rep: [] for rep in range(N_REPEATS_BOOT)}
    acc = {s: {} for s in ('S0', 'S2')}  # (scheme) -> (rep,fo) -> list of per-subsample r per feature, + weight

    for plan in fold_plan:
        rep, fo, train, test = plan['rep'], plan['fo'], plan['train'], plan['test']
        w = len(test)
        s0_draws = [subsample_dupsafe(train, n_star_b, L.ROLE_S0, tid, did, b, rep, fo, d) for d in range(N_SUB_BOOT)]
        s2_draws = [subsample_dupsafe(expanded_source, n_star_b, L.ROLE_S2, tid, did, b, rep, fo, d) for d in range(N_SUB_BOOT)]
        cache_s0 = [L.KernelCache(K, L.inner_levels_dupsafe(strain, 3, extra_role=1000 + d) + [(strain, test)])
                    for d, strain in enumerate(s0_draws)]
        cache_s2 = [L.KernelCache(K, L.inner_levels_dupsafe(strain, 3, extra_role=2000 + d) + [(strain, test)])
                    for d, strain in enumerate(s2_draws)]

        r0_per_feat_per_draw = np.zeros((N_SUB_BOOT, n_feat))
        r2_per_feat_per_draw = np.zeros((N_SUB_BOOT, n_feat))
        for j in range(n_feat):
            y = M[:, j]

            def lf(a, c):
                return y[a], y[c]
            for d, cc in enumerate(cache_s0):
                p0 = L.tune_predict_g(cc.levels, lf, cc)['pred']
                r0_per_feat_per_draw[d, j] = fold_metrics_r(p0, y[test])
            for d, cc in enumerate(cache_s2):
                p2 = L.tune_predict_g(cc.levels, lf, cc)['pred']
                r2_per_feat_per_draw[d, j] = fold_metrics_r(p2, y[test])
        acc['S0'][(rep, fo)] = (r0_per_feat_per_draw.mean(axis=0), w)   # mean over subsamples, per feature
        acc['S2'][(rep, fo)] = (r2_per_feat_per_draw.mean(axis=0), w)

    for j in range(n_feat):
        for scheme, store in (('S0', r_S0_feat), ('S2', r_S2_feat)):
            per_rep = []
            for rep in range(N_REPEATS_BOOT):
                fvals = np.array([acc[scheme][(rep, fo)][0][j] for fo in range(N_FOLDS_BOOT)])
                ws = np.array([acc[scheme][(rep, fo)][1] for fo in range(N_FOLDS_BOOT)])
                per_rep.append(L.weighted_combine_over_folds(fvals, ws))
            store[j] = float(np.mean(per_rep))

    return r_S0_feat, r_S2_feat, n_star_b


def run(tissue, direction, b_start, b_end):
    global _JOB_TAG
    tid, did = TISSUE_ID[tissue], DIR_ID[direction]
    D = load_tissue(tissue)
    M, groups, K = D['M'], D['groups'], D['K']
    n_feat = M.shape[1]
    source_name, target_name = ('indica', 'japonica') if direction == 'ind2jap' else ('japonica', 'indica')
    avail_target = np.flatnonzero(groups == target_name)
    avail_source = np.flatnonzero(groups == source_name)

    ckpt_dir = os.path.join(BOOTDIR, "checkpoints", f"{tissue}_{direction}")
    os.makedirs(ckpt_dir, exist_ok=True)

    out_rows = []
    n_resumed = 0
    t0 = time.time()
    for b in range(b_start, b_end):
        ckpt_path = os.path.join(ckpt_dir, f"b_{b}.json")
        if os.path.exists(ckpt_path):
            row = json.load(open(ckpt_path, encoding='utf-8'))
            n_resumed += 1
        else:
            r_S0, r_S2, n_star_b = one_bootstrap(tid, did, b, M, K, avail_target, avail_source, n_feat)
            C1 = r_S2 - r_S0
            row = dict(b=b, median_C1=float(np.median(C1)), median_rS0=float(np.median(r_S0)),
                       median_rS2=float(np.median(r_S2)), n_star_b=n_star_b)
            tmp_ckpt = ckpt_path + '.tmp'
            json.dump(row, open(tmp_ckpt, 'w', encoding='utf-8'))
            os.replace(tmp_ckpt, ckpt_path)
        out_rows.append(row)
        done = b - b_start + 1
        if done % 5 == 0 or b == b_end - 1:
            dt = time.time() - t0
            log_status(f"[{tissue}/{direction}] bootstrap {done}/{b_end-b_start} (b={b}) done "
                       f"({n_resumed} resumed so far; {dt:.1f}s elapsed)")

    out_path = os.path.join(BOOTDIR, f"{tissue}_{direction}_boot_{b_start}-{b_end}.json")
    tmp = out_path + '.tmp'
    json.dump(dict(tissue=tissue, direction=direction, b_start=b_start, b_end=b_end, rows=out_rows),
               open(tmp, 'w', encoding='utf-8'), indent=1)
    os.replace(tmp, out_path)
    log_status(f"[{tissue}/{direction}] saved {out_path} ({n_resumed} resumed from checkpoint)")


if __name__ == '__main__':
    tissue, direction = sys.argv[1], sys.argv[2]
    b_start, b_end = int(sys.argv[3]), int(sys.argv[4])
    _JOB_TAG = f"{tissue}_{direction}_{b_start}-{b_end}"
    run(tissue, direction, b_start, b_end)
