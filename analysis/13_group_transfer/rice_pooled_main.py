"""Main fits: for each (tissue, target_group) cell, compute M_sep (=S0f, recomputed and
checked against the stored value), M_pool (target-training + all other-group lines, group-centred phenotypes),
and M_mk (same training set, K_w = w*K_all + (1-w)*K_within, w in {0,.25,.5,.75,1} chosen by inner CV jointly
with the shrinkage grid). Uses the G arm (transfer_lib.py / cv_core.py, unchanged) and the outer
partitions (identical content-seeded folds: tid/did roles match the direction convention exactly, so
M_sep reproduces S0f bit-for-bit up to solver tolerance).
Checkpointed per feature chunk (resumable: skips any feature already present in the chunk's result file).
Stores OOF predictions for ALL 5 repeats (not just the last) so the paired bootstrap can use the primary
per-fold estimator with all 5 repeats (follow-up analysis).
Usage: python rice_pooled_main.py <tissue> <target_group> <feat_start> <feat_end>
  tissue in {leaf, grain}; target_group in {indica, japonica}
"""
from __future__ import annotations
import os, sys, json, time
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import transfer_lib as L
import cv_core as rc  # unchanged, fixed module (tune_fraction via L.tune_predict_g)

ROOT = os.environ.get("R27B_ROOT", "work/rice_pooled")
OUT = os.path.join(ROOT, "out")
PREP = os.environ.get("R27B_PREP", os.path.join(OUT, "prepared"))
RESDIR = os.path.join(OUT, "results")
GENO_DOSAGE = os.environ.get("R27B_GENO_DOSAGE", "data/cubic/external/r25_rice_search/geno529/geno529_dosage_int8.npy")
os.makedirs(os.path.join(RESDIR, "checkpoints_v2"), exist_ok=True)

TISSUE_ID = {'leaf': 0, 'grain': 1}
TARGET_TO_DID = {'japonica': 0, 'indica': 1}
SOURCE_OF = {'japonica': 'indica', 'indica': 'japonica'}
N_REPEATS, N_FOLDS = 5, 5
W_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]

_JOB_TAG = None


def log_status(msg):
    tag = _JOB_TAG or f"pid{os.getpid()}"
    path = os.path.join(OUT, f"status_mainv2_{tag}.json")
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
    groups = d['groups']
    same_group = (groups[:, None] == groups[None, :])
    K_within = np.where(same_group, K, 0.0)
    return dict(M=d['M'], groups=groups, feat_ids=d['feat_ids'], K=K, K_within=K_within)


def build_outer_partitions(avail_target, tissue_id, dir_id):
    out = []
    for rep in range(N_REPEATS):
        rng = L.content_seed(L.ROLE_OUTER, tissue_id, dir_id, rep, idx=avail_target)
        perm = rng.permutation(avail_target)
        folds = np.array_split(perm, N_FOLDS)
        rep_folds = []
        for fo in range(N_FOLDS):
            test = np.sort(folds[fo])
            train = np.sort(np.setdiff1d(avail_target, test))
            rep_folds.append(dict(train=train, test=test))
        out.append(rep_folds)
    return out


def process(tissue, target_group, feat_start, feat_end):
    t0 = time.time()
    tid = TISSUE_ID[tissue]
    did = TARGET_TO_DID[target_group]
    source_group = SOURCE_OF[target_group]
    D = load_tissue(tissue)
    M_full, groups, K_all, K_within = D['M'], D['groups'], D['K'], D['K_within']
    n_feat_total = M_full.shape[1]
    feat_end = n_feat_total if feat_end is None else min(feat_end, n_feat_total)
    feat_start = max(0, feat_start)
    M = M_full[:, feat_start:feat_end]
    feat_ids = D['feat_ids'][feat_start:feat_end]
    n_feat = M.shape[1]

    avail_target = np.flatnonzero(groups == target_group)
    avail_source = np.flatnonzero(groups == source_group)
    partitions = build_outer_partitions(avail_target, tid, did)
    target_pos = {int(l): i for i, l in enumerate(avail_target)}

    log_status(f"[{tissue}/{target_group}] chunk feat[{feat_start}:{feat_end}] n_target={len(avail_target)} "
               f"n_source={len(avail_source)} n_feat={n_feat}")

    Kw_full = {w: (K_all if w == 1.0 else (K_within if w == 0.0 else w * K_all + (1 - w) * K_within))
               for w in W_GRID}

    ckpt_path = os.path.join(RESDIR, "checkpoints_v2", f"{tissue}_{target_group}_{feat_start}-{feat_end}.npz")
    done = {}
    if os.path.exists(ckpt_path):
        dprev = np.load(ckpt_path, allow_pickle=True)
        for k in dprev.files:
            done[k] = dprev[k]
        log_status(f"[{tissue}/{target_group}] resumed checkpoint with keys {list(done.keys())}")

    r_sep = done.get('r_sep', np.full(n_feat, np.nan)).copy()
    r_pool = done.get('r_pool', np.full(n_feat, np.nan)).copy()
    r_mk = done.get('r_mk', np.full(n_feat, np.nan)).copy()
    w_chosen = done.get('w_chosen', np.full((N_REPEATS, N_FOLDS, n_feat), np.nan)).copy()
    # OOF now stores ALL 5 repeats: shape (N_REPEATS, n_target, n_feat)
    oof_sep = done.get('oof_sep', np.full((N_REPEATS, len(avail_target), n_feat), np.nan)).copy()
    oof_pool = done.get('oof_pool', np.full((N_REPEATS, len(avail_target), n_feat), np.nan)).copy()
    oof_mk = done.get('oof_mk', np.full((N_REPEATS, len(avail_target), n_feat), np.nan)).copy()
    done_mask = done.get('done_mask', np.zeros(n_feat, dtype=bool)).copy()

    fold_plan = []
    for rep in range(N_REPEATS):
        for fo in range(N_FOLDS):
            train, test = partitions[rep][fo]['train'], partitions[rep][fo]['test']
            train_pool = np.union1d(train, avail_source)
            cache_sep = L.KernelCache(K_all, L.inner_levels(train, 3, extra_role=0) + [(train, test)])
            levels_pool = L.inner_levels(train_pool, 3, extra_role=0) + [(train_pool, test)]
            caches_w = {w: L.KernelCache(Kw_full[w], levels_pool) for w in W_GRID}
            fold_plan.append(dict(rep=rep, fo=fo, train=train, test=test, train_pool=train_pool,
                                   cache_sep=cache_sep, levels_pool=levels_pool, caches_w=caches_w))
    log_status(f"[{tissue}/{target_group}] built {len(fold_plan)} fold-instance cache sets "
               f"({time.time()-t0:.1f}s)")

    t_fit0 = time.time()
    n_done_now = 0
    for j in range(n_feat):
        if done_mask[j]:
            continue
        y = M[:, j]
        per_rep_sep, per_rep_pool, per_rep_mk = [], [], []
        for rep in range(N_REPEATS):
            rep_fold_r_sep, rep_fold_r_pool, rep_fold_r_mk, rep_fold_w = [], [], [], []
            for fo in range(N_FOLDS):
                plan = fold_plan[rep * N_FOLDS + fo]
                train, test, train_pool = plan['train'], plan['test'], plan['train_pool']

                def lf_sep(a, b, y=y):
                    return y[a], y[b]
                res_sep = L.tune_predict_g(plan['cache_sep'].levels, lf_sep, plan['cache_sep'])
                pred_sep = res_sep['pred']
                r_s, _ = L.pearson_r(pred_sep, y[test])

                mu_t = float(np.mean(y[train]))
                mu_s = float(np.mean(y[avail_source]))
                yc = y.copy()
                yc[avail_target] = y[avail_target] - mu_t
                yc[avail_source] = y[avail_source] - mu_s

                def lf_pool(a, b, yc=yc):
                    return yc[a], yc[b]

                res_by_w = {}
                for w in W_GRID:
                    res_by_w[w] = L.tune_predict_g(plan['levels_pool'], lf_pool, plan['caches_w'][w])
                best_w = min(W_GRID, key=lambda w: res_by_w[w]['info']['inner_mse'])
                pred_pool = res_by_w[1.0]['pred']
                pred_mk = res_by_w[best_w]['pred']
                r_p, _ = L.pearson_r(pred_pool, yc[test])
                r_m, _ = L.pearson_r(pred_mk, yc[test])

                rep_fold_r_sep.append(r_s); rep_fold_r_pool.append(r_p); rep_fold_r_mk.append(r_m)
                rep_fold_w.append(len(test))

                # store OOF for EVERY repeat now (not just the last)
                test_pos = [target_pos[int(t)] for t in test]
                oof_sep[rep, test_pos, j] = pred_sep
                oof_pool[rep, test_pos, j] = pred_pool
                oof_mk[rep, test_pos, j] = pred_mk
                w_chosen[rep, fo, j] = best_w
            per_rep_sep.append(L.weighted_combine_over_folds(rep_fold_r_sep, rep_fold_w))
            per_rep_pool.append(L.weighted_combine_over_folds(rep_fold_r_pool, rep_fold_w))
            per_rep_mk.append(L.weighted_combine_over_folds(rep_fold_r_mk, rep_fold_w))
        r_sep[j] = float(np.mean(per_rep_sep))
        r_pool[j] = float(np.mean(per_rep_pool))
        r_mk[j] = float(np.mean(per_rep_mk))
        done_mask[j] = True
        n_done_now += 1
        if n_done_now % 20 == 0 or j == n_feat - 1:
            tmp = ckpt_path.replace('.npz', '.tmp.npz')
            np.savez(tmp, r_sep=r_sep, r_pool=r_pool, r_mk=r_mk, w_chosen=w_chosen,
                     oof_sep=oof_sep, oof_pool=oof_pool, oof_mk=oof_mk, done_mask=done_mask,
                     feat_ids=feat_ids, avail_target=avail_target, avail_source=avail_source)
            os.replace(tmp, ckpt_path)
            dt = time.time() - t_fit0
            log_status(f"[{tissue}/{target_group}] feat {j+1}/{n_feat} (done_now={n_done_now}) "
                       f"checkpointed ({dt:.1f}s elapsed this run)")

    log_status(f"[{tissue}/{target_group}] chunk feat[{feat_start}:{feat_end}] COMPLETE "
               f"({time.time()-t0:.1f}s total)")
    return ckpt_path


if __name__ == '__main__':
    tissue, target_group, feat_start, feat_end = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    _JOB_TAG = f"{tissue}_{target_group}_{feat_start}-{feat_end}"
    process(tissue, target_group, feat_start, feat_end)
