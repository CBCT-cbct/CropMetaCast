"""Remote parallel driver (Linux lane nodes; relies on fork-based multiprocessing so
worker processes share the G/T arrays read-only via copy-on-write instead of duplicating them).
Parallelises over the 25 outer fold-instances within one (dataset, direction, eligible-cohort) unit;
each worker fits ALL targets sharing that cohort for its assigned folds (so the expensive, w-independent
kernel build is still shared across targets within a worker, exactly as the serial pooled_run.py does,
just now spread over several processes instead of one).
Usage: python pooled_run.py <dataset> <direction_idx> [n_workers]
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pooled_lib as C
import group_models as L
from group_responses import ResponseNA

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "out")
CELLS = os.path.join(OUT, "cells")
os.makedirs(CELLS, exist_ok=True)

N_REPEATS, N_FOLDS = 5, 5

_WORKER_STATE = {}


def _worker_init(dataset):
    real_meta = C.load_real_meta()
    _WORKER_STATE["ds"] = C.Dataset(dataset, real_meta)


def _fit_one_fold_all_targets(args):
    rep, fold, train_fold, test_fold, inner_seed_sep, key, target_group, avail_source, avail_target_pos, target_names_and_idx = args
    ds = _WORKER_STATE["ds"]
    cache_sep = L.BoundedKernelCache(max_bytes=768 * 1024 ** 2, max_entries=64)
    cache_mk = {}
    train_pool = np.union1d(train_fold, avail_source)
    inner_seed_pool = C.inner_seed_for(ds.name, key, train_pool, ds)
    out = {}
    for target_name, target_idx in target_names_and_idx:
        label_fn_sep = ds.builder.label_fn([target_idx])
        try:
            model_sep = L.train_predict(ds.G, ds.T, train_fold, test_fold, dataset=ds.name,
                                         seed=inner_seed_sep, cache=cache_sep, label_fn=label_fn_sep)
            label_fn_pool, mu_t, mu_s = C.make_pool_label_fn(
                ds, target_idx, target_group, train_pool, train_fold, avail_source, test_fold)
            mk_by_w = {}
            for w in C.W_GRID:
                mk_by_w[w] = C.train_predict_mk(ds.G, ds.T, train_pool, test_fold, w, ds.groups,
                                                  dataset=ds.name, seed=inner_seed_pool,
                                                  label_fn=label_fn_pool, cache=cache_mk)
            best_w_T = min(C.W_GRID, key=lambda w: C.inner_mse(mk_by_w[w]["T_oof"], mk_by_w[w]["y_train"]))
            best_w_G = min(C.W_GRID, key=lambda w: C.inner_mse(mk_by_w[w]["G_oof"], mk_by_w[w]["y_train"]))
            y_score = ds.builder.common(train_fold, test_fold, [target_idx])
            out[target_name] = dict(
                sep_G=model_sep["G"][:, 0], sep_T=model_sep["T"][:, 0],
                pool_G=mk_by_w[1.0]["G"][:, 0], pool_T=mk_by_w[1.0]["T"][:, 0],
                mk_G=mk_by_w[best_w_G]["G"][:, 0], mk_T=mk_by_w[best_w_T]["T"][:, 0],
                y=y_score[:, 0], w_G=best_w_G, w_T=best_w_T, na=None)
        except ResponseNA as ex:
            out[target_name] = dict(na=str(ex))
        except ValueError as ex:
            genuine = ("No genotype marker passes training MAF/call filters", "No expression feature",
                       "Degenerate centered training kernel", "Degenerate feature energy",
                       "Degenerate training GRM", "Degenerate median training GRM distance")
            if not any(s in str(ex) for s in genuine):
                raise
            out[target_name] = dict(na="failfit: " + str(ex))
    return rep, fold, test_fold, out


def cell_path(dataset, di, target_name):
    safe = target_name.replace("/", "_").replace(" ", "_").replace("(", "").replace(")", "")
    return os.path.join(CELLS, f"{dataset}_{di}_{safe}.npz")


def run_cohort_parallel(dataset, di, n_workers):
    real_meta = C.load_real_meta()
    ds = C.Dataset(dataset, real_meta)
    direction = ds.directions[di]
    cohorts = {}
    for t in ds.targets:
        key = tuple(sorted(t["eligible_rows"]))
        cohorts.setdefault(key, []).append(t["name"])

    for target_names in cohorts.values():
        if all(os.path.exists(cell_path(dataset, di, tn)) for tn in target_names):
            print(f"[{dataset} d{di} {target_names}] all checkpoints exist, skip", flush=True)
            continue
        eligible = ds.eligible_rows(target_names[0])
        design = C.make_design(ds, direction, eligible)
        key = design["cohort_key"]
        target_group = direction["target_group"]
        avail_source = design["source"]
        avail_target = design["target"]
        target_pos = {int(v): i for i, v in enumerate(avail_target)}
        s0f = [r for r in design["records"] if r["scheme"] == "S0f"]
        assert len(s0f) == N_REPEATS * N_FOLDS

        target_names_and_idx = [(tn, ds.target_index(tn)) for tn in target_names]
        jobs = []
        for rec in s0f:
            jobs.append((rec["repeat"], rec["fold"], np.asarray(rec["train"]), np.asarray(rec["test"]),
                         rec["inner_seed"], key, target_group, avail_source, target_pos, target_names_and_idx))

        n_target = len(avail_target)
        results = {tn: dict(
            oof_sep_G=np.full((N_REPEATS, n_target), np.nan), oof_sep_T=np.full((N_REPEATS, n_target), np.nan),
            oof_pool_G=np.full((N_REPEATS, n_target), np.nan), oof_pool_T=np.full((N_REPEATS, n_target), np.nan),
            oof_mk_G=np.full((N_REPEATS, n_target), np.nan), oof_mk_T=np.full((N_REPEATS, n_target), np.nan),
            y_true=np.full((N_REPEATS, n_target), np.nan), w_chosen_G=np.full((N_REPEATS, N_FOLDS), np.nan),
            w_chosen_T=np.full((N_REPEATS, N_FOLDS), np.nan), na_reason=None,
        ) for tn in target_names}

        t0 = time.time()
        ctx = get_context("fork")
        with ctx.Pool(processes=min(n_workers, len(jobs)), initializer=_worker_init, initargs=(dataset,)) as pool:
            for rep, fold, test_fold, out in pool.imap_unordered(_fit_one_fold_all_targets, jobs):
                tp = [target_pos[int(r)] for r in test_fold]
                for tn, d in out.items():
                    R = results[tn]
                    if d.get("na"):
                        R["na_reason"] = d["na"]
                        continue
                    R["oof_sep_G"][rep, tp] = d["sep_G"]; R["oof_sep_T"][rep, tp] = d["sep_T"]
                    R["oof_pool_G"][rep, tp] = d["pool_G"]; R["oof_pool_T"][rep, tp] = d["pool_T"]
                    R["oof_mk_G"][rep, tp] = d["mk_G"]; R["oof_mk_T"][rep, tp] = d["mk_T"]
                    R["y_true"][rep, tp] = d["y"]
                    R["w_chosen_G"][rep, fold] = d["w_G"]; R["w_chosen_T"][rep, fold] = d["w_T"]
        print(f"[{dataset} d{di} {target_names}] {len(jobs)} fold-instances x {len(target_names)} targets "
              f"done in {time.time()-t0:.1f}s", flush=True)

        for tn in target_names:
            R = results[tn]
            np.savez_compressed(
                cell_path(dataset, di, tn),
                oof_sep_G=R["oof_sep_G"], oof_sep_T=R["oof_sep_T"], oof_pool_G=R["oof_pool_G"], oof_pool_T=R["oof_pool_T"],
                oof_mk_G=R["oof_mk_G"], oof_mk_T=R["oof_mk_T"], y_true=R["y_true"],
                w_chosen_G=R["w_chosen_G"], w_chosen_T=R["w_chosen_T"],
                target_rows=avail_target, target_ids=np.asarray([ds.ids[i] for i in avail_target]),
                direction=json.dumps(direction), nstar=design["nstar"], target_group=target_group,
                source_group=direction["source_group"], na_reason=(R["na_reason"] or ""),
            )


def main():
    dataset = sys.argv[1]
    di = int(sys.argv[2])
    n_workers = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    run_cohort_parallel(dataset, di, n_workers)


if __name__ == "__main__":
    main()
