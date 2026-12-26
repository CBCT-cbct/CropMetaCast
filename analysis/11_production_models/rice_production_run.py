"""rice_production_run.py -- rice worker: fits every applicable candidate for every target of one
(dataset, scheme) combination and selects one model per target and outer fold by the lowest pooled
inner-CV MSE.

Usage:
  python rice_production_run.py --dataset Rice210 --scheme random0 --data_dir DATA --out_dir OUT --n_jobs 16
  (scheme in: random0, random1, genetic, final)

Options:
  --grid-config NAME     hyperparameter grids, a key of rice_production_lib.GRID_CONFIGS:
                         "v1.1" (default, the corrected production grids) or "v1.0" (the grids of the
                         v1.0 release, which reproduce the v1.0 numbers).
  --verify-config NAME   a second, nested grid configuration evaluated in the same pass (normally
                         "v1.0"); with --reference-dir, every outer fold of every target is compared
                         with the stored results of that configuration (selected family, inner-CV MSE
                         of every family, outer-test predictions; tolerance --tolerance) and every
                         mismatch is logged in OUT/<dataset>_<scheme><suffix>.verify.json.
  --reference-dir DIR    stored results of the verify configuration: <dataset>_<scheme>.npz and either
                         <dataset>_<scheme>.diag.json (diagnostics only) or <dataset>_<scheme>.json.
  --folds LIST           comma-separated outer-fold indices to run (default: all).
  --chunk-size N         targets per parallel task (default 16). Within a task, results that do not
                         depend on the metabolite (outer-fold kernels, eigendecompositions and
                         standardised feature blocks) are computed once and shared; inner folds are drawn
                         per metabolite (seed below), exactly as in v1.0.

Inner folds: seed [20261133, 3, scheme code, target index, outer fold index] (numpy default_rng),
unchanged from v1.0. BLAS/OpenMP threads are fixed to 1 per worker.

Writes OUT/<dataset>_<scheme><suffix>.npz and .json (same schema as v1.0: oof, target_ids,
target_names; dataset, scheme, n_targets, diagnostics, selections) plus the grid description, the
per-fold hyperparameters of every candidate, and the verify-configuration results. Idempotent.
"""
from __future__ import annotations
import os
import sys
import json
import time
import argparse
import platform

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"   # pinned (plain assignment): single-threaded BLAS in every worker
import hashlib

import numpy as np
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rice_production_lib as rl

BASE_SEED = 20261133
SCHEME_CODE = {"random0": 1, "random1": 2, "genetic": 3, "final": 4}
SHARED_ENET_FIELDS = ("G_mean", "G_scale", "G_cols", "T_mean", "T_scale", "T_cols",
                      "G_block_rescale", "T_block_rescale")
SHARED_KRR_FIELDS = ("final_cols", "final_mean", "final_scale", "final_train_rows")


def load_bundle(dataset, data_dir):
    z = np.load(os.path.join(data_dir, f"{dataset}.npz"), allow_pickle=True)
    with open(os.path.join(data_dir, f"{dataset}_folds.json"), encoding="utf-8") as f:
        folds = json.load(f)
    return z, folds


def folds_for_scheme(folds, scheme):
    if scheme == "random0":
        return [(np.asarray(a), np.asarray(b)) for a, b in folds["random_folds"][0]]
    if scheme == "random1":
        return [(np.asarray(a), np.asarray(b)) for a, b in folds["random_folds"][1]]
    if scheme == "genetic":
        return [(np.asarray(a), np.asarray(b)) for a, b in folds["genetic_folds"]]
    if scheme == "final":
        all_idx = np.arange(folds["n"])
        return [(all_idx, all_idx)]
    raise ValueError(scheme)


def serialize_selected(name, res, dataset_has_T, G_raw=None, T_raw=None, outer_train=None):
    """Compact, JSON-safe record of the selected candidate's final fit (as in v1.0), enough to later
    rebuild a deployable predictor."""
    out = dict(family=res.get("family", name))
    if name == "LIN-G":
        f = res["final_fit"]
        out.update(delta=f["delta"], beta0=f["beta0"], alpha=f["alpha"].tolist(),
                   h2=f["h2"], final_train_rows=res["final_train_rows"].tolist())
    elif name == "LIN-T":
        out.update(frac=res["frac"], final_cols=res["final_cols"].tolist(),
                   final_mean=res["final_state"]["mean"][res["final_cols"]].tolist(),
                   final_scale=res["final_state"]["scale"][res["final_cols"]].tolist(),
                   final_train_rows=res["final_train_rows"].tolist(),
                   final_train_mask=res["final_train_mask"].tolist())
    elif name == "LIN-GT":
        out.update(wT=res["wT"], wG=res["wG"], b0=res["b0"])
    elif name == "WK":
        f = res["final_fit"]
        out.update(w=res["w"], delta=f["delta"], beta0=f["beta0"], alpha=f["alpha"].tolist(),
                   final_train_rows=res["final_train_rows"].tolist())
    elif name == "BLEND":
        out.update(w=res["w"])
    elif name == "ENET":
        m = res["final_model"]
        out.update(alpha=res["alpha"], l1_ratio=res["l1_ratio"],
                   coef=m.coef_.tolist(), intercept=float(m.intercept_))
        if outer_train is not None and G_raw is not None:
            st_g = rl.feature_state(G_raw[outer_train])
            cols_g = np.flatnonzero(st_g["keep"]) if st_g["keep"].sum() else np.arange(G_raw.shape[1])
            out["G_mean"] = st_g["mean"][cols_g].tolist()
            out["G_scale"] = st_g["scale"][cols_g].tolist()
            out["G_cols"] = cols_g.tolist()
            if dataset_has_T and T_raw is not None:
                st_t = rl.feature_state(T_raw[outer_train])
                cols_t = np.flatnonzero(st_t["keep"]) if st_t["keep"].sum() else np.arange(T_raw.shape[1])
                out["T_mean"] = st_t["mean"][cols_t].tolist()
                out["T_scale"] = st_t["scale"][cols_t].tolist()
                out["T_cols"] = cols_t.tolist()
                eg = rl.block_energy((G_raw[outer_train][:, cols_g] - st_g["mean"][cols_g]) / st_g["scale"][cols_g])
                et = rl.block_energy((T_raw[outer_train][:, cols_t] - st_t["mean"][cols_t]) / st_t["scale"][cols_t])
                out["G_block_rescale"] = 1.0 / np.sqrt(eg if eg > 1e-12 else 1.0)
                out["T_block_rescale"] = 1.0 / np.sqrt(et if et > 1e-12 else 1.0)
    elif name == "KRR":
        out.update(family="KRR", gamma_mult=res["gamma_mult"], alpha=res["alpha"], gamma=res["gamma"],
                   y_train_mean=res["y_train_mean"], dual_coef=res["dual_coef"].tolist(),
                   final_cols=res["final_cols"].tolist(),
                   final_mean=res["final_state"]["mean"][res["final_cols"]].tolist(),
                   final_scale=res["final_state"]["scale"][res["final_cols"]].tolist(),
                   final_train_rows=res["final_train_rows"].tolist())
    return out


def _num(x):
    return float(x) if x is not None and np.isfinite(x) else None


def fit_chunk(chunk, fold_idx, train, test, Y, K_G, K_T, T_raw, G_raw, scheme_code, is_final, names):
    """All targets of one chunk for one outer fold, sharing the metabolite-independent outer-fold
    results through one cache."""
    plan = rl.GridPlan(names)
    cache = {}
    rows = []
    for ti in chunk:
        y = Y[:, ti]
        seed = [BASE_SEED, 3, int(scheme_code), int(ti), int(fold_idx)]
        levels = rl.build_levels(train, test, inner_seed=seed)
        res = rl.fit_all_candidates_multi(y, levels, K_G, K_T=K_T, Traw=T_raw, Graw=G_raw, plan=plan,
                                          outer_cache=cache)
        rec = dict(target=int(ti), fold=int(fold_idx), configs={})
        for nm in names:
            results, best = res[nm]
            rec["configs"][nm] = dict(
                selected=best,
                inner_mse={k: _num(v["inner_mse"]) for k, v in results.items()},
                hyperparameters={k: rl.candidate_hyperparameters(k, v) for k, v in results.items()},
                pred=np.asarray(results[best]["pred"], float))
        if is_final:
            results, best = res[names[0]]
            rec["serialized"] = (best, serialize_selected(best, results[best], T_raw is not None,
                                                          G_raw=G_raw, T_raw=T_raw, outer_train=train))
        rows.append(rec)
    return rows


def load_reference(ref_dir, dataset, scheme):
    stem = os.path.join(ref_dir, f"{dataset}_{scheme}")
    diag_path = stem + ".diag.json" if os.path.exists(stem + ".diag.json") else stem + ".json"
    with open(diag_path, encoding="utf-8") as f:
        doc = json.load(f)
    z = np.load(stem + ".npz", allow_pickle=True)
    ids = [int(t) for t in z["target_ids"]]
    return doc["diagnostics"], {t: z["oof"][i] for i, t in enumerate(ids)}, diag_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--scheme", required=True, choices=list(SCHEME_CODE))
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--target_start", type=int, default=0)
    ap.add_argument("--target_end", type=int, default=-1)
    ap.add_argument("--grid-config", default="v1.1", choices=sorted(rl.GRID_CONFIGS))
    ap.add_argument("--verify-config", default=None, choices=sorted(rl.GRID_CONFIGS))
    ap.add_argument("--reference-dir", default=None)
    ap.add_argument("--tolerance", type=float, default=1e-10)
    ap.add_argument("--folds", default=None)
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--extra-config", nargs="*", default=[], choices=sorted(rl.GRID_CONFIGS),
                    help="further nested configurations evaluated in the same pass (no reference check)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    suffix = f"_{args.target_start}_{args.target_end}" if args.target_end >= 0 else ""
    if args.folds is not None:
        suffix += "_fold" + "-".join(str(int(x)) for x in args.folds.split(","))
    out_npz = os.path.join(args.out_dir, f"{args.dataset}_{args.scheme}{suffix}.npz")
    out_json = os.path.join(args.out_dir, f"{args.dataset}_{args.scheme}{suffix}.json")
    out_verify = os.path.join(args.out_dir, f"{args.dataset}_{args.scheme}{suffix}.verify.json")
    if os.path.exists(out_npz) and os.path.exists(out_json):
        print("already done:", out_npz)
        return

    names = (args.grid_config,) + ((args.verify_config,) if args.verify_config else ()) + tuple(args.extra_config)
    plan = rl.GridPlan(names)
    z, folds = load_bundle(args.dataset, args.data_dir)
    Y = np.asarray(z["Y"], float)
    K_G = np.asarray(z["K_G"], float)
    K_T = np.asarray(z["K_T"], float) if "K_T" in z.files else None
    T_raw = np.asarray(z["T_raw"], np.float32) if "T_raw" in z.files else None
    G_raw = np.asarray(z["G_raw"], np.float32) if "G_raw" in z.files else None
    targets = [str(x) for x in z["targets"]]
    t_end = len(targets) if args.target_end < 0 else min(args.target_end, len(targets))
    target_ids = list(range(args.target_start, t_end))
    outer_folds = folds_for_scheme(folds, args.scheme)
    fold_ids = list(range(len(outer_folds))) if args.folds is None else [int(x) for x in args.folds.split(",")]
    is_final = args.scheme == "final"
    code = SCHEME_CODE[args.scheme]

    tasks = [(fi, target_ids[i:i + args.chunk_size]) for fi in fold_ids
             for i in range(0, len(target_ids), args.chunk_size)]
    t0 = time.time()
    chunks = Parallel(n_jobs=args.n_jobs, backend="loky", batch_size=1)(
        delayed(fit_chunk)(chunk, fi, outer_folds[fi][0], outer_folds[fi][1], Y, K_G, K_T, T_raw, G_raw,
                           code, is_final, names)
        for fi, chunk in tasks)
    wall = time.time() - t0
    print(f"{args.dataset} {args.scheme}: {len(target_ids)} targets x {len(fold_ids)} folds in {wall:.1f}s "
          f"(n_jobs={args.n_jobs}, grids {names})", flush=True)

    n = Y.shape[0]
    row_of = {t: i for i, t in enumerate(target_ids)}
    oof = {nm: np.full((len(target_ids), n), np.nan) for nm in names}
    diagnostics = {targets[t]: [] for t in target_ids}
    selections = {}
    for rows in chunks:
        for rec in rows:
            ti, fi = rec["target"], rec["fold"]
            te = outer_folds[fi][1]
            for nm in names:
                oof[nm][row_of[ti], te] = rec["configs"][nm]["pred"]
            prim = rec["configs"][names[0]]
            entry = dict(fold=fi, selected=prim["selected"], inner_mse=prim["inner_mse"],
                         hyperparameters=prim["hyperparameters"])
            if len(names) > 1:
                entry["verify"] = {nm: {k: v for k, v in rec["configs"][nm].items() if k != "pred"}
                                   for nm in names[1:]}
            diagnostics[targets[ti]].append(entry)
            if is_final and "serialized" in rec:
                best, params = rec["serialized"]
                selections[targets[ti]] = dict(selected=best, params=params)
    for t in diagnostics:
        diagnostics[t].sort(key=lambda e: e["fold"])

    # ---- built-in regression check of the verify configuration against stored results
    verify = None
    if args.verify_config and args.reference_dir:
        vname = args.verify_config
        ref_diag, ref_oof, ref_path = load_reference(args.reference_dir, args.dataset, args.scheme)
        mism, n_checked = [], 0
        max_mse, max_pred = 0.0, 0.0
        n_sel_diff = 0
        for ti in target_ids:
            tname = targets[ti]
            for entry in diagnostics[tname]:
                fi = entry["fold"]
                new = entry["verify"][vname]
                old = [e for e in ref_diag[tname] if int(e["fold"]) == fi][0]
                n_checked += 1
                if new["selected"] != old["selected"]:
                    n_sel_diff += 1
                    mism.append(dict(target=tname, fold=fi, kind="selected", new=new["selected"], stored=old["selected"]))
                for fam, v_old in old["inner_mse"].items():
                    v_new = new["inner_mse"].get(fam)
                    if v_old is None and v_new is None:
                        continue
                    d = abs(v_new - v_old) if (v_old is not None and v_new is not None) else np.inf
                    max_mse = max(max_mse, d)
                    if not d <= args.tolerance:
                        mism.append(dict(target=tname, fold=fi, kind="inner_mse", family=fam, new=v_new, stored=v_old))
                te = outer_folds[fi][1]
                d = float(np.max(np.abs(oof[vname][row_of[ti], te] - np.asarray(ref_oof[ti], float)[te])))
                max_pred = max(max_pred, d)
                if not d <= args.tolerance:
                    mism.append(dict(target=tname, fold=fi, kind="prediction", max_abs_diff=d))
        verify = dict(config=vname, reference=ref_path, tolerance=args.tolerance, checked_target_folds=n_checked,
                      selection_differences=n_sel_diff, max_abs_inner_mse_diff=max_mse,
                      max_abs_prediction_diff=max_pred, n_mismatches=len(mism), mismatches=mism[:5000],
                      passed=len(mism) == 0)
        with open(out_verify + ".tmp", "w", encoding="utf-8") as f:
            json.dump(verify, f, indent=1)
        os.replace(out_verify + ".tmp", out_verify)
        print(f"VERIFY {vname}: {n_checked} target-folds, selection differences {n_sel_diff}, "
              f"max |d inner MSE| {max_mse:.3e}, max |d pred| {max_pred:.3e}, mismatches {len(mism)}", flush=True)

    # ---- final scheme: metabolite-independent standardisation blocks are stored once
    references = {}
    if is_final and selections:
        ref_dir = os.path.join(args.out_dir, "references")
        for fam, fields in (("ENET", SHARED_ENET_FIELDS), ("KRR", SHARED_KRR_FIELDS)):
            recs = [s["params"] for s in selections.values() if s["selected"] == fam]
            if not recs:
                continue
            first = {k: recs[0][k] for k in fields if k in recs[0]}
            for p in recs:
                for k, v in first.items():
                    if p.get(k) != v:
                        raise ValueError(f"{fam} field {k} differs between targets; cannot share it")
                for k in fields:
                    p.pop(k, None)
            os.makedirs(ref_dir, exist_ok=True)
            path = os.path.join(ref_dir, f"{args.dataset}_{fam}_reference{suffix}.npz")
            arrays = {k: np.asarray(v) for k, v in first.items()}
            if fam == "KRR":
                rows_ = np.asarray(first["final_train_rows"], int)
                cols_ = np.asarray(first["final_cols"], int)
                mean_ = np.asarray(first["final_mean"], float)
                scale_ = np.asarray(first["final_scale"], float)
                block = np.asarray(G_raw, float)[np.ix_(rows_, cols_)]
                block = np.where(np.isfinite(block), block, mean_)
                arrays["G_train_std"] = (block - mean_) / scale_
            np.savez_compressed(path, **arrays)
            references[fam] = os.path.basename(path)

    save = dict(oof=oof[names[0]], target_ids=np.asarray(target_ids),
                target_names=np.asarray([targets[i] for i in target_ids], dtype=object),
                folds_run=np.asarray(fold_ids))
    for nm in names[1:]:
        save["oof_" + nm.replace(".", "_")] = oof[nm]
    tmp_npz = out_npz[:-4] + ".tmp.npz"
    np.savez_compressed(tmp_npz, **save)
    os.replace(tmp_npz, out_npz)
    payload = dict(dataset=args.dataset, scheme=args.scheme, n_targets=len(target_ids), grid_config=names[0],
                   verify_config=args.verify_config, extra_config=list(args.extra_config),
                   code_sha256={os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest()
                                for p in (os.path.abspath(__file__), os.path.join(HERE, "rice_production_lib.py"))},
                   grids=plan.describe(), folds_run=fold_ids,
                   diagnostics=diagnostics, selections=selections, references=references,
                   verification=None if verify is None else {k: v for k, v in verify.items() if k != "mismatches"},
                   wall_s=wall, environment=dict(python=sys.version.split()[0], numpy=np.__version__,
                                                 host=platform.node(), argv=sys.argv))
    tmp = out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, out_json)
    print("wrote", out_npz, out_json, flush=True)
    if verify is not None and not verify["passed"]:
        print(f"GATE FAILED: {verify['n_mismatches']} mismatches against {verify['reference']}", flush=True)
        sys.exit(4)


if __name__ == "__main__":
    main()
