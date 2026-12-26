"""rice_krr_rerun.py -- KRR-only rerun of a stored rice production run on extended KRR grids.

Only the KRR candidate depends on the KRR grid; LIN-G, LIN-T, LIN-GT, WK, BLEND and ENET (their inner-CV
MSE, hyperparameters and outer-test predictions) are taken unchanged from the stored run. For every
target and outer fold the KRR candidate is refitted exactly as in rice_production_run.py (same inner
folds, seed [20261133, 3, scheme code, target index, outer fold index]; rice_production_lib.krr_fit_multi
with a GridPlan, distance matrices and outer-fold blocks shared within a task), for every configuration
of the plan in one pass. The family selection is then redone with the unchanged rule (lowest pooled
inner-CV MSE, first in candidate order on a tie) from the stored inner MSE of the other families and the
new KRR inner MSE. The outer-test prediction is the new KRR prediction where KRR is selected and the
stored prediction otherwise (the stored family's results are unchanged). If the plan's primary grid
contains the stored one, KRR can only improve, so a stored KRR selection cannot be lost; the driver
reports such target-folds and exits with status 3 if that ever happened.

Gate (--check-config NAME): the KRR results of that configuration are compared with the stored run --
KRR inner MSE, KRR hyperparameters, family selection, outer-test predictions of every target-fold whose
stored selection is KRR, and (final scheme) the serialized KRR fits including the shared reference
arrays; tolerance --tolerance. Use the stored run's own grid name (normally v1.1), either as the primary
configuration (strict gate run) or nested in an extended plan.

Edge diagnostics (primary configuration): for every target-fold whose KRR candidate sits at an end of the
alpha grid, the outer-test (final: training) predictions are recomputed in the corresponding limit
(alpha -> 0: minimum-norm interpolation, U diag(1/d) U' for d > 1e-12 max(d); alpha -> infinity: the
training mean) and the largest change is recorded in units of the standard deviation of the training
labels, together with the extreme eigenvalues of the training kernel.

Usage:
  python rice_krr_rerun.py --production-code ../11_production_models --dataset Rice210 --scheme random0 \\
      --data_dir DATA --stored STORED_DIR --out_dir OUT --grid-config v1.2b --verify-config v1.2a v1.1 \\
      --check-config v1.1 [--stored-reference STORED_DIR/references/Rice210_KRR_reference.npz] --n_jobs 16

STORED_DIR holds the merged stored run (<dataset>_<scheme>.json/.npz, rice_grid_rerun_aggregate.py layout,
every diagnostics entry with the v1.0 results under verify['v1.0']).
Writes OUT/<dataset>_<scheme>.json/.npz in the rice_production_run.py layout (primary configuration;
verify holds the stored v1.0 entry, the stored run under its grid name, and every further configuration of
the plan), OUT/<dataset>_<scheme>.verify.json (gate), OUT/<dataset>_<scheme>.krr_edges.csv (edge
diagnostics) and, for the final scheme, OUT/references/<dataset>_KRR_reference.npz when no stored reference
is given. Idempotent.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED_KRR_FIELDS = ("final_cols", "final_mean", "final_scale", "final_train_rows")
KRR_HP = ("gamma_mult", "gamma", "alpha")
KRR_PARAMS = ("gamma_mult", "alpha", "gamma", "y_train_mean", "dual_coef")


def _num(x):
    return float(x) if x is not None and np.isfinite(x) else None


def select(inner_mse):
    """Unchanged selection rule of fit_all_candidates_multi: lowest inner MSE among finite values, the
    first in candidate order on a tie (inner_mse keeps the candidate order of the stored run)."""
    valid = {k: v for k, v in inner_mse.items() if v is not None and np.isfinite(v)}
    return "LIN-G" if not valid else min(valid, key=lambda k: valid[k])


def _limit_change(path, yc, y_mean, pred_sel, alpha_sel, grid_alpha, sd):
    """Change of the predictions when alpha moves from the grid end to its limit."""
    d = path.d
    if alpha_sel == grid_alpha[0]:
        keep = d > 1e-12 * max(float(d.max()), 1e-300)
        proj = path.U.T @ yc
        dual = path.U[:, keep] @ (proj[keep] / d[keep])
        lim = path.K_cross @ dual + y_mean
        end = "lower"
    elif alpha_sel == grid_alpha[-1]:
        lim = np.full(path.K_cross.shape[0], y_mean)
        end = "upper"
    else:
        return None
    return dict(end=end, max_abs_change_sd=float(np.max(np.abs(lim - pred_sel)) / sd) if sd > 0 else None,
                min_eigenvalue=float(d.min()), max_eigenvalue=float(d.max()))


def krr_chunk(prod_code, chunk, fold_idx, train, test, Y, G_raw, scheme_code, is_final, names, stored):
    sys.path.insert(0, prod_code)
    import rice_production_lib as rl
    import rice_production_run as rpr
    plan = rl.GridPlan(names)
    alpha_grid = list(plan.krr_alpha)
    cache = {}
    rows = []
    for ti in chunk:
        y = Y[:, ti]
        seed = [rpr.BASE_SEED, 3, int(scheme_code), int(ti), int(fold_idx)]
        levels = rl.build_levels(train, test, inner_seed=seed)
        rK = rl.krr_fit_multi(G_raw, y, levels, plan, outer_cache=cache)
        st = stored[ti]
        rec = dict(target=int(ti), fold=int(fold_idx), configs={}, edge=None)
        for nm in names:
            r = rK[nm]
            im = dict(st["inner_mse"])
            im["KRR"] = _num(r["inner_mse"])
            best = select(im)
            c = dict(selected=best, inner_mse=im, krr_hyperparameters=rl.candidate_hyperparameters("KRR", r),
                     krr_pred=np.asarray(r["pred"], float))
            if is_final and best == "KRR":
                c["serialized"] = rpr.serialize_selected("KRR", r, True, G_raw=G_raw, outer_train=train)
            rec["configs"][nm] = c
        r = rK[names[0]]
        if "alpha" in r and r["alpha"] in (alpha_grid[0], alpha_grid[-1]):
            ma = np.isfinite(y[train])
            a_obs = train[ma]
            path = cache[("krr_final_path", a_obs.tobytes(), float(r["gamma_mult"]))]
            y_mean = float(np.mean(y[train][ma]))
            ch = _limit_change(path, y[train][ma] - y_mean, y_mean, np.asarray(r["pred"], float), float(r["alpha"]),
                               alpha_grid, float(np.std(y[train][ma])))
            if ch is not None:
                rec["edge"] = dict(ch, gamma_mult=float(r["gamma_mult"]), alpha=float(r["alpha"]))
        rows.append(rec)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--production-code", default=os.path.join(HERE, "..", "11_production_models"))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--scheme", required=True, choices=("random0", "random1", "genetic", "final"))
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--stored", required=True)
    ap.add_argument("--stored-reference", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--grid-config", required=True)
    ap.add_argument("--verify-config", nargs="*", default=[])
    ap.add_argument("--check-config", default=None)
    ap.add_argument("--tolerance", type=float, default=1e-10)
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--targets", default=None, help="comma-separated target indices (default: all)")
    ap.add_argument("--folds", default=None, help="comma-separated outer-fold indices (default: all)")
    a = ap.parse_args()
    prod_code = os.path.abspath(a.production_code)
    sys.path.insert(0, prod_code)
    import rice_production_lib as rl
    import rice_production_run as rpr
    from joblib import Parallel, delayed

    os.makedirs(a.out_dir, exist_ok=True)
    suffix = "" if a.targets is None else "_t" + a.targets.replace(",", "-")[:60]
    if a.folds is not None:
        suffix += "_fold" + "-".join(str(int(x)) for x in a.folds.split(","))
    stem = os.path.join(a.out_dir, f"{a.dataset}_{a.scheme}{suffix}")
    if os.path.exists(stem + ".json") and os.path.exists(stem + ".npz"):
        print("already done:", stem)
        return
    names = (a.grid_config,) + tuple(a.verify_config)
    plan = rl.GridPlan(names)
    with open(os.path.join(a.stored, f"{a.dataset}_{a.scheme}.json"), encoding="utf-8") as f:
        sdoc = json.load(f)
    stored_grid = sdoc.get("grid_config", "stored")
    sz = np.load(os.path.join(a.stored, f"{a.dataset}_{a.scheme}.npz"), allow_pickle=True)
    s_oof = {str(t): sz["oof"][i] for i, t in enumerate(sz["target_names"])}
    z, folds = rpr.load_bundle(a.dataset, a.data_dir)
    Y = np.asarray(z["Y"], float)
    G_raw = np.asarray(z["G_raw"], np.float32)
    targets = [str(x) for x in z["targets"]]
    target_ids = list(range(len(targets))) if a.targets is None else [int(x) for x in a.targets.split(",")]
    outer = rpr.folds_for_scheme(folds, a.scheme)
    fold_ids = list(range(len(outer))) if a.folds is None else [int(x) for x in a.folds.split(",")]
    is_final = a.scheme == "final"
    code = rpr.SCHEME_CODE[a.scheme]
    s_entry = {(ti, int(e["fold"])): e for ti in target_ids for e in sdoc["diagnostics"][targets[ti]]
               if int(e["fold"]) in fold_ids}
    tasks = [(fi, target_ids[i:i + a.chunk_size]) for fi in fold_ids for i in range(0, len(target_ids), a.chunk_size)]
    t0 = time.time()
    chunks = Parallel(n_jobs=a.n_jobs, backend="loky", batch_size=1)(
        delayed(krr_chunk)(prod_code, ch, fi, outer[fi][0], outer[fi][1], Y, G_raw, code, is_final, names,
                           {ti: s_entry[(ti, fi)] for ti in ch})
        for fi, ch in tasks)
    wall = time.time() - t0
    print(f"{a.dataset} {a.scheme}: {len(target_ids)} targets x {len(fold_ids)} folds, KRR only, in {wall:.1f}s "
          f"(n_jobs={a.n_jobs}, grids {names})", flush=True)

    ref = None
    if is_final and a.stored_reference and os.path.exists(a.stored_reference):
        ref = dict(np.load(a.stored_reference, allow_pickle=True))
    n = Y.shape[0]
    row_of = {t: i for i, t in enumerate(target_ids)}
    oof = {nm: np.full((len(target_ids), n), np.nan) for nm in names}
    krr_oof = {nm: np.full((len(target_ids), n), np.nan) for nm in names}
    diagnostics = {targets[t]: [] for t in target_ids}
    selections, nested_selections = {}, {nm: {} for nm in names[1:]}
    chk = dict(n=0, sel=0, mse=0.0, hp=0.0, pred=0.0, n_pred=0, par=0.0, n_par=0, mism=[])
    edges, new_reference, invalid = [], None, []
    tol = a.tolerance

    def note(kind, **kw):
        chk["mism"].append(dict(kind=kind, **kw))

    for rows in chunks:
        for rec in rows:
            ti, fi = rec["target"], rec["fold"]
            tname = targets[ti]
            te = outer[fi][1]
            old = s_entry[(ti, fi)]
            for nm in names:
                c = rec["configs"][nm]
                krr_oof[nm][row_of[ti], te] = c["krr_pred"]
                if c["selected"] == "KRR":
                    pred = c["krr_pred"]
                elif c["selected"] == old["selected"]:
                    pred = np.asarray(s_oof[tname], float)[te]
                else:
                    # only possible if the KRR grid does not contain the stored one: no prediction available
                    invalid.append(dict(target=tname, fold=fi, config=nm, stored=old["selected"], new=c["selected"]))
                    pred = np.full(len(te), np.nan)
                oof[nm][row_of[ti], te] = pred
            prim = rec["configs"][names[0]]
            hp = dict(old["hyperparameters"])
            hp["KRR"] = prim["krr_hyperparameters"]
            verify = {"v1.0": old["verify"]["v1.0"],
                      stored_grid: dict(selected=old["selected"], inner_mse=old["inner_mse"],
                                        hyperparameters=old["hyperparameters"])}
            for nm in names[1:]:
                if nm == stored_grid:
                    continue
                c = rec["configs"][nm]
                hp_nm = dict(old["hyperparameters"])
                hp_nm["KRR"] = c["krr_hyperparameters"]
                verify[nm] = dict(selected=c["selected"], inner_mse=c["inner_mse"], hyperparameters=hp_nm)
            diagnostics[tname].append(dict(fold=fi, selected=prim["selected"], inner_mse=prim["inner_mse"],
                                           hyperparameters=hp, verify=verify))
            if is_final:
                for nm in names:
                    c = rec["configs"][nm]
                    if c["selected"] == "KRR":
                        params = dict(c["serialized"])
                        shared = {k: params.pop(k) for k in SHARED_KRR_FIELDS if k in params}
                        if ref is not None:
                            for k, v in shared.items():
                                if not np.array_equal(np.asarray(v), np.asarray(ref[k])):
                                    raise ValueError(f"{tname}: KRR field {k} differs from the stored reference")
                        elif new_reference is None:
                            new_reference = shared
                        else:
                            for k, v in shared.items():
                                if not np.array_equal(np.asarray(v), np.asarray(new_reference[k])):
                                    raise ValueError(f"{tname}: KRR field {k} differs between targets")
                        sel = dict(selected="KRR", params=params)
                    else:
                        sel = sdoc["selections"][tname]
                    if nm == names[0]:
                        selections[tname] = sel
                    elif c["selected"] == "KRR":
                        nested_selections[nm][tname] = sel
            if rec["edge"] is not None:
                edges.append(dict(dataset=a.dataset, scheme=a.scheme, target=tname, fold=fi,
                                  krr_selected=prim["selected"] == "KRR", **rec["edge"]))
            # gate against the stored run
            if a.check_config:
                c = rec["configs"][a.check_config]
                chk["n"] += 1
                if c["selected"] != old["selected"]:
                    chk["sel"] += 1
                    note("selected", target=tname, fold=fi, new=c["selected"], stored=old["selected"])
                v_old, v_new = old["inner_mse"].get("KRR"), c["inner_mse"].get("KRR")
                d = abs(v_new - v_old) if (v_old is not None and v_new is not None) else (0.0 if v_old == v_new else np.inf)
                chk["mse"] = max(chk["mse"], d)
                if not d <= tol:
                    note("krr_inner_mse", target=tname, fold=fi, new=v_new, stored=v_old)
                h_old, h_new = old["hyperparameters"].get("KRR", {}), c["krr_hyperparameters"]
                for k in KRR_HP:
                    d = abs(float(h_new[k]) - float(h_old[k])) if (k in h_new and k in h_old) else np.inf
                    chk["hp"] = max(chk["hp"], d)
                    if not d <= tol * max(1.0, abs(float(h_old.get(k, 1.0)))):
                        note("krr_hyperparameter", target=tname, fold=fi, parameter=k, new=h_new.get(k), stored=h_old.get(k))
                if old["selected"] == "KRR":
                    d = float(np.max(np.abs(c["krr_pred"] - np.asarray(s_oof[tname], float)[te])))
                    chk["pred"] = max(chk["pred"], d)
                    chk["n_pred"] += 1
                    if not d <= tol:
                        note("prediction", target=tname, fold=fi, max_abs_diff=d)
                    if is_final:
                        sp = sdoc["selections"][tname]["params"]
                        p_new = dict(c["serialized"])
                        for k in KRR_PARAMS:
                            d = float(np.max(np.abs(np.asarray(p_new[k], float) - np.asarray(sp[k], float))))
                            chk["par"] = max(chk["par"], d)
                            if not d <= tol:
                                note("final_parameter", target=tname, parameter=k, max_abs_diff=d)
                        chk["n_par"] += 1
    for t in diagnostics:
        diagnostics[t].sort(key=lambda e: e["fold"])

    verify = None
    if a.check_config:
        verify = dict(config=a.check_config, stored=os.path.abspath(a.stored), stored_grid=stored_grid,
                      tolerance=tol, checked_target_folds=chk["n"], selection_differences=chk["sel"],
                      max_abs_inner_mse_diff=chk["mse"], max_abs_krr_hyperparameter_diff=chk["hp"],
                      krr_selected_target_folds=chk["n_pred"], max_abs_prediction_diff=chk["pred"],
                      final_krr_fits_checked=chk["n_par"], max_abs_final_parameter_diff=chk["par"],
                      n_invalid_selection_moves=len(invalid), n_mismatches=len(chk["mism"]),
                      mismatches=chk["mism"][:5000], passed=len(chk["mism"]) == 0 and not invalid)
        with open(stem + ".verify.json.tmp", "w", encoding="utf-8") as f:
            json.dump(verify, f, indent=1)
        os.replace(stem + ".verify.json.tmp", stem + ".verify.json")
        print(f"CHECK {a.check_config} vs stored {stored_grid}: {chk['n']} target-folds, selection differences "
              f"{chk['sel']}, max |d KRR inner MSE| {chk['mse']:.3e}, max |d KRR hp| {chk['hp']:.3e}, "
              f"KRR-selected folds {chk['n_pred']} max |d pred| {chk['pred']:.3e}, final fits {chk['n_par']} "
              f"max |d param| {chk['par']:.3e}, mismatches {len(chk['mism'])}", flush=True)
    with open(stem + ".krr_edges.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["dataset", "scheme", "target", "fold", "krr_selected", "end", "gamma_mult", "alpha",
                "max_abs_change_sd", "min_eigenvalue", "max_eigenvalue"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for e in sorted(edges, key=lambda e: (e["target"], e["fold"])):
            w.writerow({k: e.get(k) for k in cols})
    references = {}
    if is_final and new_reference is not None:
        rdir = os.path.join(a.out_dir, "references")
        os.makedirs(rdir, exist_ok=True)
        path = os.path.join(rdir, f"{a.dataset}_KRR_reference{suffix}.npz")
        arrays = {k: np.asarray(v) for k, v in new_reference.items()}
        rows_, cols_ = np.asarray(new_reference["final_train_rows"], int), np.asarray(new_reference["final_cols"], int)
        mean_, scale_ = np.asarray(new_reference["final_mean"], float), np.asarray(new_reference["final_scale"], float)
        block = np.asarray(G_raw, float)[np.ix_(rows_, cols_)]
        block = np.where(np.isfinite(block), block, mean_)
        arrays["G_train_std"] = (block - mean_) / scale_
        np.savez_compressed(path, **arrays)
        references["KRR"] = os.path.basename(path)
    save = dict(oof=oof[names[0]], target_ids=np.asarray(target_ids),
                target_names=np.asarray([targets[i] for i in target_ids], dtype=object),
                folds_run=np.asarray(fold_ids))
    for nm in names[1:]:
        save["oof_" + nm.replace(".", "_")] = oof[nm]
    for nm in names:
        save["krr_oof_" + nm.replace(".", "_")] = krr_oof[nm]
    np.savez_compressed(stem + ".tmp.npz", **save)
    os.replace(stem + ".tmp.npz", stem + ".npz")
    payload = dict(dataset=a.dataset, scheme=a.scheme, n_targets=len(target_ids), grid_config=names[0],
                   verify_config=list(names[1:]), krr_only=True, stored=os.path.abspath(a.stored),
                   stored_grid=stored_grid, grids=plan.describe(), folds_run=fold_ids,
                   diagnostics=diagnostics, selections=selections, nested_selections=nested_selections,
                   references=references, invalid_selection_moves=invalid,
                   verification=None if verify is None else {k: v for k, v in verify.items() if k != "mismatches"},
                   wall_s=wall, environment=dict(python=sys.version.split()[0], numpy=np.__version__,
                                                 host=platform.node(), argv=sys.argv))
    with open(stem + ".json.tmp", "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(stem + ".json.tmp", stem + ".json")
    print("wrote", stem + ".json", stem + ".npz", flush=True)
    if invalid:
        print(f"ERROR: {len(invalid)} target-folds left a stored KRR selection (KRR grid not nested)", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
