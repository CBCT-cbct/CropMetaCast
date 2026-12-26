"""gate_compare_rice.py -- equivalence gate for the shared-computation production code.

Compares the v1.0-grid results of a rice_production_run.py run (primary or verify configuration
"v1.0") with an independent complete re-run of the v1.0 release code that stored, for every target,
outer fold and candidate family, the inner-CV MSE, the selected hyperparameters and the outer-test
predictions (AUDIT_RESULTS/<dataset>/<scheme>/batch_*.json and .npz).

Checks per (target, outer fold): identical selected family; every family's hyperparameters equal
(relative difference <= --tolerance); every family's inner-CV MSE within --tolerance; the selected
family's outer-test predictions within --tolerance. Also reads the run's own .verify.json (comparison
with the stored release results). Writes DEST.json (summary) and DEST.csv (every difference).

Usage:
  python gate_compare_rice.py --run RUN.json --run-npz RUN.npz --config v1.0 --audit AUDIT_RESULTS \
      --dataset HZAU_leaf --scheme random0 --dest DEST
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def rel_diff(a, b):
    if a is None and b is None:
        return 0.0
    if a is None or b is None:
        return np.inf
    a, b = float(a), float(b)
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--run-npz", required=True)
    ap.add_argument("--config", default="v1.0")
    ap.add_argument("--audit", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--scheme", required=True)
    ap.add_argument("--tolerance", type=float, default=1e-10)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    with open(a.run, encoding="utf-8") as f:
        run = json.load(f)
    z = np.load(a.run_npz, allow_pickle=True)
    key = "oof" if run["grid_config"] == a.config else "oof_" + a.config.replace(".", "_")
    run_oof = {int(t): z[key][i] for i, t in enumerate(z["target_ids"])}
    name_to_id = {str(n): int(t) for n, t in zip(z["target_names"], z["target_ids"])}

    audit_dir = os.path.join(a.audit, a.dataset, a.scheme)
    axes = json.load(open(os.path.join(audit_dir, "axes.json"), encoding="utf-8"))
    audit = {}
    for path in sorted(glob.glob(os.path.join(audit_dir, "batch_*.json"))):
        b = json.load(open(path, encoding="utf-8"))
        zz = np.load(path[:-5] + ".npz")
        for i, (t, d) in enumerate(zip(b["targets"], b["diagnostics"])):
            audit[str(t)] = (d, zz["candidate_predictions"][i], zz["selected_predictions"][i])
    families = axes["families"]
    folds = axes["folds"]

    diffs = []
    n = dict(target_folds=0, selected_diff=0, hyper_diff=0, mse_diff=0, pred_diff=0)
    max_mse = max_hp = max_pred = max_cand_pred = 0.0
    for tname, entries in run["diagnostics"].items():
        d_audit, cand_pred, sel_pred = audit[tname]
        by_fold = {int(e["fold"]): e for e in d_audit}
        for e in entries:
            fi = int(e["fold"])
            new = e if run["grid_config"] == a.config else e["verify"][a.config]
            old = by_fold[fi]
            n["target_folds"] += 1
            if new["selected"] != old["selected"]:
                n["selected_diff"] += 1
                diffs.append(dict(target=tname, fold=fi, kind="selected", new=new["selected"], audit=old["selected"]))
            for fam, v_old in old["inner_mse"].items():
                v_new = new["inner_mse"].get(fam)
                dd = abs(v_new - v_old) if (v_new is not None and v_old is not None) else (0.0 if v_new == v_old else np.inf)
                max_mse = max(max_mse, dd)
                if not dd <= a.tolerance:
                    n["mse_diff"] += 1
                    diffs.append(dict(target=tname, fold=fi, kind="inner_mse", family=fam, new=v_new, audit=v_old))
            for fam, hp_old in old["candidates_hyperparameters"].items():
                hp_new = new["hyperparameters"].get(fam, {})
                for k, v_old in hp_old.items():
                    rd = rel_diff(hp_new.get(k), v_old)
                    max_hp = max(max_hp, rd)
                    if not rd <= a.tolerance:
                        n["hyper_diff"] += 1
                        diffs.append(dict(target=tname, fold=fi, kind="hyperparameter", family=fam, parameter=k,
                                          new=hp_new.get(k), audit=v_old))
            te = np.asarray(folds[fi]["test_row_ids"], int)
            ti = name_to_id[tname]
            dp = float(np.max(np.abs(run_oof[ti][te] - sel_pred[te])))
            max_pred = max(max_pred, dp)
            if not dp <= a.tolerance:
                n["pred_diff"] += 1
                diffs.append(dict(target=tname, fold=fi, kind="prediction", max_abs_diff=dp))
            j = families.index(new["selected"])
            max_cand_pred = max(max_cand_pred, float(np.max(np.abs(cand_pred[j][te] - run_oof[ti][te]))))
    verify_path = a.run[:-5] + ".verify.json"
    verify = json.load(open(verify_path, encoding="utf-8")) if os.path.exists(verify_path) else None
    summary = dict(dataset=a.dataset, scheme=a.scheme, config=a.config, run=a.run, audit=audit_dir,
                   tolerance=a.tolerance, counts=n, max_abs_inner_mse_diff=max_mse,
                   max_rel_hyperparameter_diff=max_hp, max_abs_prediction_diff=max_pred,
                   max_abs_prediction_diff_vs_audit_candidate=max_cand_pred,
                   stored_release_check=None if verify is None else {k: v for k, v in verify.items() if k != "mismatches"},
                   passed=(n["selected_diff"] == 0 and n["hyper_diff"] == 0 and n["mse_diff"] == 0 and n["pred_diff"] == 0
                           and (verify is None or verify.get("passed", False))))
    with open(a.dest + ".json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    pd.DataFrame(diffs).to_csv(a.dest + ".csv", index=False)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
