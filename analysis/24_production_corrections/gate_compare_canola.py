"""gate_compare_canola.py -- equivalence gate for the corrected canola production code.

Compares the v1.0-grid results computed inside a corrected run (canola_production_run.py with
--verify-config v1.0) with an independent complete re-run of the v1.0 code that stored the
hyperparameters of every candidate family: selected family, inner-CV MSE of every family, outer-test
predictions of the selected family and the hyperparameters of every family (keys present in both
records; relative tolerance for nonzero values, absolute tolerance otherwise).

Usage:
  python gate_compare_canola.py --run RUN_DIR --audit AUDIT_DIR --splits random_rep0_fold0 \
      --config v1.0 --dest PREFIX [--tolerance 1e-10]
Writes PREFIX.json (summary) and PREFIX.csv (one row per mismatch; empty when the gate passes). Values missing in
both records (e.g. an inner MSE that is undefined in both) are not compared; their number is reported
separately and they do not enter the maxima.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd


def close(a, b, tol):
    """(agree, difference). The difference is None when both values are missing (nothing to compare:
    counted separately, not part of any maximum) and inf when exactly one of them is missing (a mismatch)."""
    if a is None and b is None:
        return True, None
    if a is None or b is None:
        return False, np.inf
    a, b = float(a), float(b)
    d = abs(a - b)
    scale = max(abs(a), abs(b))
    rel = d / scale if scale > 0 else 0.0
    return (d <= tol) or (rel <= tol), min(d, rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--config", default="v1.0")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--tolerance", type=float, default=1e-10)
    a = ap.parse_args()
    rows, n_checked, n_param_values = [], 0, 0
    max_mse = max_pred = max_param = 0.0
    n_mse_both_missing = n_param_both_missing = 0
    for split in a.splits.split(","):
        with open(os.path.join(a.run, f"{split}.pkl"), "rb") as f:
            run = pickle.load(f)["results"]
        with open(os.path.join(a.audit, f"{split}.pkl"), "rb") as f:
            aud = pickle.load(f)["results"]
        for ti in sorted(run):
            new = run[ti]["verify"][a.config]
            old = aud.get(ti, aud.get(int(ti)))
            n_checked += 1
            if new["best"] != old["best"]:
                rows.append(dict(split=split, target=ti, kind="selected", new=new["best"], audit=old["best"]))
            for fam, v_old in old["inner_mse"].items():
                ok, d = close(new["inner_mse"].get(fam), v_old, a.tolerance)
                if d is None:
                    n_mse_both_missing += 1
                elif np.isfinite(d):
                    max_mse = max(max_mse, d)
                if not ok:
                    rows.append(dict(split=split, target=ti, kind="inner_mse", family=fam,
                                     new=new["inner_mse"].get(fam), audit=v_old))
            d = float(np.max(np.abs(np.asarray(new["pred"], float) - np.asarray(old["pred"], float))))
            max_pred = max(max_pred, d)
            if not d <= a.tolerance:
                rows.append(dict(split=split, target=ti, kind="prediction", max_abs_diff=d))
            for fam, p_old in (old.get("candidate_parameters") or {}).items():
                p_new = new["candidate_parameters"].get(fam, {})
                for k in sorted(set(p_old) & set(p_new)):
                    n_param_values += 1
                    ok, d = close(p_new[k], p_old[k], a.tolerance)
                    if d is None:
                        n_param_both_missing += 1
                    elif np.isfinite(d):
                        max_param = max(max_param, d)
                    if not ok:
                        rows.append(dict(split=split, target=ti, kind="hyperparameter", family=fam, key=k,
                                         new=p_new[k], audit=p_old[k]))
    summary = dict(run=a.run, audit=a.audit, splits=a.splits.split(","), config=a.config, tolerance=a.tolerance,
                   checked_target_splits=n_checked, hyperparameter_values_compared=n_param_values,
                   selection_differences=sum(r["kind"] == "selected" for r in rows),
                   max_inner_mse_diff=max_mse, max_prediction_diff=max_pred, max_hyperparameter_diff=max_param,
                   inner_mse_missing_in_both=n_mse_both_missing, hyperparameter_missing_in_both=n_param_both_missing,
                   n_mismatches=len(rows), passed=len(rows) == 0)
    pd.DataFrame(rows).to_csv(a.dest + ".csv", index=False)
    with open(a.dest + ".json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
