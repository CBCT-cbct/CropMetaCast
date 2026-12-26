"""canola_rerun_identity.py -- compare two complete runs of canola_production_run.py value by value.

Checks, for every outer split and target: identical outer train/test indices, identical selected
family, the maximum absolute difference of the outer-test prediction, of every candidate's inner
MSE and, for the final (all-line) fit, of every stored array and scalar of every candidate. The
pickled bytes can differ between runs (dictionary insertion order follows task completion order),
so files are compared by content, not by hash.

Usage:
  python canola_rerun_identity.py --run-a OUT_A --run-b OUT_B --label-a A --label-b B --dest report.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np

SPLITS = ([f"random_rep{r}_fold{f}" for r in (0, 1) for f in range(5)]
          + [f"genetic_fold{f}" for f in range(5)] + ["final"])


def _load(out_dir, name):
    with open(os.path.join(out_dir, f"{name}.pkl"), "rb") as f:
        return pickle.load(f)


def _arr_diff(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.abs(np.where(both_nan, 0.0, a - b))
    return float(np.nanmax(d)) if d.size else 0.0


def _compare_fit(fa, fb):
    """Max abs difference over all numeric entries of two candidate result dicts."""
    worst = 0.0
    keys = sorted(set(fa) | set(fb))
    for k in keys:
        if k not in fa or k not in fb:
            return float("inf"), f"missing key {k}"
        va, vb = fa[k], fb[k]
        if k == "model":                      # sklearn estimator: compare learned arrays
            worst = max(worst, _arr_diff(va.coef_, vb.coef_), abs(float(va.intercept_) - float(vb.intercept_)))
            continue
        if isinstance(va, (bool, np.bool_)):
            if bool(va) != bool(vb):
                return float("inf"), f"bool {k}"
            continue
        if isinstance(va, (int, float, np.integer, np.floating, np.ndarray, list, tuple)):
            worst = max(worst, _arr_diff(va, vb))
    return worst, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-a", required=True)
    ap.add_argument("--run-b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()

    rep = dict(run_a=a.label_a, run_b=a.label_b, splits={}, problems=[])
    max_pred = max_mse = max_final = 0.0
    n_units = n_same_family = 0
    for s in SPLITS:
        pa, pb = _load(a.run_a, s), _load(a.run_b, s)
        same_idx = (np.array_equal(pa["train_idx"], pb["train_idx"]) and np.array_equal(pa["test_idx"], pb["test_idx"]))
        if not same_idx:
            rep["problems"].append(f"{s}: outer indices differ")
        srec = dict(indices_identical=bool(same_idx), targets={})
        for t in sorted(set(pa["results"]) | set(pb["results"])):
            ra, rb = pa["results"].get(t), pb["results"].get(t)
            if ra is None or rb is None or ra.get("error") or rb.get("error"):
                rep["problems"].append(f"{s}/{t}: missing or error")
                continue
            n_units += 1
            same_fam = ra["best"] == rb["best"]
            n_same_family += int(same_fam)
            dp = _arr_diff(ra["pred"], rb["pred"])
            dm = max(abs(float(ra["inner_mse"][k]) - float(rb["inner_mse"][k])) if np.isfinite(ra["inner_mse"][k]) or np.isfinite(rb["inner_mse"][k]) else 0.0
                     for k in ra["inner_mse"])
            rec = dict(family_a=ra["best"], family_b=rb["best"], pred_max_abs_diff=dp, inner_mse_max_abs_diff=dm)
            if s == "final":
                df = 0.0
                for fam in ra["full_results"]:
                    d, err = _compare_fit(ra["full_results"][fam], rb["full_results"][fam])
                    if err:
                        rep["problems"].append(f"final/{t}/{fam}: {err}")
                    df = max(df, d)
                rec["final_fit_max_abs_diff"] = df
                max_final = max(max_final, df)
            max_pred, max_mse = max(max_pred, dp), max(max_mse, dm)
            srec["targets"][str(t)] = rec
        rep["splits"][s] = srec
    rep.update(n_units=n_units, n_same_family=n_same_family, prediction_max_abs_diff=max_pred,
               inner_mse_max_abs_diff=max_mse, final_fit_max_abs_diff=max_final,
               identical_within_1e_12=bool(max(max_pred, max_mse, max_final) <= 1e-12 and n_same_family == n_units
                                           and not rep["problems"]))
    with open(a.dest, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: rep[k] for k in ("run_a", "run_b", "n_units", "n_same_family", "prediction_max_abs_diff",
                                          "inner_mse_max_abs_diff", "final_fit_max_abs_diff",
                                          "identical_within_1e_12")}))
    print("problems:", rep["problems"][:10])


if __name__ == "__main__":
    main()
