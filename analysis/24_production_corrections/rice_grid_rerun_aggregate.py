"""rice_grid_rerun_aggregate.py -- merge the per-fold outputs of the corrected rice production run
(v1.1 grids with the v1.0 grids evaluated in the same pass) and compare with the stored v1.0 results.

Inputs:
  --run-dir    outputs of rice_production_run.py: <dataset>_<scheme>_fold<k>.json/.npz for the outer
               schemes and <dataset>_final[...].json/.npz for the final fits (one file per fold or one
               per scheme), or of rice_krr_rerun.py (same layout; second-round KRR grids). The grid name
               recorded in the merged files is the run's own (grid_config of its result files).
  --reference  stored v1.0 results: <dataset>_<scheme>.diag.json and .npz
  --data-dir   production inputs (<dataset>.npz, <dataset>_folds.json)
  --out-dir    destination
Outputs:
  <dataset>_<scheme>.npz/.json        merged v1.1 results in the v1.0 file layout (oof, target_ids,
                                      target_names; diagnostics, selections)
  verification_summary.csv            built-in regression check of every fold (v1.0 grid vs stored)
  model_changes_<dataset>.csv         per target: v1.0 and v1.1 final family and hyperparameters, outer
                                      r and R2 (random mean of two repeats; relatedness), q90, coverage
  model_change_summary.csv            counts of changed final models by dataset and family
Metric definitions are those of rice_production_aggregate.py.
2026-12-08: --old-config / --reference-layout / --old-label / --new-label compare a later run with any nested
configuration and a stored merge of this script (e.g. the v1.3 run with v1.2b and reports/step3/rice_v12);
the defaults reproduce the earlier behaviour (v1.0, stored .diag.json, column suffixes v1_0 / v1_1). Per-fold
<file>.verify.json records are added to verification_summary.csv when the run file carries none.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

SCHEMES = ("random0", "random1", "genetic", "final")
HERE = os.path.dirname(os.path.abspath(__file__))


def same_hp(a, b, tol=1e-8):
    """Hyperparameter records agree: same keys, numeric values equal within a relative tolerance (fitted
    continuous quantities such as stacking weights may differ in the last digits), others identical."""
    a, b = a or {}, b or {}
    if set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if abs(float(x) - float(y)) > tol * max(1.0, abs(float(x)), abs(float(y))):
                return False
        elif x != y:
            return False
    return True


def load_runs(run_dir, dataset, scheme):
    files = sorted(glob.glob(os.path.join(run_dir, f"{dataset}_{scheme}*.json")))
    files = [f for f in files if not f.endswith(".verify.json")]
    merged = dict(diagnostics={}, selections={}, oof=None, oof_v10=None, verify=[])
    target_ids = None
    for jf in files:
        with open(jf, encoding="utf-8") as f:
            doc = json.load(f)
        z = np.load(jf[:-5] + ".npz", allow_pickle=True)
        ids = [int(t) for t in z["target_ids"]]
        if merged["oof"] is None:
            n = z["oof"].shape[1]
            target_ids = ids
            names = [str(x) for x in z["target_names"]]
            merged["oof"] = np.full((len(ids), n), np.nan)
            merged["oof_v10"] = np.full((len(ids), n), np.nan)
            merged["names"] = names
        assert ids == target_ids, "target sets differ between fold files"
        filled = ~np.isnan(z["oof"])
        merged["oof"][filled] = z["oof"][filled]
        if "oof_v1_0" in z.files:
            merged["oof_v10"][filled] = z["oof_v1_0"][filled]
        for t, entries in doc["diagnostics"].items():
            merged["diagnostics"].setdefault(t, []).extend(entries)
        merged["selections"].update(doc.get("selections", {}))
        if doc.get("verification"):
            merged["verify"].append(dict(file=os.path.basename(jf), **doc["verification"]))
        elif os.path.exists(jf[:-5] + ".verify.json"):
            with open(jf[:-5] + ".verify.json", encoding="utf-8") as f:
                merged["verify"].append(dict(file=os.path.basename(jf[:-5] + ".verify.json"), **json.load(f)))
        merged["grids"] = doc.get("grids")
        merged["grid_config"] = doc.get("grid_config", "v1.1")
    for t in merged["diagnostics"]:
        merged["diagnostics"][t].sort(key=lambda e: e["fold"])
    merged["target_ids"] = target_ids
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--production-code", default=os.path.join(HERE, "..", "11_production_models"))
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--datasets", default="Rice210,HZAU_leaf,HZAU_grain")
    ap.add_argument("--old-config", default="v1.0", help="nested configuration under 'verify' compared with")
    ap.add_argument("--reference-layout", default="diag", choices=("diag", "merged"),
                    help="diag: stored v1.0 <dataset>_<scheme>.diag.json/.npz; merged: <dataset>_<scheme>.json/.npz of this script")
    ap.add_argument("--old-label", default="v1_0")
    ap.add_argument("--new-label", default="v1_1")
    a = ap.parse_args()
    OC, OL, NL = a.old_config, a.old_label, a.new_label
    sys.path.insert(0, os.path.abspath(a.production_code))
    import rice_production_aggregate as agg
    from rice_production_run import load_bundle
    os.makedirs(a.out_dir, exist_ok=True)
    ver_rows, change_rows = [], []
    for ds in a.datasets.split(","):
        z, folds = load_bundle(ds, a.data_dir)
        Y = np.asarray(z["Y"], float)
        targets = [str(t) for t in z["targets"]]
        new, old = {}, {}
        for scheme in SCHEMES:
            m = load_runs(a.run_dir, ds, scheme)
            n_folds = 1 if scheme == "final" else 5
            for t, e in m["diagnostics"].items():
                assert sorted(x["fold"] for x in e) == list(range(n_folds)), f"{ds} {scheme} {t}: folds incomplete"
            names = m["names"]
            new[scheme] = dict(oof={t: m["oof"][i] for i, t in enumerate(names)}, diagnostics=m["diagnostics"],
                               selections=m["selections"])
            if a.reference_layout == "diag":
                with open(os.path.join(a.reference, f"{ds}_{scheme}.diag.json"), encoding="utf-8") as f:
                    ref = json.load(f)
                ref_sel = {t: dict(selected=s) for t, s in ref.get("selected_final", {}).items()}
            else:
                with open(os.path.join(a.reference, f"{ds}_{scheme}.json"), encoding="utf-8") as f:
                    ref = json.load(f)
                ref_sel = ref.get("selections", {})
            rz = np.load(os.path.join(a.reference, f"{ds}_{scheme}.npz"), allow_pickle=True)
            ref_names = [str(x) for x in rz["target_names"]]
            old[scheme] = dict(oof={t: rz["oof"][i] for i, t in enumerate(ref_names)}, diagnostics=ref["diagnostics"],
                               selections=ref_sel)
            # merged v1.1 file in the v1.0 layout
            np.savez_compressed(os.path.join(a.out_dir, f"{ds}_{scheme}.npz"), oof=m["oof"],
                                target_ids=np.asarray(m["target_ids"]), target_names=np.asarray(names, dtype=object))
            with open(os.path.join(a.out_dir, f"{ds}_{scheme}.json"), "w", encoding="utf-8") as f:
                json.dump(dict(dataset=ds, scheme=scheme, n_targets=len(names), grid_config=m.get("grid_config", "v1.1"), grids=m["grids"],
                               diagnostics=m["diagnostics"], selections=m["selections"]), f)
            for v in m["verify"]:
                ver_rows.append(dict(dataset=ds, scheme=scheme, **{k: v.get(k) for k in (
                    "file", "config", "checked_target_folds", "selection_differences", "max_abs_inner_mse_diff",
                    "max_abs_prediction_diff", "n_mismatches", "passed")}))
            # fold-level selections of the v1.0 grid inside the run vs the stored ones
            if scheme != "final":
                n_diff = sum(1 for t, e in m["diagnostics"].items() for x in e
                             if x["verify"][OC]["selected"] != [r for r in old[scheme]["diagnostics"][t] if int(r["fold"]) == x["fold"]][0]["selected"])
                ver_rows.append(dict(dataset=ds, scheme=scheme, file="all folds", config=f"{OC} selections vs stored",
                                     selection_differences=n_diff, passed=n_diff == 0))
        acc_new = agg.honest_accuracy_table(ds, targets, Y, new).set_index("target")
        acc_old = agg.honest_accuracy_table(ds, targets, Y, old).set_index("target")
        conf_new = agg.cv_plus_intervals(ds, targets, Y, new)
        conf_old = agg.cv_plus_intervals(ds, targets, Y, old)
        fold_changes = {t: sum(1 for x in new["random0"]["diagnostics"][t] + new["random1"]["diagnostics"][t] +
                               new["genetic"]["diagnostics"][t]
                               if (x["selected"] != x["verify"][OC]["selected"] or
                                   not same_hp(x["hyperparameters"][x["selected"]],
                                               x["verify"][OC]["hyperparameters"][x["selected"]])))
                        for t in targets}
        for t in targets:
            fin = new["final"]["diagnostics"][t][0]
            fam_new, fam_old = fin["selected"], fin["verify"][OC]["selected"]
            hp_new = fin["hyperparameters"][fam_new]
            hp_old = fin["verify"][OC]["hyperparameters"][fam_old]
            changed = (fam_new != fam_old) or not same_hp(hp_new, hp_old)
            an, ao = acc_new.loc[t], acc_old.loc[t]
            cn, co = conf_new.get(t) or {}, conf_old.get(t) or {}
            change_rows.append({"dataset": ds, "target": t, f"family_{OL}": fam_old, f"family_{NL}": fam_new,
                                f"hyperparameters_{OL}": json.dumps(hp_old), f"hyperparameters_{NL}": json.dumps(hp_new),
                                "final_model_changed": bool(changed), "family_changed": fam_new != fam_old,
                                "outer_fold_selections_changed": int(fold_changes[t]),
                                f"r_random_{OL}": ao.r_random_mean, f"r_random_{NL}": an.r_random_mean,
                                f"R2_random_{OL}": ao.r2_random_mean, f"R2_random_{NL}": an.r2_random_mean,
                                f"r_relatedness_{OL}": ao.r_genetic, f"r_relatedness_{NL}": an.r_genetic,
                                f"R2_relatedness_{OL}": ao.r2_genetic, f"R2_relatedness_{NL}": an.r2_genetic,
                                f"q90_{OL}": co.get("q90"), f"q90_{NL}": cn.get("q90"),
                                f"coverage_{OL}": co.get("coverage"), f"coverage_{NL}": cn.get("coverage")})
        pd.DataFrame([r for r in change_rows if r["dataset"] == ds]).to_csv(
            os.path.join(a.out_dir, f"model_changes_{ds}.csv"), index=False)
    ch = pd.DataFrame(change_rows)
    pd.DataFrame(ver_rows).to_csv(os.path.join(a.out_dir, "verification_summary.csv"), index=False)
    summ = []
    for (ds, f_old, f_new), g in ch[ch.final_model_changed].groupby(["dataset", f"family_{OL}", f"family_{NL}"]):
        summ.append({"dataset": ds, f"family_{OL}": f_old, f"family_{NL}": f_new, "n_changed": len(g),
                     "median_dR2_random": float((g[f"R2_random_{NL}"] - g[f"R2_random_{OL}"]).median()),
                     "median_dR2_relatedness": float((g[f"R2_relatedness_{NL}"] - g[f"R2_relatedness_{OL}"]).median())})
    pd.DataFrame(summ).to_csv(os.path.join(a.out_dir, "model_change_summary.csv"), index=False)
    tot = ch.groupby("dataset").agg(**{"n_models": ("target", "size"), "n_changed": ("final_model_changed", "sum"),
                                       "n_family_changed": ("family_changed", "sum"),
                                       f"median_r_random_{OL}": (f"r_random_{OL}", "median"), f"median_r_random_{NL}": (f"r_random_{NL}", "median"),
                                       f"median_r_relatedness_{OL}": (f"r_relatedness_{OL}", "median"),
                                       f"median_r_relatedness_{NL}": (f"r_relatedness_{NL}", "median")})
    tot.to_csv(os.path.join(a.out_dir, "model_change_totals.csv"))
    print(tot.to_string())


if __name__ == "__main__":
    main()
