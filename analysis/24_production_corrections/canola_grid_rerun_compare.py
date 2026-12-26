"""canola_grid_rerun_compare.py -- merge the per-split outputs of the corrected canola production run
(v1.1 grids, v1.0 grids verified in the same pass) and list the model changes against v1.0.
--old-config names the nested configuration (stored under 'verify' in every result) that the run is
compared with (default v1.0); --new-label / --old-label set the column suffixes (defaults v1_1 / v1_0), e.g.
--old-config v1.1 --old-label v1_1 --new-label v1_2 for the second-round run.

Inputs:
  --split-dirs   directories holding <split>.pkl (+ verify.json) of the corrected run, one or more per split
  --merged       destination directory for the merged run (one <split>.pkl per split, release layout)
  --new-metrics  per-target metrics of the merged run (canola_production_summary.py output CSV); optional
  --old-metrics  per-target metrics of the v1.0 run (same script on the v1.0 run); optional
  --dataset-tag, --dest-dir
Outputs (dest-dir): <tag>_verification_summary.csv (built-in check of every split against the stored v1.0
run; further verify_<config>.json files of a split directory are added as extra rows), <tag>_model_changes.csv (final family and hyperparameters, v1.0 and v1.1, with outer accuracy when the
metric tables are given), <tag>_model_change_summary.csv.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import shutil

import pandas as pd

SPLITS = [f"random_rep{r}_fold{f}" for r in (0, 1) for f in range(5)] + [f"genetic_fold{f}" for f in range(5)] + ["final"]


def same_hp(a, b, tol=1e-8):
    """Hyperparameter records agree: same keys, values equal within a relative tolerance (fitted
    continuous quantities such as stacking weights may differ in the last digits)."""
    if set(a) != set(b):
        return False
    for k in a:
        x, y = float(a[k]), float(b[k])
        if abs(x - y) > tol * max(1.0, abs(x), abs(y)):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dirs", nargs="+", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--new-metrics", default=None)
    ap.add_argument("--old-metrics", default=None)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--dataset-tag", required=True)
    ap.add_argument("--dest-dir", required=True)
    ap.add_argument("--old-config", default="v1.0")
    ap.add_argument("--old-label", default=None)
    ap.add_argument("--new-label", default="v1_1")
    a = ap.parse_args()
    OL = a.old_label or a.old_config.replace(".", "_")
    NL = a.new_label
    os.makedirs(a.merged, exist_ok=True)
    os.makedirs(a.dest_dir, exist_ok=True)
    with open(a.meta, encoding="utf-8") as f:
        meta = json.load(f)
    found, ver = {}, []
    for d in a.split_dirs:
        for p in glob.glob(os.path.join(d, "*.pkl")):
            s = os.path.basename(p)[:-4]
            if s in SPLITS:
                assert s not in found, f"split {s} found twice"
                found[s] = p
                for vj in [os.path.join(d, "verify.json")] + sorted(glob.glob(os.path.join(d, "verify_*.json"))):
                    if not os.path.exists(vj):
                        continue
                    with open(vj, encoding="utf-8") as f:
                        v = json.load(f)
                    ver.append(dict(split=s, **{k: v.get(k) for k in ("config", "checked", "selection_differences",
                                                                       "max_abs_inner_mse_diff", "max_abs_prediction_diff",
                                                                       "n_mismatches", "passed")}))
    missing = [s for s in SPLITS if s not in found]
    assert not missing, f"missing splits: {missing}"
    for s, p in found.items():
        shutil.copyfile(p, os.path.join(a.merged, f"{s}.pkl"))
    pd.DataFrame(ver).to_csv(os.path.join(a.dest_dir, f"{a.dataset_tag}_verification_summary.csv"), index=False)

    with open(found["final"], "rb") as f:
        fin = pickle.load(f)["results"]
    fold_changes = {}
    for s in SPLITS[:-1]:
        with open(found[s], "rb") as f:
            res = pickle.load(f)["results"]
        for t, r in res.items():
            v = r["verify"][a.old_config]
            ch = r["best"] != v["best"] or not same_hp(r["candidate_parameters"].get(r["best"], {}),
                                                         v["candidate_parameters"].get(v["best"], {}))
            fold_changes[int(t)] = fold_changes.get(int(t), 0) + int(ch)
    rows = []
    for t in sorted(fin, key=int):
        r = fin[t]
        v = r["verify"][a.old_config]
        hp_new = r["candidate_parameters"].get(r["best"], {})
        hp_old = v["candidate_parameters"].get(v["best"], {})
        rows.append({"target": meta["m_ids"][int(t)], f"family_{OL}": v["best"], f"family_{NL}": r["best"],
                     f"hyperparameters_{OL}": json.dumps(hp_old), f"hyperparameters_{NL}": json.dumps(hp_new),
                     "final_model_changed": (r["best"] != v["best"]) or not same_hp(hp_new, hp_old),
                     "family_changed": r["best"] != v["best"], "outer_split_selections_changed": fold_changes.get(int(t), 0)})
    ch = pd.DataFrame(rows)
    keys = ("random_r", "random_R2", "relatedness_r", "relatedness_R2", "q90", "coverage")
    if a.new_metrics and a.old_metrics:
        new = pd.read_csv(a.new_metrics).set_index("target")
        old = pd.read_csv(a.old_metrics).set_index("target")
        for k in keys:
            ch[k + "_" + OL] = ch.target.map(old[k])
            ch[k + "_" + NL] = ch.target.map(new[k])
    ch.to_csv(os.path.join(a.dest_dir, f"{a.dataset_tag}_model_changes.csv"), index=False)
    summ = []
    for (fo, fn), g in ch[ch.final_model_changed].groupby([f"family_{OL}", f"family_{NL}"]):
        rec = {"dataset": a.dataset_tag, f"family_{OL}": fo, f"family_{NL}": fn, "n_changed": len(g)}
        if f"random_R2_{NL}" in g:
            rec.update(median_dR2_random=float((g[f"random_R2_{NL}"] - g[f"random_R2_{OL}"]).median()),
                       median_dR2_relatedness=float((g[f"relatedness_R2_{NL}"] - g[f"relatedness_R2_{OL}"]).median()))
        summ.append(rec)
    pd.DataFrame(summ).to_csv(os.path.join(a.dest_dir, f"{a.dataset_tag}_model_change_summary.csv"), index=False)
    print(json.dumps(dict(dataset=a.dataset_tag, n_models=len(ch), n_changed=int(ch.final_model_changed.sum()),
                          n_family_changed=int(ch.family_changed.sum()),
                          verification_passed=bool(all(v["passed"] for v in ver)), n_verified_splits=len(ver))))


if __name__ == "__main__":
    main()
