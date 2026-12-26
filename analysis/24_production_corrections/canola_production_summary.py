"""canola_production_summary.py -- per-model accuracy, interval and signal summary of one complete
canola_production_run.py output, computed with the unchanged release aggregation code.

Per target: selected family per outer split and for the final fit; random-partition r and R2
(the 10 outer splits of the two 5-fold repeats pooled, line-clustered bootstrap CI, as
canola_production_aggregate.py defines them); relatedness-partition r and R2 (5 kinship-cluster
folds pooled, bootstrap CI); CV+ q90 and coverage (finite-sample rank quantile, leave-one-fold-out
over the 10 random folds); no-signal flag (standard deviation of the final model's predictions
over its training lines < 1e-6 x standard deviation of the training labels). Optionally the values
on previously released model cards are joined for comparison.

Also writes the out-of-fold predictions (random repeat 0, random repeat 1, relatedness
partition) and the final in-sample predictions as one NPZ.

Usage:
  python canola_production_summary.py --production-code ../11_production_models --run OUT \
      --data DATA.npz --meta META.json --dataset-tag RIPR_leaf --dest-dir DEST [--release-cards CARDS]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

RANDOM = [f"random_rep{r}_fold{f}" for r in (0, 1) for f in range(5)]
GENETIC = [f"genetic_fold{f}" for f in range(5)]
NO_SIGNAL_THRESHOLD = 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--production-code", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--dataset-tag", required=True)
    ap.add_argument("--dest-dir", required=True)
    ap.add_argument("--release-cards", default=None)
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.production_code))
    import canola_production_aggregate as agg

    os.makedirs(a.dest_dir, exist_ok=True)
    with open(a.meta, encoding="utf-8") as f:
        meta = json.load(f)
    M = np.load(a.data)["M"].astype(float)
    n, n_t = M.shape
    rows, status = agg.build_accuracy_table(a.run, meta, M)

    splits = {s: pickle.load(open(os.path.join(a.run, f"{s}.pkl"), "rb")) for s in RANDOM + GENETIC + ["final"]}
    oof = {k: np.full((n, n_t), np.nan) for k in ("random_rep0", "random_rep1", "relatedness")}
    fold_of = {k: np.full(n, -1, int) for k in oof}
    for s in RANDOM + GENETIC:
        key = "relatedness" if s.startswith("genetic") else s[:11]
        fi = int(s[-1])
        te = splits[s]["test_idx"]
        fold_of[key][te] = fi
        for t, res in splits[s]["results"].items():
            oof[key][te, int(t)] = res["pred"]
    final_pred = np.full((n, n_t), np.nan)
    fin = splits["final"]
    for t, res in fin["results"].items():
        final_pred[fin["test_idx"], int(t)] = res["pred"]
    np.savez_compressed(os.path.join(a.dest_dir, f"{a.dataset_tag}_oof_predictions.npz"),
                        line_ids=np.asarray(meta.get("lines", [])), targets=np.asarray(meta["m_ids"]),
                        observed=M, final_in_sample=final_pred,
                        random_rep0_fold=fold_of["random_rep0"], random_rep1_fold=fold_of["random_rep1"],
                        relatedness_fold=fold_of["relatedness"], **oof)

    old = {}
    if a.release_cards:
        for p in glob.glob(os.path.join(a.release_cards, f"{a.dataset_tag}_*.json")):
            with open(p, encoding="utf-8") as f:
                cd = json.load(f)
            old[cd["target"]] = cd

    out = []
    for ti, row in enumerate(rows):
        target = row["target"]
        y = M[:, ti]
        tr = np.isfinite(y)
        p_fin = final_pred[:, ti]
        sd_ratio = float(np.std(p_fin[tr]) / np.std(y[tr])) if np.std(y[tr]) > 0 else np.nan
        conf = row.get("random_conformal") or {}
        rec = dict(target=target, final_family=row.get("final_selected_family"),
                   random_families=";".join(row["random_selected_families"]),
                   relatedness_families=";".join(row["genetic_selected_families"]),
                   random_r=row["random_r"], random_r_lo=row["random_r_lo"], random_r_hi=row["random_r_hi"],
                   random_R2=row["random_R2"], random_R2_lo=row["random_R2_lo"], random_R2_hi=row["random_R2_hi"],
                   relatedness_r=row["genetic_r"], relatedness_r_lo=row["genetic_r_lo"], relatedness_r_hi=row["genetic_r_hi"],
                   relatedness_R2=row["genetic_R2"], relatedness_R2_lo=row["genetic_R2_lo"], relatedness_R2_hi=row["genetic_R2_hi"],
                   q90=conf.get("q90"), coverage=conf.get("coverage"),
                   calibration_coverage=conf.get("calibration_coverage"),
                   prediction_sd_over_trait_sd=sd_ratio, no_predictive_signal=bool(sd_ratio < NO_SIGNAL_THRESHOLD))
        if target in old:
            cd = old[target]
            rec.update(release_family=cd["selected_family"], release_random_r=cd["cv_metrics"]["random"].get("r"),
                       release_random_R2=cd["cv_metrics"]["random"].get("R2"),
                       release_relatedness_r=cd["cv_metrics"]["genetic"].get("r"),
                       release_relatedness_R2=cd["cv_metrics"]["genetic"].get("R2"),
                       release_q90=(cd.get("conformal") or {}).get("q90"),
                       release_coverage=(cd.get("conformal") or {}).get("coverage"),
                       release_no_predictive_signal=cd.get("no_predictive_signal"))
        out.append(rec)
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(a.dest_dir, f"{a.dataset_tag}_production_metrics.csv"), index=False)
    summary = dict(dataset=a.dataset_tag, n_targets=n_t, status=status,
                   median_random_r=float(np.nanmedian(df["random_r"])),
                   median_relatedness_r=float(np.nanmedian(df["relatedness_r"])),
                   median_random_R2=float(np.nanmedian(df["random_R2"])),
                   median_relatedness_R2=float(np.nanmedian(df["relatedness_R2"])),
                   final_families=df["final_family"].value_counts().to_dict(),
                   n_no_predictive_signal=int(df["no_predictive_signal"].sum()))
    if old:
        summary.update(release_median_random_r=float(np.nanmedian(df["release_random_r"])),
                       release_median_relatedness_r=float(np.nanmedian(df["release_relatedness_r"])),
                       release_median_random_R2=float(np.nanmedian(df["release_random_R2"])),
                       release_median_relatedness_R2=float(np.nanmedian(df["release_relatedness_R2"])),
                       n_final_family_changed=int((df["final_family"] != df["release_family"]).sum()))
    with open(os.path.join(a.dest_dir, f"{a.dataset_tag}_production_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=str)
    print(json.dumps(summary, default=str))


if __name__ == "__main__":
    main()
