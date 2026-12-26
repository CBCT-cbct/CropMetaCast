"""group_decomposition_summary.py -- dataset-level summaries of group_structure_decomposition.py outputs.

Inputs: one per-target decomposition CSV per dataset (group_structure_decomposition.py --dest).
Outputs (in --dest-dir):
  group_decomposition_per_target.csv        all inputs stacked
  group_decomposition_summary.csv           per dataset, grouping and partition: medians over targets of
                                            r_total, r_between, r_within, eta2_obs, part_between, part_within;
                                            median between-group share of r (part_between / r_total); share
                                            of targets with part_between > part_within; relatedness-fold
                                            coverage of the groups (folds whose training lines miss a whole
                                            group, lines in such groups, groups absent per fold)
  group_decomposition_random_vs_relatedness.csv  per dataset and grouping: median r under the pooled random
                                            and the relatedness partition, median drop and its between / within
                                            parts, and the share of the summed drop that is between groups
Usage: python group_decomposition_summary.py --inputs A.csv B.csv ... --dest-dir OUT
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--dest-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.dest_dir, exist_ok=True)
    dec = pd.concat([pd.read_csv(p) for p in a.inputs], ignore_index=True)
    dec.to_csv(os.path.join(a.dest_dir, "group_decomposition_per_target.csv"), index=False)
    rel = dec[dec.partition == "relatedness"].groupby(["dataset", "grouping"]).agg(
        relatedness_folds=("relatedness_folds", "first"), folds_missing_whole_group=("folds_missing_whole_group", "first"),
        lines_in_groups_absent_from_training=("lines_in_groups_absent_from_training", "first"),
        groups_absent_by_fold=("groups_absent_by_fold", "first")).reset_index()
    med = dec.groupby(["dataset", "grouping", "partition"]).agg(
        n_targets=("target", "size"), r_total=("r_total", "median"), r_between=("r_between", "median"),
        r_within=("r_within", "median"), eta2_obs=("eta2_obs", "median"), part_between=("part_between", "median"),
        part_within=("part_within", "median"), n_groups=("n_groups", "first")).reset_index()
    d2 = dec.assign(between_share=dec.part_between / dec.r_total, bg=dec.part_between > dec.part_within)
    extra = d2.groupby(["dataset", "grouping", "partition"]).agg(
        between_share_of_r=("between_share", "median"), frac_targets_between_gt_within=("bg", "mean")).reset_index()
    med = med.merge(extra, on=["dataset", "grouping", "partition"]).merge(rel, on=["dataset", "grouping"], how="left")
    med.to_csv(os.path.join(a.dest_dir, "group_decomposition_summary.csv"), index=False)
    rows = []
    for (ds, g), dd in dec.groupby(["dataset", "grouping"]):
        x = dd[dd.partition == "random_pooled"].set_index("target")
        y = dd[dd.partition == "relatedness"].set_index("target").reindex(x.index)
        dr, db, dw = x.r_total - y.r_total, x.part_between - y.part_between, x.part_within - y.part_within
        rows.append(dict(dataset=ds, grouping=g, n_targets=len(x), med_r_random=x.r_total.median(),
                         med_r_related=y.r_total.median(), med_drop=dr.median(), med_drop_between=db.median(),
                         med_drop_within=dw.median(),
                         share_of_total_drop_between=float(db.sum() / dr.sum()) if dr.sum() != 0 else np.nan,
                         med_rB_random=x.r_between.median(), med_rB_related=y.r_between.median(),
                         med_rW_random=x.r_within.median(), med_rW_related=y.r_within.median(),
                         med_eta2=x.eta2_obs.median()))
    pd.DataFrame(rows).to_csv(os.path.join(a.dest_dir, "group_decomposition_random_vs_relatedness.csv"), index=False)
    print(len(dec), len(med), len(rows))


if __name__ == "__main__":
    main()
