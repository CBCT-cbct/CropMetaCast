"""rice210_fallback_vs_main.py -- step 4: accuracy of the Rice210 genotype-only (LIN-G) fallback models
against the main production models of the corrected run.

Inputs: the fallback metrics (rice210_gonly_fallback_metrics.py output: fallback_r_random, fallback_R2_random,
fallback_r_relatedness, fallback_R2_relatedness, and the release-main comparison columns) and the model-change
table of the corrected rice run (rice_grid_rerun_aggregate.py: family_v1_1 and r_/R2_ random / relatedness
_v1_1 = the corrected main model). A fallback card exists only where the corrected main model uses the
transcriptome (LIN-GT, ENET, WK); KRR main models use the genotype only and carry no fallback.
Output: one row per target with the comparison flags, and a JSON summary (counts over targets with a
fallback card, medians of the fallback metrics).

Usage: python rice210_fallback_vs_main.py --fallback-metrics FB.csv --model-changes model_changes_Rice210.csv \\
           --dest OUT.csv
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

FLAGS = ("R2_ge_main_both", "r_ge_main_both", "r_and_R2_ge_main_both", "R2_gain_gt_0.01_both")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fallback-metrics", required=True)
    ap.add_argument("--model-changes", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    fb = pd.read_csv(a.fallback_metrics)
    mc = pd.read_csv(a.model_changes).set_index("target")
    out = fb.copy()
    out["main_family"] = out.target.map(mc.family_v1_1)
    for src, dst in (("r_random_v1_1", "main_r_random"), ("R2_random_v1_1", "main_R2_random"),
                     ("r_relatedness_v1_1", "main_r_relatedness"), ("R2_relatedness_v1_1", "main_R2_relatedness")):
        out[dst] = out.target.map(mc[src])
    out["has_fallback"] = out.main_family.isin(["LIN-GT", "ENET", "WK"])
    out["R2_ge_main_both"] = (out.fallback_R2_random >= out.main_R2_random) & (out.fallback_R2_relatedness >= out.main_R2_relatedness)
    out["r_ge_main_both"] = (out.fallback_r_random >= out.main_r_random) & (out.fallback_r_relatedness >= out.main_r_relatedness)
    out["r_and_R2_ge_main_both"] = out.R2_ge_main_both & out.r_ge_main_both
    out["R2_gain_gt_0.01_both"] = ((out.fallback_R2_random - out.main_R2_random) > 0.01) & \
                                  ((out.fallback_R2_relatedness - out.main_R2_relatedness) > 0.01)
    os.makedirs(os.path.dirname(os.path.abspath(a.dest)), exist_ok=True)
    out.to_csv(a.dest, index=False)
    sub = out[out.has_fallback]
    summ = dict(n_targets=len(out), n_with_fallback=int(len(sub)), n_krr_main=int((out.main_family == "KRR").sum()),
                counts={k: int(sub[k].sum()) for k in FLAGS},
                medians={k: float(out[k].median()) for k in ("fallback_r_random", "fallback_r_relatedness",
                                                              "fallback_R2_random", "fallback_R2_relatedness")})
    with open(os.path.splitext(a.dest)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
