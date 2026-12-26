"""rice210_gonly_fallback_metrics.py -- outer cross-validation accuracy of the Rice210
genotype-only (GBLUP) fallback models, computed with the unchanged production library.

For every production outer fold (random 5-fold x 2 repeats and the kinship-cluster partition)
the fallback (LIN-G: REML GBLUP on the genomic relationship matrix) is refitted on the
outer-training lines and predicts the outer-test lines. Nested levels are built with the
production inner seeds, exactly as rice_production_run.py does (the outer prediction of LIN-G
depends only on the outer-training fit). Accuracy is scored as in rice_production_aggregate.py:
random r and R2 are the means of the two repeats; the kinship-cluster partition is scored once;
q90 and coverage come from cv_plus_intervals (pooled random OOF absolute residuals, 200
calibration/check splits, one random stream over the fallback targets in dataset order).

Usage:
  python rice210_gonly_fallback_metrics.py --production-code ../11_production_models \
      --data-dir DATA --cards-dir CARDS --out-dir OUT [--reference-oof REF.npz] [--n-jobs 8] \
      [--grid-config v1.1]

--grid-config v1.0 (default) uses the released GBLUP fit; v1.1 uses the corrected REML delta grid
(outputs get the suffix _v1_1).

DATA holds Rice210.npz and Rice210_folds.json (production inputs); CARDS is the registry card
directory of the model package (registry/cards/rice).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

SCHEMES = ("random0", "random1", "genetic")
SCHEME_CODE = {"random0": 1, "random1": 2, "genetic": 3, "final": 4}


def fallback_oof(ti, y, K_G, folds_by_scheme, production_code, base_seed, grid_config="v1.0"):
    sys.path.insert(0, production_code)
    import rice_production_lib as rl
    plan = None if grid_config == "v1.0" else rl.GridPlan((grid_config,))
    out = {}
    for scheme in SCHEMES:
        oof = np.full(len(y), np.nan)
        for fi, (tr, te) in enumerate(folds_by_scheme[scheme]):
            levels = rl.build_levels(tr, te, inner_seed=[base_seed, 3, SCHEME_CODE[scheme], int(ti), fi])
            if plan is None:  # the released code path
                res = rl.gblup_fit(K_G, y, levels)
            else:             # corrected grids (REML delta grid of the named configuration)
                res = rl.gblup_fit_multi(K_G, y, levels, plan)[grid_config]
            oof[te] = res["pred"]
        out[scheme] = oof
    return ti, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--production-code", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cards-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reference-oof", default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--grid-config", default="v1.0", help="v1.0 (released grids, default) or v1.1")
    a = ap.parse_args()

    code = os.path.abspath(a.production_code)
    sys.path.insert(0, code)
    import rice_production_aggregate as agg
    from rice_production_run import BASE_SEED, load_bundle, folds_for_scheme

    os.makedirs(a.out_dir, exist_ok=True)
    z, folds = load_bundle("Rice210", a.data_dir)
    Y = np.asarray(z["Y"], float)
    K_G = np.asarray(z["K_G"], float)
    targets = [str(t) for t in z["targets"]]
    folds_by_scheme = {s: folds_for_scheme(folds, s) for s in SCHEMES}

    # fallback list and main-model metrics from the released registry cards
    main_cards, fb_cards = {}, {}
    for p in sorted(glob.glob(os.path.join(a.cards_dir, "Rice210_*.json"))):
        with open(p, encoding="utf-8") as f:
            card = json.load(f)
        if card.get("is_fallback"):
            fb_cards[card["target"]] = card
        else:
            main_cards[card["target"]] = card
    fb_targets = [t for t in targets if t in fb_cards]          # dataset order
    t_index = {t: i for i, t in enumerate(targets)}

    results = Parallel(n_jobs=a.n_jobs, backend="loky", batch_size=4)(
        delayed(fallback_oof)(t_index[t], Y[:, t_index[t]], K_G, folds_by_scheme, code, BASE_SEED, a.grid_config)
        for t in fb_targets)
    oof = {s: np.full((Y.shape[0], len(fb_targets)), np.nan) for s in SCHEMES}
    col = {t_index[t]: j for j, t in enumerate(fb_targets)}
    for ti, rec in results:
        for s in SCHEMES:
            oof[s][:, col[ti]] = rec[s]

    # metrics exactly as in rice_production_aggregate.py
    schemes = {s: dict(oof={t: oof[s][:, j] for j, t in enumerate(fb_targets)}, diagnostics={},
                       selections={}) for s in SCHEMES}
    schemes["final"] = dict(oof={}, diagnostics={}, selections={})
    Ysub = Y[:, [t_index[t] for t in fb_targets]]
    acc = agg.honest_accuracy_table("Rice210", fb_targets, Ysub, schemes)
    conf = agg.cv_plus_intervals("Rice210", fb_targets, Ysub, schemes)

    rows = []
    for j, t in enumerate(fb_targets):
        ar = acc.iloc[j]
        cr = conf.get(t) or {}
        mc = main_cards[t]["cv_metrics"]
        rows.append(dict(
            model_id=fb_cards[t]["id"], parent_model_id=main_cards[t]["id"], target=t,
            main_family=main_cards[t]["selected_family"],
            fallback_r_random0=ar["r_random0"], fallback_r_random1=ar["r_random1"],
            fallback_r_random=ar["r_random_mean"], fallback_R2_random0=ar["r2_random0"],
            fallback_R2_random1=ar["r2_random1"], fallback_R2_random=ar["r2_random_mean"],
            fallback_r_relatedness=ar["r_genetic"], fallback_R2_relatedness=ar["r2_genetic"],
            fallback_q90=cr.get("q90"), fallback_coverage=cr.get("coverage"),
            fallback_coverage_sd=cr.get("coverage_sd"),
            main_r_random=mc["random"].get("r"), main_R2_random=mc["random"].get("R2"),
            main_r_relatedness=mc["genetic"].get("r"), main_R2_relatedness=mc["genetic"].get("R2"),
            main_q90=(main_cards[t].get("conformal") or {}).get("q90"),
            main_coverage=(main_cards[t].get("conformal") or {}).get("coverage")))
    df = pd.DataFrame(rows)
    keys = ("r_random", "R2_random", "r_relatedness", "R2_relatedness")
    for k in keys:
        df[f"delta_{k}"] = df[f"fallback_{k}"] - df[f"main_{k}"]
    df["R2_ge_main_both_partitions"] = (df["delta_R2_random"] >= 0) & (df["delta_R2_relatedness"] >= 0)
    df["r_ge_main_both_partitions"] = (df["delta_r_random"] >= 0) & (df["delta_r_relatedness"] >= 0)
    df["r_and_R2_ge_main_both_partitions"] = df["R2_ge_main_both_partitions"] & df["r_ge_main_both_partitions"]
    strict = (df[[f"delta_{k}" for k in keys]] > 0).any(axis=1)
    df["ge_main_all_four_and_better_in_one"] = df["r_and_R2_ge_main_both_partitions"] & strict
    df["R2_gain_gt_0.01_both_partitions"] = (df["delta_R2_random"] > 0.01) & (df["delta_R2_relatedness"] > 0.01)
    suffix = "" if a.grid_config == "v1.0" else "_" + a.grid_config.replace(".", "_")
    df.to_csv(os.path.join(a.out_dir, f"Rice210_Gonly_fallback_metrics{suffix}.csv"), index=False)
    np.savez_compressed(os.path.join(a.out_dir, f"Rice210_Gonly_fallback_oof{suffix}.npz"),
                        targets=np.asarray(fb_targets), line_ids=np.asarray([str(x) for x in z["ids"]]),
                        **{s: oof[s] for s in SCHEMES})

    summary = dict(n_fallbacks=len(fb_targets),
                   n_R2_ge_main_both=int(df["R2_ge_main_both_partitions"].sum()),
                   n_r_ge_main_both=int(df["r_ge_main_both_partitions"].sum()),
                   n_r_and_R2_ge_main_both=int(df["r_and_R2_ge_main_both_partitions"].sum()),
                   n_ge_all_four_better_one=int(df["ge_main_all_four_and_better_in_one"].sum()),
                   n_R2_gain_gt_0_01_both=int(df["R2_gain_gt_0.01_both_partitions"].sum()),
                   median_fallback_R2_random=float(df["fallback_R2_random"].median()),
                   median_fallback_R2_relatedness=float(df["fallback_R2_relatedness"].median()),
                   median_fallback_r_random=float(df["fallback_r_random"].median()),
                   median_fallback_r_relatedness=float(df["fallback_r_relatedness"].median()))
    if a.reference_oof:
        ref = np.load(a.reference_oof, allow_pickle=True)
        ref_t = [str(t) for t in ref["targets"]]
        idx = [ref_t.index(t) for t in fb_targets]
        summary["max_abs_diff_vs_reference_oof"] = {
            s: float(np.nanmax(np.abs(ref[s][:, idx] - oof[s]))) for s in SCHEMES}
    with open(os.path.join(a.out_dir, f"Rice210_Gonly_fallback_summary{suffix}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
