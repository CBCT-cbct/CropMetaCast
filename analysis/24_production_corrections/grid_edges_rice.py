"""grid_edges_rice.py -- where do the rice production selections sit on their grids?

Reads the per-fold candidate hyperparameters of a complete production rerun (one JSON batch file per
block of targets, as written by the cold-refit driver: for every target, outer fold and candidate
family the selected hyperparameter values) and classifies each value against the fixed production
grid of its family:

  LIN-G  REML variance ratio delta   10^[-3, 3], 121 points            (likelihood, not inner CV)
  LIN-T  ridge fraction              10^[-11, 7], step 0.25            (inner CV)
  WK     kernel weight w             {0, .1, .25, .5, .75, .9, 1}      (inner CV; bounded in [0, 1])
         + REML delta of the selected kernel
  BLEND  blend weight w              {0, .25, .5, .75, 1}              (inner CV; bounded)
  ENET   alpha                       6 log-spaced values alpha_max .. 1e-3 alpha_max (inner CV);
                                     alpha_max (all coefficients zero) is the natural upper bound
  KRR    gamma multiplier            {0.5, 1, 2} / p                   (inner CV)
         alpha                       {0.01, 0.1, 1, 10, 100}            (inner CV)

The ENET grid depends on the outer-training data; it is rebuilt here exactly as enet_fit does
(standardised outer-training features, alpha_max = max |X'y_c| / (n l1_ratio)).

Usage:
  python grid_edges_rice.py --production-code ../11_production_models --results RESULTS --data-dir DATA \
      --dest-dir DEST
  python grid_edges_rice.py --production-code ../11_production_models --merged-dir MERGED --data-dir DATA \
      [--datasets Rice210,HZAU_leaf,HZAU_grain] --dest-dir DEST
RESULTS holds <dataset>/<scheme>/batch_*.json (stored v1.0 run); MERGED holds <dataset>_<scheme>.json of the
corrected run (rice_grid_rerun_aggregate.py), classified against the grids recorded in those files (v1.1,
ENET with its two extra low points); DATA holds <dataset>.npz and <dataset>_folds.json.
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
DATASETS = ("Rice210", "HZAU_leaf", "HZAU_grain")


def classify(value, grid, rtol=1e-9):
    grid = np.asarray(grid, float)
    if value is None or not np.isfinite(value):
        return None, None
    if np.all(grid > 0) and value > 0:
        d = np.abs(np.log(grid) - np.log(value))
    else:
        d = np.abs(grid - value)
    j = int(np.argmin(d))
    ok = bool(d[j] <= max(rtol, 1e-12)) if np.all(grid > 0) and value > 0 else bool(d[j] <= 1e-12)
    return (j if ok else None), len(grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--production-code", required=True)
    ap.add_argument("--results")
    ap.add_argument("--merged-dir")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--dest-dir", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.production_code))
    import rice_production_lib as rl
    from rice_production_run import load_bundle, folds_for_scheme

    os.makedirs(a.dest_dir, exist_ok=True)
    grids = dict(delta=10.0 ** rl.REML_LOG_DELTA_GRID, frac=rl.RIDGE_FRAC_GRID,
                 wk_w=np.asarray(rl.WK_W_GRID), blend_w=np.asarray(rl.BLEND_W_GRID),
                 gamma_mult=np.asarray(rl.KRR_GAMMA_MULT), krr_alpha=np.asarray(rl.KRR_ALPHA_GRID))
    rows = []
    if bool(a.results) == bool(a.merged_dir):
        raise SystemExit("give exactly one of --results / --merged-dir")
    enet_extra = dict(n=rl.ENET_N_ALPHA, ratio=rl.ENET_ALPHA_MIN_RATIO, extra=0)
    for ds in [d for d in a.datasets.split(",") if d]:
        z, folds = load_bundle(ds, a.data_dir)
        Y = np.asarray(z["Y"], float)
        G = np.asarray(z["G_raw"], np.float32)
        T = np.asarray(z["T_raw"], np.float32) if "T_raw" in z.files else None
        feature_of = rl.make_feature_of_gt(G, T) if T is not None else rl.make_feature_of_single(G)
        targets = [str(t) for t in z["targets"]]
        tindex = {t: i for i, t in enumerate(targets)}
        for scheme in SCHEMES:
            outer = folds_for_scheme(folds, scheme)
            # ENET alpha grid per outer fold and target, exactly as enet_fit builds it
            amax = np.full((len(outer), len(targets)), np.nan)
            for fi, (tr, te) in enumerate(outer):
                Xa, _ = feature_of(np.asarray(tr), np.asarray(te))
                Ytr = Y[np.asarray(tr)]
                groups = {}
                for ti in range(len(targets)):
                    groups.setdefault(np.isfinite(Ytr[:, ti]).tobytes(), []).append(ti)
                for key, cols in groups.items():
                    m = np.frombuffer(key, dtype=bool)
                    Yc = Ytr[m][:, cols] - Ytr[m][:, cols].mean(axis=0)
                    # same quantity as rl._enet_alpha_grid: max|X'y_c| / (n * l1_ratio), floored at 1e-8
                    am = np.max(np.abs(Xa[m].T @ Yc), axis=0) / (max(int(m.sum()), 1) * rl.ENET_L1_RATIO)
                    amax[fi, cols] = np.maximum(am, 1e-8)
            if a.merged_dir:
                files = [os.path.join(a.merged_dir, f"{ds}_{scheme}.json")]
                with open(files[0], encoding="utf-8") as f:
                    rec_all = json.load(f)
                gr = rec_all["grids"]
                grids = dict(delta=10.0 ** np.asarray(gr["reml_log_delta"], float), frac=np.asarray(gr["ridge_frac"], float),
                             wk_w=np.asarray(gr["wk_w"], float), blend_w=np.asarray(gr["blend_w"], float),
                             gamma_mult=np.asarray(gr["krr_gamma_mult"], float), krr_alpha=np.asarray(gr["krr_alpha"], float))
                enet_extra = dict(n=int(gr["enet_n_alpha"]), ratio=float(gr["enet_min_ratio"]), extra=int(gr["enet_extra_low"]))
                batches = [dict(targets=list(rec_all["diagnostics"]), diagnostics=list(rec_all["diagnostics"].values()))]
                hp_key = "hyperparameters"
            else:
                files = sorted(glob.glob(os.path.join(a.results, ds, scheme, "batch_*.json")))
                batches = (json.load(open(path, encoding="utf-8")) for path in files)
                hp_key = "candidates_hyperparameters"
            for batch in batches:
                for tname, diag in zip(batch["targets"], batch["diagnostics"]):
                    ti = tindex[str(tname)]
                    for rec in diag:
                        fi = int(rec["fold"])
                        sel = rec["selected"]
                        hp = rec[hp_key]
                        enet_grid = np.geomspace(amax[fi, ti], amax[fi, ti] * enet_extra["ratio"], enet_extra["n"])
                        if enet_extra["extra"]:
                            step = enet_extra["ratio"] ** (1.0 / (enet_extra["n"] - 1))
                            enet_grid = np.concatenate([enet_grid, enet_grid[-1] * step ** np.arange(1, enet_extra["extra"] + 1)])
                        spec = [("LIN-G", "delta", hp.get("LIN-G", {}).get("delta"), grids["delta"], "REML"),
                                ("LIN-T", "frac", hp.get("LIN-T", {}).get("frac"), grids["frac"], "inner CV"),
                                ("WK", "w", hp.get("WK", {}).get("w"), grids["wk_w"], "inner CV (bounded)"),
                                ("WK", "delta", hp.get("WK", {}).get("delta"), grids["delta"], "REML"),
                                ("BLEND", "w", hp.get("BLEND", {}).get("w"), grids["blend_w"], "inner CV (bounded)"),
                                ("ENET", "alpha", hp.get("ENET", {}).get("alpha"), enet_grid, "inner CV"),
                                ("KRR", "gamma_mult", hp.get("KRR", {}).get("gamma_mult"), grids["gamma_mult"], "inner CV"),
                                ("KRR", "alpha", hp.get("KRR", {}).get("alpha"), grids["krr_alpha"], "inner CV")]
                        for fam, par, val, grid, mech in spec:
                            if fam not in hp or val is None:
                                continue
                            j, ng = classify(float(val), grid)
                            rows.append(dict(dataset=ds, scheme=scheme, fold=fi, target=str(tname), family=fam,
                                             parameter=par, value=float(val), grid_index=j, grid_size=ng,
                                             on_grid=j is not None, at_lower=(j == 0) if j is not None else None,
                                             at_upper=(j == ng - 1) if j is not None else None,
                                             family_selected=(sel == fam), mechanism=mech))
            print(ds, scheme, len(files), len(rows), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.dest_dir, "rice_grid_positions.csv.gz"), index=False, compression="gzip")
    out = []
    for (ds, fam, par), g in df.groupby(["dataset", "family", "parameter"]):
        for scope, gg in (("all outer folds, candidate", g[g.scheme != "final"]),
                          ("outer folds where family selected", g[(g.scheme != "final") & g.family_selected]),
                          ("final fit, candidate", g[g.scheme == "final"]),
                          ("final fit, family selected", g[(g.scheme == "final") & g.family_selected])):
            n = len(gg)
            out.append(dict(dataset=ds, family=fam, parameter=par, scope=scope, n=n,
                            n_off_grid=int((~gg.on_grid).sum()),
                            n_lower=int(gg.at_lower.fillna(False).sum()), n_upper=int(gg.at_upper.fillna(False).sum()),
                            share_lower=(gg.at_lower.fillna(False).mean() if n else np.nan),
                            share_upper=(gg.at_upper.fillna(False).mean() if n else np.nan),
                            mechanism=gg.mechanism.iloc[0] if n else ""))
    pd.DataFrame(out).to_csv(os.path.join(a.dest_dir, "rice_grid_edge_summary.csv"), index=False)
    print("done", len(df))


if __name__ == "__main__":
    main()
