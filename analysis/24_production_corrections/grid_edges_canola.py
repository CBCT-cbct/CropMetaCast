"""grid_edges_canola.py -- grid position of every canola production selection (IPK, RIPR).

Input: the per-split result files of a complete canola_production_run.py rerun that also stored
the scalar hyperparameters of every candidate in every outer split ('candidate_parameters'), plus
the 'final' split's full results. Grids of the canola production library:

  LIN-G  REML delta  {0} + 10^[-4, 4] (161 points)       likelihood (delta = 1/h2 - 1)
  LIN-T  ridge fraction 10^[-3, 3] (41 points)           inner CV
  WK     w in {0, .1, .25, .5, .75, .9, 1}               inner CV (bounded); REML delta of the selected
                                                          kernel recomputed on the outer-training lines
  BLEND  w in {0, .25, .5, .75, 1}                       inner CV (bounded)
  ENET   6 log-spaced alphas alpha_max .. 1e-3 alpha_max inner CV; alpha_max (all-zero model) is the
                                                          natural upper bound; grid rebuilt per split
  KRR    gamma multiplier {0.5, 1, 2}, alpha {0.01 .. 100}  inner CV (IPK only)

With --grid-config v1.1 the selections of a corrected run are classified against the corrected grids
(canola_production_lib.GRID_CONFIGS['v1.1']: REML delta up to 10^4.1, ridge fraction 10^[-3.3, 3.3], ENET with two
further points below 1e-3 alpha_max, KRR gamma multiplier {0.125 .. 8} and alpha {1e-4 .. 1e4}); --grid-config
v1.2a / v1.2b classifies against the second-round grids (ridge fraction 10^[-7.2, 3.3] in steps of 0.15 below
10^-3.3; KRR gamma multiplier {2^-5 .. 2^5} / {2^-7 .. 2^7}; all other grids as v1.1).

Usage:
  python grid_edges_canola.py --production-code ../11_production_models --dataset ipk \
      --runs RUN_DIR [RUN_DIR ...] --data DATA.npz --meta META.json [--grid-config v1.0|v1.1|v1.2a|v1.2b] --dest DEST.csv.gz
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd


def on_grid(value, grid):
    grid = np.asarray(grid, float)
    if value is None or not np.isfinite(value):
        return None
    if value == 0.0 and grid[0] == 0.0:
        return 0
    pos = grid > 0
    if value <= 0:
        return None
    d = np.full(len(grid), np.inf)
    d[pos] = np.abs(np.log(grid[pos]) - np.log(value))
    j = int(np.argmin(d))
    return j if d[j] <= 1e-6 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--production-code", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--grid-config", default="v1.0", choices=("v1.0", "v1.1", "v1.2a", "v1.2b", "v1.3a", "v1.3b"))
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.production_code))
    import canola_production_lib as L

    with open(a.meta, encoding="utf-8") as f:
        meta = json.load(f)
    z = np.load(a.data)
    G, T, M = z["G"].astype(float), z["T"].astype(float), z["M"].astype(float)
    K_G = L.grm(G)
    K_T, _ = L.linear_kernel_global(T)
    reml_grid = np.concatenate([[0.0], np.logspace(-4, 4, 161)])
    ridge_grid, krr_g, krr_a, enet_extra = L.RIDGE_GRID_FRACTIONS, L.KRR_GAMMA_MULTS, L.KRR_ALPHA_GRID, 0
    if a.grid_config != "v1.0":
        C = L.GRID_CONFIGS[a.grid_config]
        reml_grid, ridge_grid = np.asarray(C["reml"], float), np.asarray(C["ridge"], float)
        krr_g, krr_a, enet_extra = C["krr_gamma_mult"], C["krr_alpha"], int(C["enet_extra_low"])
    wide = G.shape[1] + T.shape[1] > L.ENET_WIDE_THRESHOLD

    payloads = {}
    for run in a.runs:
        for fn in sorted(os.listdir(run)):
            if fn.endswith(".pkl"):
                with open(os.path.join(run, fn), "rb") as f:
                    payloads[fn[:-4]] = pickle.load(f)
    rows = []
    for split, pay in sorted(payloads.items()):
        tr, te = np.asarray(pay["train_idx"]), np.asarray(pay["test_idx"])
        # ENET alpha grid of this split, exactly as enet_fit / enet_fit_pca build it
        if wide:
            Xa, _ = L.gt_concat_feature_of_pca(G, T, tr, te, L.ENET_PCA_Q)
        else:
            Xa, _ = L.gt_concat_feature_of(G, T, tr, te)
        wk_reml = {}
        for t, res in pay["results"].items():
            t = int(t)
            if res.get("error"):
                continue
            y = M[tr, t]
            m = np.isfinite(y)
            yobs = y[m] - y[m].mean()
            amax = max(np.max(np.abs(Xa[m].T @ yobs)) / (max(len(yobs), 1) * L.ENET_L1_RATIO), 1e-8)
            enet_grid = np.geomspace(amax, amax * 1e-3, L.ENET_N_ALPHA)
            if enet_extra:
                step = 1e-3 ** (1.0 / (L.ENET_N_ALPHA - 1))
                enet_grid = np.concatenate([enet_grid, enet_grid[-1] * step ** np.arange(1, enet_extra + 1)])
            if split == "final":
                cp = {fam: {k: v for k, v in fit.items() if np.isscalar(v)} for fam, fit in res["full_results"].items()}
            else:
                cp = res["candidate_parameters"]
            sel = res["best"]
            # REML delta of the WK kernel at its selected w (not stored by the production driver)
            w = cp.get("WK", {}).get("w")
            delta_wk = None
            if w is not None:
                a_obs = tr[m]
                key = (float(w), a_obs.tobytes())
                if key not in wk_reml:
                    K = w * K_G + (1 - w) * K_T
                    wk_reml[key] = L.REMLEigen(K[np.ix_(a_obs, a_obs)], grid=reml_grid)
                delta_wk = float(wk_reml[key].fit_many(M[a_obs, t][:, None])["delta"][0])
            h2 = cp.get("LIN-G", {}).get("h2")
            spec = [("LIN-G", "delta", (1.0 / h2 - 1.0) if h2 else None, reml_grid, "REML"),
                    ("LIN-T", "frac", cp.get("LIN-T", {}).get("frac"), ridge_grid, "inner CV"),
                    ("WK", "w", w, L.WK_GRID, "inner CV (bounded)"),
                    ("WK", "delta", delta_wk, reml_grid, "REML"),
                    ("BLEND", "w", cp.get("BLEND", {}).get("w"), L.BLEND_GRID, "inner CV (bounded)"),
                    ("ENET", "alpha", cp.get("ENET", {}).get("alpha"), enet_grid, "inner CV")]
            if "KRR" in cp:
                spec += [("KRR", "gamma_mult", cp["KRR"].get("gamma_mult"), krr_g, "inner CV"),
                         ("KRR", "alpha", cp["KRR"].get("alpha"), krr_a, "inner CV")]
            for fam, par, val, grid, mech in spec:
                if val is None:
                    continue
                j = on_grid(float(val), grid)
                n = len(grid)
                rows.append(dict(dataset=a.dataset, split=split, scheme=("final" if split == "final" else split.rsplit("_fold", 1)[0]),
                                 target=meta["m_ids"][t], family=fam, parameter=par, value=float(val), grid_index=j,
                                 grid_size=n, on_grid=j is not None, at_lower=(j == 0) if j is not None else None,
                                 at_upper=(j == n - 1) if j is not None else None, family_selected=(sel == fam),
                                 mechanism=mech))
        print(split, len(rows), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.dest, index=False, compression="gzip")
    print("done", len(df))


if __name__ == "__main__":
    main()
