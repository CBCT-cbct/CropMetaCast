"""grid_edge_table.py -- share of hyperparameter selections that sit at a grid edge, for every production
family and dataset (rice, canola, maize), from the stored selection logs.

Inputs
  --rice-positions   rice_grid_positions.csv.gz   (grid_edges_rice.py: one row per dataset, split, target,
                                                   family and hyperparameter; on_grid, at_lower, at_upper,
                                                   family_selected, mechanism, grid_size)
  --ipk-positions    ipk_grid_positions.csv.gz    (grid_edges_canola.py, same layout)
  --ripr-positions   ripr_grid_positions.csv.gz   (grid_edges_canola.py, same layout)
  --kernel-models    released maize kernel bundles (<target>/model.npz: alpha, rkhs_h, stack_weights)
  --kernel-selections  per-fold inner-CV selections of the released kernel models
                     (GBLUP__<slug>__<scheme>__L1__selections.csv, RKHS__..., with an eligibility.json
                     listing the targets given by --kernel-eligibility)
  --kernel-eligibility eligibility.json of the released kernel models
  --leaf-models      released maize leaf bundles (leaf_panel/<name>/model_meta.json, leaf_ratio/...)
Output: one CSV with, per dataset, level (final fit / outer folds), family and hyperparameter: number of
candidate fits, fits at the lower / upper grid end, the same counts restricted to fits used by the selected
family, shares, and the grid used for the corrected run.

Lower / upper always refer to the parameter value. The ENET alpha grid is stored in descending order
(index 0 = alpha_max, the all-zero model), and the position files flag grid index 0 / last as at_lower /
at_upper; for ENET rows the two flags are therefore swapped here (lower = smallest alpha, upper = alpha_max).

--grid-config v1.1: the inputs are the corrected run (positions files written against the corrected grids,
staged kernel and leaf bundles, per-fold selections of the corrected kernel run) and the counts refer to the
end points of the corrected grids; the last columns then describe each end point (natural boundary of the
parameter or limit of the grid).
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd

USES = {"LIN-G": [("LIN-G", "delta")], "LIN-T": [("LIN-T", "frac")], "LIN-GT": [("LIN-G", "delta"), ("LIN-T", "frac")],
        "BLEND": [("BLEND", "w"), ("LIN-G", "delta"), ("LIN-T", "frac")], "WK": [("WK", "w"), ("WK", "delta")],
        "ENET": [("ENET", "alpha")], "KRR": [("KRR", "alpha"), ("KRR", "gamma_mult")]}
G_ALPHAS = 10.0 ** np.linspace(-7, 3, 41)
H_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]
T_ALPHAS = [0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0]
MAIZE_GRIDS = {"v1.0": (G_ALPHAS, H_GRID, T_ALPHAS),
               "v1.1": (10.0 ** np.linspace(-7.5, 3.5, 45), [0.0625, 0.125] + H_GRID + [8.0, 16.0],
                        [1e-6, 1e-5] + T_ALPHAS + [100.0, 1000.0])}


def selected_family(df, keys):
    s = df[df.family_selected].groupby(keys).family.agg(lambda x: sorted(set(x)))
    allk = df.groupby(keys).size().index
    sel = pd.Series([None] * len(allk), index=allk, dtype=object)
    sel.loc[s.index] = s.values
    return sel.map(lambda v: "LIN-GT" if v is None else v[0])


def edge_table(df, sel):
    df = df.copy()
    df["level"] = np.where(df.split == "final", "final fit", "outer folds")
    key = list(zip(df.dataset, df.split, df.target))
    sf = sel.reindex(pd.MultiIndex.from_tuples(key)).to_numpy()
    df["used_by_selected"] = [(fam, par) in USES[s] for fam, par, s in zip(df.family, df.parameter, sf)]
    rows = []
    for (ds, lvl, fam, par), g in df.groupby(["dataset", "level", "family", "parameter"]):
        u = g[g.used_by_selected]
        lo, up = g.at_lower.fillna(False).astype(bool), g.at_upper.fillna(False).astype(bool)
        ulo, uup = u.at_lower.fillna(False).astype(bool), u.at_upper.fillna(False).astype(bool)
        if fam == "ENET":  # descending grid: index 0 (at_lower flag) is alpha_max, the upper end in value
            lo, up, ulo, uup = up, lo, uup, ulo
        rows.append(dict(dataset=ds, level=lvl, family=fam, parameter=par, mechanism=g.mechanism.iloc[0],
                         grid_size=int(g.grid_size.iloc[0]), n_candidates=len(g), cand_lower=int(lo.sum()),
                         cand_upper=int(up.sum()), n_used_by_selected=len(u), sel_lower=int(ulo.sum()),
                         sel_upper=int(uup.sum()), off_grid=int((~g.on_grid.astype(bool)).sum())))
    return pd.DataFrame(rows)


def grid_index(v, grid):
    g = np.asarray(grid, float)
    d = np.abs(np.log(g) - np.log(v))
    j = int(np.argmin(d))
    return j if d[j] < 1e-6 else None


def slug(t):
    return {"log2(Oleic/Linoleic)": "ratio_Oleic_Linoleic"}.get(t, re.sub(r"[^\w.-]+", "_", t))


def maize_rows(a):
    G_ALPHAS, H_GRID, T_ALPHAS = MAIZE_GRIDS[a.grid_config]
    ng, nh = len(G_ALPHAS), len(H_GRID)
    rows_f = []
    for t in sorted(d for d in os.listdir(a.kernel_models) if os.path.isdir(os.path.join(a.kernel_models, d))):
        z = np.load(os.path.join(a.kernel_models, t, "model.npz"), allow_pickle=True)
        alpha, h, w = np.asarray(z["alpha"]).ravel(), float(z["rkhs_h"]), np.asarray(z["stack_weights"]).ravel()
        for comp, av in zip(("GBLUP", "RKHS"), alpha):
            j = grid_index(float(av), G_ALPHAS)
            rows_f.append(dict(component=comp, parameter="alpha", grid_index=j, at_lower=j == 0, at_upper=j == ng - 1,
                               component_weight=float(w[0 if comp == "GBLUP" else 1])))
        jh = H_GRID.index(h) if h in H_GRID else None
        rows_f.append(dict(component="RKHS", parameter="h", grid_index=jh, at_lower=jh == 0, at_upper=jh == nh - 1,
                           component_weight=float(w[1])))
    eligible = json.load(open(a.kernel_eligibility, encoding="utf-8"))["targets"]
    rows_o = []
    for t in eligible:
        for scheme in ("random", "genetic"):
            for comp in ("GBLUP", "RKHS"):
                s = pd.read_csv(os.path.join(a.kernel_selections, f"{comp}__{slug(t)}__{scheme}__L1__selections.csv"))
                for _, r in s.iterrows():
                    j = grid_index(float(r["alpha"]), G_ALPHAS)
                    rows_o.append(dict(component=comp, parameter="alpha", grid_index=j, at_lower=j == 0, at_upper=j == ng - 1))
                    if comp == "RKHS":
                        jh = H_GRID.index(float(r["h"]))
                        rows_o.append(dict(component=comp, parameter="h", grid_index=jh, at_lower=jh == 0, at_upper=jh == nh - 1))
    out = []
    for lvl, dd in (("final fit", pd.DataFrame(rows_f)), ("outer folds", pd.DataFrame(rows_o))):
        for (comp, par), g in dd.groupby(["component", "parameter"]):
            used = g if lvl == "outer folds" else g[g.component_weight > 0]
            out.append(dict(dataset="maize_kernel", level=lvl, family="G_stack", parameter=f"{comp}_{par}",
                            mechanism="inner CV", grid_size=nh if par == "h" else ng, n_candidates=len(g),
                            cand_lower=int(g.at_lower.sum()), cand_upper=int(g.at_upper.sum()), n_used_by_selected=len(used),
                            sel_lower=int(used.at_lower.sum()), sel_upper=int(used.at_upper.sum()),
                            off_grid=int(g.grid_index.isna().sum())))
    rows_l = []
    for sub in ("leaf_panel", "leaf_ratio"):
        for t in sorted(os.listdir(os.path.join(a.leaf_models, sub))):
            meta = json.load(open(os.path.join(a.leaf_models, sub, t, "model_meta.json"), encoding="utf-8"))
            rows_l.append(dict(sub=sub, **{k: meta.get(k) for k in ("alpha_T", "alpha_G4", "alpha_G5", "h_G5")}))
    dl = pd.DataFrame(rows_l)
    for par, grid in (("alpha_T", T_ALPHAS), ("alpha_G4", G_ALPHAS), ("alpha_G5", G_ALPHAS), ("h_G5", H_GRID)):
        js = [grid_index(v, grid) for v in dl[par]]
        n = len(grid)
        for sub, g in dl.assign(j=js).groupby("sub"):
            lo, up = int(sum(1 for j in g.j if j == 0)), int(sum(1 for j in g.j if j == n - 1))
            out.append(dict(dataset=f"maize_{sub}", level="final fit", family="Reduced_T_Gext", parameter=par,
                            mechanism="inner CV (5-fold, random folds)", grid_size=n, n_candidates=len(g), cand_lower=lo,
                            cand_upper=up, n_used_by_selected=len(g), sel_lower=lo, sel_upper=up,
                            off_grid=int(sum(1 for j in g.j if j is None))))
    return pd.DataFrame(out)


def extension(r):
    ds, fam, par = r.dataset, r.family, r.parameter
    rice = ds in ("Rice210", "HZAU_leaf", "HZAU_grain")
    if par == "w":
        return "bounded in [0,1]; not extended"
    if fam == "ENET":
        return "lower end +2 log steps (x10^-0.6 each); upper end alpha_max (all-zero model) is a natural limit"
    if fam == "KRR" and par == "gamma_mult":
        return "{0.5,1,2} -> {0.125,0.25,0.5,1,2,4,8}"
    if fam == "KRR" and par == "alpha":
        return "{0.01..100} -> {1e-4,1e-3,0.01..100,1e3,1e4}"
    if fam in ("LIN-G", "WK") and par == "delta":
        return ("log10 delta [-3,3] step 0.05 -> [-3.1,3.1]" if rice
                else "upper end 10^4 -> 10^4.1 (+2 steps of 0.05); lower end delta=0 (h2=1) is a natural limit")
    if fam == "LIN-T":
        return "log10 frac [-11,7] step 0.25 -> [-11.5,7.5]" if rice else "log10 frac [-3,3] step 0.15 -> [-3.3,3.3]"
    if ds == "maize_kernel" and par.endswith("alpha"):
        return "log10 alpha [-7,3] step 0.25 -> [-7.5,3.5]"
    if par in ("RKHS_h", "h_G5"):
        return "h {0.25..4} -> {0.0625,0.125,0.25..4,8,16}"
    if par == "alpha_T":
        return "{1e-4..10} -> {1e-6,1e-5,1e-4..10,100,1000} (lower end hit; both ends extended)"
    if par in ("alpha_G4", "alpha_G5"):
        return ("no edge hits among final models; extended at both ends with the other leaf grids: "
                "10^[-7,3] -> 10^[-7.5,3.5]")
    return ""


def end_points(r):
    """Corrected grids: what the lower and upper end point of the parameter mean."""
    ds, fam, par = r.dataset, r.family, r.parameter
    rice = ds in ("Rice210", "HZAU_leaf", "HZAU_grain")
    if par == "w":
        return "w = 0: natural bound", "w = 1: natural bound"
    if fam in ("LIN-G", "WK") and par == "delta":
        return (("delta = 10^-3.1 (h2 = 0.999): natural boundary h2 -> 1" if rice else "delta = 0 (h2 = 1): natural boundary"),
                ("delta = 10^3.1 (h2 = 0.0008): natural boundary h2 -> 0 (no genomic signal)" if rice
                 else "delta = 10^4.1 (h2 = 0.0001): natural boundary h2 -> 0 (no genomic signal)"))
    if fam == "LIN-T":
        return (("frac = 10^-11.5: ridge-free limit (minimum-norm fit)" if rice else "frac = 10^-3.3: grid limit"),
                ("frac = 10^7.5: coefficients -> 0, prediction -> mean (natural boundary)" if rice
                 else "frac = 10^3.3: grid limit"))
    if fam == "ENET":
        return "lowest alpha (1e-3 x 10^-1.2 alpha_max): grid limit", "alpha_max (all coefficients zero): natural boundary"
    if fam == "KRR" and par == "alpha":
        return "alpha = 1e-4: grid limit (towards interpolation)", "alpha = 1e4: prediction -> mean (natural boundary)"
    if fam == "KRR" and par == "gamma_mult":
        return "gamma = 0.125/p: grid limit (kernel bandwidth)", "gamma = 8/p: grid limit (kernel bandwidth)"
    if par.endswith("alpha") or par in ("alpha_T", "alpha_G4", "alpha_G5"):
        lo = "1e-6" if par == "alpha_T" else "10^-7.5"
        hi = "1000" if par == "alpha_T" else "10^3.5"
        return f"alpha = {lo}: grid limit (towards no ridge penalty)", f"alpha = {hi}: prediction -> mean (natural boundary)"
    if par in ("RKHS_h", "h_G5"):
        return "h = 0.0625: grid limit (kernel bandwidth)", "h = 16: grid limit (kernel bandwidth)"
    return "", ""


def main():
    ap = argparse.ArgumentParser()
    for opt in ("--rice-positions", "--ipk-positions", "--ripr-positions", "--kernel-models", "--kernel-selections",
                "--kernel-eligibility", "--leaf-models", "--dest"):
        ap.add_argument(opt, required=True)
    ap.add_argument("--grid-config", default="v1.0", choices=("v1.0", "v1.1"))
    a = ap.parse_args()
    rice = pd.read_csv(a.rice_positions)
    rice["split"] = np.where(rice.scheme == "final", "final", rice.scheme.astype(str) + "_fold" + rice.fold.astype(str))
    ipk = pd.read_csv(a.ipk_positions)
    ipk["dataset"] = "IPK"
    ripr = pd.read_csv(a.ripr_positions)
    ripr["dataset"] = "RIPR_leaf"
    parts = []
    for df in (rice, ipk, ripr):
        parts.append(edge_table(df, selected_family(df, ["dataset", "split", "target"])))
    parts.append(maize_rows(a))
    out = pd.concat(parts, ignore_index=True)
    for c in ("cand_lower", "cand_upper"):
        out[c.replace("cand", "share_cand")] = (out[c] / out.n_candidates).round(4)
    for c in ("sel_lower", "sel_upper"):
        out[c.replace("sel", "share_sel")] = (out[c] / out.n_used_by_selected.replace(0, np.nan)).round(4)
    if a.grid_config == "v1.0":
        out["v1_1_extension"] = out.apply(extension, axis=1)
    else:
        ends = out.apply(end_points, axis=1)
        out["lower_end"] = [e[0] for e in ends]
        out["upper_end"] = [e[1] for e in ends]
    os.makedirs(os.path.dirname(os.path.abspath(a.dest)), exist_ok=True)
    out.to_csv(a.dest, index=False)
    print(len(out))


if __name__ == "__main__":
    main()
