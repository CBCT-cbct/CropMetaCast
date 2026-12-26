"""leaf_edge_limits.py -- classify the grid-end selections of the maize leaf v1.1 run (panel metabolites
and sugar ratios) by the prediction change in the corresponding limit (second-round correction rule; see
24_production_corrections/edge_limits_rice.py).

Outer folds (both partitions): every T ridge (panel_T_ridge / ratio_T) selection at an end of the v1.1
alpha grid and every GE4 / GE5 selection at an end of the G alpha grid or (GE5) of the bandwidth grid is
refitted on the fold's training lines with the frozen pipeline functions (cached T blocks; extended
genotyped training set for GE4 / GE5), at the grid end, in the limit and two grid steps beyond; the
largest change of the outer-test predictions is recorded in units of the standard deviation of the
training labels, and multiplied by the component's stacking weight of that fold (weights held fixed) for
the production stack (panel_GT / ratio_GT). A grid end is "used" when that weight is > 0.
Deployment models (all lines): the same for T alpha_T at a grid end (in-sample fitted values of the 390
analysis lines, stored-precision T features, as the deployment refit computes them).
Limits: alpha -> 0: minimum-norm interpolation on the centred training kernel (eigenvalues > 1e-12 x the
largest); alpha -> infinity: the training mean. GE5 h -> 0: the centred, trace-scaled Gaussian kernel tends
to the centred, trace-scaled GBLUP kernel (GE4) at the same alpha; h -> infinity: the training mean. Two
grid steps: T alpha x 100^-+1 (the v1.1 T grid has one decade between its outer points), G alpha
x 10^-+0.5, h x 4^-+1.

The pipeline modules locate their outputs under /work/maize/leaf/out; --out-root redirects the two track
directories (and their T-block caches) to another output tree, read only, e.g. the v1.1 tree.
Usage: python leaf_edge_limits.py --pipeline-code CODE_DIR --out-root OUT_TREE --dest OUT.csv [--summary S.csv]
"""
import argparse
import importlib
import os
import sys

import numpy as np
import pandas as pd

TOL_SD = 1e-3
TRACKS = {"panel": ("panel_core", "panel_T_ridge", "panel_GE4", "panel_GE5"),
          "ratio": ("ratio_panel_core", "ratio_T", "ratio_GE4", "ratio_GE5")}


def min_norm(Kt, Ct, y):
    """Limit alpha -> 0 of cc.masked_ridge (same centring on the finite-label rows)."""
    mask = np.isfinite(y)
    k = Kt[np.ix_(mask, mask)]
    mean = k.mean(0)
    grand = float(k.mean())
    k = k - mean[None, :] - mean[:, None] + grand
    c = Ct[:, mask]
    c = c - c.mean(1, keepdims=True) - mean[None, :] + grand
    val, U = np.linalg.eigh(k)
    val = np.maximum(val, 0.)
    keep = val > 1e-12 * float(val.max())
    mu = float(y[mask].mean())
    return mu + (c @ U[:, keep]) @ ((U[:, keep].T @ (y[mask] - mu)) / val[keep]), float(val.min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline-code", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--out-root", default="/work/maize/leaf/out")
    ap.add_argument("--grid", default="v1.1", help="grid configuration of the run (leaf_grid_run.EXTENSIONS)")
    a = ap.parse_args()
    sys.path.insert(0, a.pipeline_code)
    r6 = importlib.import_module("round6_common")
    EXT = importlib.import_module("leaf_grid_run").EXTENSIONS[a.grid]
    fm = importlib.import_module("final_models_round5_panel")
    rows = []
    blocks_shared = None

    def record(**kw):
        ch, two, w = kw["max_abs_change_sd"], kw["two_step_change_sd"], kw["weight"]
        kw.update(weighted_change_sd=ch * w, used=bool(w > 0),
                  classification="natural (limit change <= 1e-3 SD)" if ch <= TOL_SD else "genuine (limit change > 1e-3 SD)")
        rows.append(kw)

    for kind, (modname, famT, fam4, fam5) in TRACKS.items():
        mod = importlib.import_module(modname)
        rel = os.path.relpath(mod.OUT, "/work/maize/leaf/out")
        mod.OUT = os.path.join(a.out_root, rel)
        mod.CACHE = os.path.join(mod.OUT, "cache")
        cc = mod.cc
        targets = mod.panel20() if kind == "panel" else list(r6.RATIOS)
        aT = list(EXT["t_low"]) + [float(x) for x in cc.ALPHAS] + list(EXT["t_high"])
        aG = list(EXT["g_low"]) + [float(x) for x in mod.r4.FINE_ALPHAS] + list(EXT["g_high"])
        hG = list(EXT["h_low"]) + [0.25, 0.5, 1.0, 2.0, 4.0] + list(EXT["h_high"])
        print(kind, "outputs read from", os.path.realpath(mod.OUT), flush=True)
        W = pd.read_csv(os.path.join(mod.OUT, "stacking_weights_per_fold.csv"))
        if blocks_shared is None:
            # one T-block cache for both tracks, as in run_leaf.py (built by the panel module)
            pmod = importlib.import_module("panel_core")
            assert os.path.exists(os.path.join(pmod.CACHE, "tblocks_std.npz")), pmod.CACHE
            blocks_shared = pmod.build_t_blocks("std")
        blocks = blocks_shared
        cu = mod.r4.cubic()
        _, K = mod.r4.grm_all()
        for target in targets:
            name = mod.r5.file_name(target)
            for scheme in mod.SCHEMES:
                selT = pd.read_csv(os.path.join(mod.OUT, "preds", f"{famT}__{name}__{scheme}__L1__selections.csv")).set_index("outer_fold")
                sel4 = pd.read_csv(os.path.join(mod.OUT, "preds", f"{fam4}__{name}__{scheme}__L1__selections.csv")).set_index("outer_fold")
                sel5 = pd.read_csv(os.path.join(mod.OUT, "preds", f"{fam5}__{name}__{scheme}__L1__selections.csv")).set_index("outer_fold")
                w = W[(W.target == target) & (W.scheme == scheme)].set_index("outer_fold")
                y = mod.r5.labels_any(target)
                lab = cc.order_residual_labels(y, cu["order"])
                for part in cu["parts"][scheme]:
                    k = int(part["outer"])
                    base = dict(kind=kind, target=target, scheme=scheme, outer_fold=k, split_type="outer")
                    al = float(selT.loc[k, "alpha"])
                    if al in (aT[0], aT[-1]):
                        Kt, Ct = blocks[(scheme, k, "outer")]
                        ytr_full, _ = lab(part["train"], part["test"])
                        ytr = np.asarray(ytr_full, dtype=np.float64)[part["train"]]
                        sd = float(np.nanstd(ytr))
                        p_end = cc.masked_ridge(Kt, Ct, ytr, [al])[0][0]
                        lower = al == aT[0]
                        p_two = cc.masked_ridge(Kt, Ct, ytr, [al * (0.01 if lower else 100.0)])[0][0]
                        if lower:
                            p_lim, me = min_norm(Kt, Ct, ytr)
                        else:
                            p_lim, me = np.full(len(p_end), float(np.nanmean(ytr))), np.nan
                        record(**base, family=famT, parameter="alpha", end="lower" if lower else "upper", value=al,
                               h=np.nan, weight=float(w.loc[k, famT]), min_eigenvalue=me,
                               max_abs_change_sd=float(np.max(np.abs(p_lim - p_end))) / sd,
                               two_step_change_sd=float(np.max(np.abs(p_two - p_end))) / sd)
                    for fam, sel in ((fam4, sel4), (fam5, sel5)):
                        ag = float(sel.loc[k, "alpha"])
                        h = float(sel.loc[k, "h"]) if fam == fam5 else 0.0
                        ends = []
                        if ag == aG[0]: ends.append(("alpha", "lower"))
                        if ag == aG[-1]: ends.append(("alpha", "upper"))
                        if fam == fam5 and h == hG[0]: ends.append(("h", "lower"))
                        if fam == fam5 and h == hG[-1]: ends.append(("h", "upper"))
                        if not ends:
                            continue
                        e = mod.r5.extended_fold_any(target, scheme, k, "L1")
                        tr, te, ytr = e["train"], e["test"], np.asarray(e["y_train"], np.float64)
                        sd = float(np.nanstd(ytr))
                        dtr, dev, med = mod.grm_d2(K, tr, te)

                        def kern(hh):
                            if hh == 0.0:
                                return cc.center_trace(K[np.ix_(tr, tr)], K[np.ix_(te, tr)])[:2]
                            return cc.center_trace(np.exp(-hh * dtr / med), np.exp(-hh * dev / med))[:2]
                        kk, cr = kern(h)
                        p_end = cc.masked_ridge(kk, cr, ytr, [ag])[0][0]
                        for par, end in ends:
                            me = np.nan
                            if par == "alpha":
                                p_two = cc.masked_ridge(kk, cr, ytr, [ag * 10.0 ** (0.5 if end == "upper" else -0.5)])[0][0]
                                if end == "upper":
                                    p_lim = np.full(len(p_end), float(np.nanmean(ytr)))
                                else:
                                    p_lim, me = min_norm(kk, cr, ytr)
                            else:
                                k2, c2 = kern(h * (4.0 if end == "upper" else 0.25))
                                p_two = cc.masked_ridge(k2, c2, ytr, [ag])[0][0]
                                if end == "upper":
                                    p_lim = np.full(len(p_end), float(np.nanmean(ytr)))
                                else:
                                    k0, c0 = kern(0.0)
                                    p_lim = cc.masked_ridge(k0, c0, ytr, [ag])[0][0]
                            record(**base, family=fam, parameter=par, end=end, value=ag if par == "alpha" else h,
                                   h=h, weight=float(w.loc[k, fam]), min_eigenvalue=me,
                                   max_abs_change_sd=float(np.max(np.abs(p_lim - p_end))) / sd,
                                   two_step_change_sd=float(np.max(np.abs(p_two - p_end))) / sd)
        # deployment models: T ridge at a grid end (in-sample fitted values on the 390 analysis lines)
        dep = os.path.join(mod.OUT, "deployment")
        if os.path.exists(os.path.join(dep, "shared_T_training.npz")):
            X = np.load(os.path.join(dep, "shared_T_training.npz"), allow_pickle=True)["X"].astype(np.float64)
            kT, cT = fm.cc.block_kernel(X, X)
            for target in targets:
                z = np.load(os.path.join(dep, mod.r5.file_name(target), "model.npz"), allow_pickle=True)
                if "yT" not in z.files or "alpha_T" not in z.files:
                    print("deployment without yT/alpha_T, skipped:", kind, target)
                    continue
                al = float(np.asarray(z["alpha_T"]).ravel()[0])
                if al not in (aT[0], aT[-1]):
                    continue
                yT = np.asarray(z["yT"], np.float64)
                sd = float(np.nanstd(yT))
                lower = al == aT[0]
                p_end = cc.masked_ridge(kT, cT, yT, [al])[0][0]
                p_two = cc.masked_ridge(kT, cT, yT, [al * (0.01 if lower else 100.0)])[0][0]
                p_lim, me = (min_norm(kT, cT, yT) if lower else (np.full(len(p_end), float(np.nanmean(yT))), np.nan))
                record(kind=kind, target=target, scheme="deployment", outer_fold=-1, split_type="final",
                       family=famT, parameter="alpha", end="lower" if lower else "upper", value=al, h=np.nan,
                       weight=float(np.asarray(z["weights"]).ravel()[0]), min_eigenvalue=me,
                       max_abs_change_sd=float(np.max(np.abs(p_lim - p_end))) / sd,
                       two_step_change_sd=float(np.max(np.abs(p_two - p_end))) / sd)
    df = pd.DataFrame(rows)
    df.to_csv(a.dest, index=False)
    if a.summary and len(df):
        g = df.groupby(["kind", "split_type", "family", "parameter", "end", "used", "classification"])
        g.agg(n=("target", "size"), max_change_sd=("max_abs_change_sd", "max"),
              max_weighted_change_sd=("weighted_change_sd", "max"),
              max_two_step_change_sd=("two_step_change_sd", "max"),
              min_eigenvalue_min=("min_eigenvalue", "min")).reset_index().to_csv(a.summary, index=False)
    print(len(df), df.classification.value_counts().to_dict() if len(df) else {})


if __name__ == "__main__":
    main()
