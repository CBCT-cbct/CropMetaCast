"""edge_limits_rice.py -- classify the grid-end selections of a rice production run by the prediction
change in the corresponding limit (second-round correction rule).

Rule: a grid end used by a production selection (final fit or outer fold) is a natural limit when moving
beyond it changes the predictions by at most 1e-3 standard deviations of the target (no-ridge or
infinite-ridge limit), or when the parameter is bounded (WK / BLEND weight in [0, 1]; REML delta at the
h2 = 0 / h2 = 1 boundary); otherwise it is genuine and the grid is extended.

For every row of a grid-position table (grid_edges_rice.py) that sits at a grid end and is used by the
selected model of its target-fold -- LIN-G delta (selected LIN-G; LIN-GT with wG > 0; BLEND with w > 0),
LIN-T ridge fraction (selected LIN-T; LIN-GT with wT > 0; BLEND with w < 1), WK delta and w (selected WK),
BLEND w, ENET alpha (selected ENET), KRR alpha and gamma multiplier (selected KRR) -- the component is
refitted on the outer-training lines at the grid end and in the limit, and the largest change of the
predictions (outer-test lines; final fits: all lines, i.e. the production 'pred') is recorded in units of
the standard deviation of the training labels; for a stacked or blended model the change is also given
after multiplying by the component's weight (weights held fixed).
Limits: ridge fraction / KRR alpha -> 0: minimum-norm interpolation (eigenvalues > 1e-12 x the largest);
-> infinity: the training mean. REML delta -> infinity (h2 -> 0): the training mean; delta -> 0 (h2 -> 1):
minimum-norm kernel interpolation (eigenvalues > 1e-10 x the largest). two_step_change_sd: the change
for two further steps of the grid spacing beyond the end (REML delta x 10^+-0.1, ridge fraction x 10^+-0.5,
KRR alpha x 100^+-1), informative where the limit itself is ill-conditioned. ENET alpha at alpha_max is the
all-zero model (prediction = intercept) and cannot change beyond it; at the ENET lower end (no usable limit)
the production path is continued by two further points of its log spacing and that two-step change is the
measure. The ENET grid is stored in descending order (index 0 = alpha_max), so in the position tables
at_lower / at_upper of an ENET row mean grid index 0 / last; the 'end' column written here is in value order
(alpha_max = upper end, smallest alpha = lower end). KRR gamma ends are not measured here (they are extended).

Usage:
  python edge_limits_rice.py --production-code ../11_production_models --dataset Rice210 --data-dir DATA \\
      --merged-dir MERGED --positions POSITIONS.csv.gz --dest OUT.csv [--summary OUT_summary.csv]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

TOL_SD = 1e-3
SCHEMES = ("random0", "random1", "genetic", "final")


def _pinv_apply(U, d, v, rel):
    keep = d > rel * max(float(d.max()), 1e-300)
    return U[:, keep] @ (v[keep] / d[keep])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--production-code", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--merged-dir", required=True)
    ap.add_argument("--positions", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--families", default=None, help="comma-separated families to classify (default: all)")
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.production_code))
    import rice_production_lib as rl
    import rice_production_run as rpr

    z, folds = rpr.load_bundle(a.dataset, a.data_dir)
    Y = np.asarray(z["Y"], float)
    K_G = np.asarray(z["K_G"], float)
    K_T = np.asarray(z["K_T"], float) if "K_T" in z.files else None
    T_raw = np.asarray(z["T_raw"], np.float32) if "T_raw" in z.files else None
    G_raw = np.asarray(z["G_raw"], np.float32) if "G_raw" in z.files else None
    targets = [str(t) for t in z["targets"]]
    tix = {t: i for i, t in enumerate(targets)}
    feature_of = rl.make_feature_of_gt(G_raw, T_raw) if T_raw is not None else rl.make_feature_of_single(G_raw)
    plan11 = rl.GridPlan(("v1.1",))
    diag = {}
    for s in SCHEMES:
        with open(os.path.join(a.merged_dir, f"{a.dataset}_{s}.json"), encoding="utf-8") as f:
            doc = json.load(f)
        for t, entries in doc["diagnostics"].items():
            for e in entries:
                diag[(s, int(e["fold"]), t)] = e
    pos = pd.read_csv(a.positions)
    pos = pos[(pos.dataset == a.dataset) & (pos.on_grid == True)]  # noqa: E712 (column may hold NaN)
    pos = pos[(pos.at_lower == True) | (pos.at_upper == True)]  # noqa: E712
    if a.families:
        pos = pos[pos.family.isin(a.families.split(","))]

    def usage(e, fam, par):
        sel, hp = e["selected"], e["hyperparameters"]
        if fam == "LIN-G":
            if sel == "LIN-G":
                return 1.0
            if sel == "LIN-GT" and hp["LIN-GT"].get("wG", 0) > 0:
                return float(hp["LIN-GT"]["wG"])
            if sel == "BLEND" and hp["BLEND"].get("w", 0) > 0:
                return float(hp["BLEND"]["w"])
            return None
        if fam == "LIN-T":
            if sel == "LIN-T":
                return 1.0
            if sel == "LIN-GT" and hp["LIN-GT"].get("wT", 0) > 0:
                return float(hp["LIN-GT"]["wT"])
            if sel == "BLEND" and hp["BLEND"].get("w", 1) < 1:
                return 1.0 - float(hp["BLEND"]["w"])
            return None
        return 1.0 if sel == fam else None

    rows = []
    for (s, fi), grp in pos.groupby(["scheme", "fold"]):
        cache = {}
        outer = rpr.folds_for_scheme(folds, s)
        tr, te = outer[int(fi)]
        for _, r in grp.iterrows():
            e = diag[(s, int(fi), r.target)]
            wgt = usage(e, r.family, r.parameter)
            if wgt is None:
                continue
            end = "lower" if r.at_lower == True else "upper"  # noqa: E712
            rec = dict(dataset=a.dataset, scheme=s, fold=int(fi), split_type="final" if s == "final" else "outer",
                       target=r.target, selected=e["selected"], family=r.family, parameter=r.parameter, end=end,
                       value=float(r.value), weight=wgt, max_abs_change_sd=np.nan, weighted_change_sd=np.nan,
                       two_step_change_sd=np.nan, two_step_change_alpha_scaled_sd=np.nan, min_eigenvalue=np.nan,
                       classification="")
            ti = tix[r.target]
            y = Y[:, ti]
            ma = np.isfinite(y[tr])
            a_obs = tr[ma]
            yo = y[a_obs]
            sd = float(np.std(yo))
            mean = float(np.mean(yo))
            key = (s, int(fi), ma.tobytes())
            if r.family in ("WK", "BLEND") and r.parameter == "w":
                rec["classification"] = "natural (bounded weight)"
                rows.append(rec)
                continue
            if r.family == "KRR" and r.parameter == "gamma_mult":
                # gamma end of the final grid: refit at the end point and two further factor-2 steps beyond it,
                # alpha held at its selected value (two_step_change_sd) and alpha scaled by the same factor
                # (two_step_change_alpha_scaled_sd: the small-gamma limit is then a linear kernel ridge fit)
                hpk = e["hyperparameters"]["KRR"]
                ckey = ("KRR",) + key
                if ckey not in cache:
                    st = rl.feature_state(G_raw[tr], floor=rl.KRR_VAR_FLOOR)
                    Xa, cols = rl.feature_matrix(G_raw, tr, st)
                    Xb, _ = rl.feature_matrix(G_raw, te, st, cols)
                    cache[ckey] = (rl._sqdist(Xa[ma], Xa[ma]), rl._sqdist(Xb, Xa[ma]), max(Xa.shape[1], 1))
                D_tr, D_cr, p = cache[ckey]
                gm, al = float(r.value), float(hpk["alpha"])
                yc = yo - mean
                fac = 0.25 if end == "lower" else 4.0

                def _krr_g(gmult, alpha):
                    g_ = gmult / p
                    pth = rl.KernelRidgePath(rl._rbf_from_sqdist(D_tr, g_), rl._rbf_from_sqdist(D_cr, g_))
                    return pth.path(yc, [alpha])[0][0] + mean
                p_end = _krr_g(gm, al)
                ch = float(np.max(np.abs(_krr_g(gm * fac, al) - p_end))) / sd if sd > 0 else np.nan
                chs = float(np.max(np.abs(_krr_g(gm * fac, al * fac) - p_end))) / sd if sd > 0 else np.nan
                rec.update(max_abs_change_sd=ch, weighted_change_sd=ch * wgt, two_step_change_sd=ch,
                           two_step_change_alpha_scaled_sd=chs,
                           classification=("natural (two-step change <= 1e-3 SD)" if ch <= TOL_SD
                                           else "genuine (two-step change > 1e-3 SD)"))
                rows.append(rec)
                continue
            if r.family == "ENET":
                # descending grid: index 0 (at_lower in the position table) is alpha_max
                if r.at_lower == True:  # noqa: E712
                    rec.update(end="upper", max_abs_change_sd=0.0, weighted_change_sd=0.0, two_step_change_sd=0.0,
                               classification="natural (alpha_max, all-zero model)")
                    rows.append(rec)
                    continue
                rec["end"] = "lower"
                # lower end: the production path (descending, warm-started) continued by two further points of
                # the same log spacing; its first points are the production fits themselves
                ekey = ("ENET",) + key
                if ekey not in cache:
                    cache[ekey] = feature_of(tr, te)
                Xa, Xb = cache[ekey]
                grid = rl.enet_alpha_grid_multi(Xa[ma], yo, plan11)
                step = plan11.enet_min_ratio ** (1.0 / (plan11.enet_n_alpha - 1))
                grid_ext = np.concatenate([grid, grid[-1] * step ** np.arange(1, 3)])
                models = rl._enet_path_fit(Xa[ma], yo, grid_ext, rl.ENET_L1_RATIO)
                p_end, p_two = models[len(grid) - 1].predict(Xb), models[-1].predict(Xb)
                ch2 = float(np.max(np.abs(p_two - p_end))) / sd if sd > 0 else np.nan
                rec.update(two_step_change_sd=ch2, max_abs_change_sd=ch2, weighted_change_sd=ch2 * wgt,
                           classification=("natural (two-step change <= 1e-3 SD)" if ch2 <= TOL_SD
                                           else "genuine (two-step change > 1e-3 SD)"))
                if abs(float(grid[-1]) - float(r.value)) > 1e-9 * float(r.value):
                    rec["classification"] += " [grid end differs from the stored value]"
                rows.append(rec)
                continue
            if r.family in ("LIN-G", "WK") and r.parameter == "delta":
                if r.family == "LIN-G":
                    K = K_G
                    kkey = ("G",) + key
                else:
                    w = float(e["hyperparameters"]["WK"]["w"])
                    K = w * K_G + (1.0 - w) * K_T
                    kkey = ("WK", w) + key
                if kkey not in cache:
                    cache[kkey] = (rl.REMLEigen(K[np.ix_(a_obs, a_obs)]), K[np.ix_(te, a_obs)])
                reml, Kc = cache[kkey]
                U, d, it = reml.U, reml.d, reml.it
                yt = U.T @ yo
                def _gblup(delta):
                    wv = 1.0 / (d + delta + 1e-12)
                    b0 = float(np.sum(wv * it * yt) / np.sum(wv * it * it))
                    return b0 + Kc @ (U @ (wv * (yt - it * b0)))
                delta = float(r.value)
                p_end = _gblup(delta)
                p_two = _gblup(delta * 10.0 ** (0.1 if end == "upper" else -0.1))
                if end == "upper":
                    p_lim = np.full(len(te), mean)
                else:
                    # h2 -> 1: generalised least squares intercept and minimum-norm interpolation
                    keep = d > 1e-10 * float(d.max())
                    wk = np.zeros_like(d)
                    wk[keep] = 1.0 / d[keep]
                    den = float(np.sum(wk * it * it))
                    # a kernel centred on the training lines (final fits on all lines) has the constant vector
                    # in its null space; the GLS intercept over the kept eigen-directions is then a ratio of
                    # rounding errors, and the intercept of the limit is the training mean
                    centred = den * float(d.max()) <= 1e-8 * float(np.sum(it * it))
                    b0l = mean if (centred or den <= 0) else float(np.sum(wk * it * yt) / den)
                    p_lim = b0l + Kc @ (U @ (wk * (yt - it * b0l)))
                rec["min_eigenvalue"] = float(d.min())
            elif r.family == "LIN-T":
                tkey = ("T",) + key
                if tkey not in cache:
                    Xa, Xb, _ = rl.standardize_pair(T_raw, tr, te)
                    cache[tkey] = rl.DualRidgePath(Xa, Xb, ma)
                path = cache[tkey]
                frac = float(r.value)
                p_end = path.path(yo, [frac])[0]
                p_two = path.path(yo, [frac * 10.0 ** (0.5 if end == "upper" else -0.5)])[0]
                if end == "upper":
                    p_lim = np.full(len(te), float(np.mean(yo)))
                else:
                    proj = path.project @ (yo - float(np.mean(yo)))
                    keep = path.v > 1e-12 * float(path.v.max())
                    p_lim = float(np.mean(yo)) + path.cross[:, keep] @ (proj[keep] / path.v[keep])
                rec["min_eigenvalue"] = float(path.v.min())
            elif r.family == "KRR" and r.parameter == "alpha":
                hp = e["hyperparameters"]["KRR"]
                ckey = ("KRR",) + key
                if ckey not in cache:
                    st = rl.feature_state(G_raw[tr], floor=rl.KRR_VAR_FLOOR)
                    Xa, cols = rl.feature_matrix(G_raw, tr, st)
                    Xb, _ = rl.feature_matrix(G_raw, te, st, cols)
                    cache[ckey] = (rl._sqdist(Xa[ma], Xa[ma]), rl._sqdist(Xb, Xa[ma]), max(Xa.shape[1], 1))
                D_tr, D_cr, p = cache[ckey]
                gamma = float(hp["gamma_mult"]) / p
                path = rl.KernelRidgePath(rl._rbf_from_sqdist(D_tr, gamma), rl._rbf_from_sqdist(D_cr, gamma))
                yc = yo - mean
                p_end = path.path(yc, [float(r.value)])[0][0] + mean
                p_two = path.path(yc, [float(r.value) * (100.0 if end == "upper" else 0.01)])[0][0] + mean
                if end == "upper":
                    p_lim = np.full(len(te), mean)
                else:
                    p_lim = path.K_cross @ _pinv_apply(path.U, path.d, path.U.T @ yc, 1e-12) + mean
                rec["min_eigenvalue"] = float(path.d.min())
            else:
                rec["classification"] = "not measured"
                rows.append(rec)
                continue
            ch = float(np.max(np.abs(p_lim - p_end))) / sd if sd > 0 else np.nan
            rec["max_abs_change_sd"] = ch
            rec["two_step_change_sd"] = float(np.max(np.abs(p_two - p_end))) / sd if sd > 0 else np.nan
            rec["weighted_change_sd"] = ch * wgt
            # REML delta: the upper end (h2 -> 0, no genomic signal) is a natural boundary; the lower end of the
            # grid is not h2 = 1 itself, so it is classified by its limit change like any other parameter
            bounded = r.family in ("LIN-G", "WK") and r.parameter == "delta" and end == "upper"
            if ch <= TOL_SD:
                rec["classification"] = "natural (limit change <= 1e-3 SD)"
            elif bounded:
                rec["classification"] = "natural (bounded h2), limit change > 1e-3 SD"
            else:
                rec["classification"] = "genuine (limit change > 1e-3 SD)"
            rows.append(rec)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.dest)), exist_ok=True)
    df.to_csv(a.dest, index=False)
    if a.summary and len(df):
        g = df.groupby(["dataset", "split_type", "family", "parameter", "end", "classification"], dropna=False)
        summ = g.agg(n=("target", "size"), min_change_sd=("max_abs_change_sd", "min"),
                     max_change_sd=("max_abs_change_sd", "max"),
                     max_weighted_change_sd=("weighted_change_sd", "max"),
                     min_two_step_change_sd=("two_step_change_sd", "min"),
                     max_two_step_change_sd=("two_step_change_sd", "max"),
                     min_two_step_change_alpha_scaled_sd=("two_step_change_alpha_scaled_sd", "min"),
                     max_two_step_change_alpha_scaled_sd=("two_step_change_alpha_scaled_sd", "max")).reset_index()
        summ.to_csv(a.summary, index=False)
    print(json.dumps(dict(dataset=a.dataset, rows=len(df),
                          by_class=df.classification.value_counts().to_dict() if len(df) else {})))


if __name__ == "__main__":
    main()
