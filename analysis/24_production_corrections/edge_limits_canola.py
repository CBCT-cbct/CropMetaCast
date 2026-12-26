"""edge_limits_canola.py -- classify the grid-end selections of a canola production run (IPK, RIPR) by
the prediction change in the corresponding limit (second-round correction rule; see edge_limits_rice.py).

For every row of a grid-position table (grid_edges_canola.py) that sits at a grid end and is used by the
selected model of its split -- LIN-G delta (selected LIN-G; LIN-GT with w1 > 0; BLEND with w > 0), LIN-T
ridge fraction (selected LIN-T; LIN-GT with w2 > 0; BLEND with w < 1), WK delta and w (selected WK), BLEND w,
ENET alpha (selected ENET), KRR alpha and gamma multiplier (selected KRR) -- the component is refitted on
the outer-training lines at the grid end, in the limit and two grid steps beyond the end, and the largest
change of the outer-test predictions (final split: all lines, the production 'pred') is recorded in units
of the standard deviation of the training labels (for stacked / blended models also after multiplying by
the component's weight, weights held fixed).
Limits: ridge fraction / KRR alpha -> 0: minimum-norm interpolation (eigenvalues > 1e-12 x the largest);
-> infinity: the training mean. REML delta -> infinity (h2 -> 0): the training mean; the canola REML grid
contains delta = 0 (h2 = 1), so its lower end is the bound itself. ENET alpha at alpha_max is the all-zero
model; at the smallest alpha the production path is continued by two further points of its log spacing and
that two-step change is the measure (the ENET grid is stored in descending order, so the position tables'
at_lower flag of an ENET row means alpha_max; the 'end' column written here is in value order).
KRR gamma ends are reported, not measured (they are handled by the +2 / +4 extension rule).
Two grid steps: REML delta x 10^+-0.1, ridge fraction x 10^+-0.3, KRR alpha x 100^+-1.

Usage:
  python edge_limits_canola.py --production-code ../11_production_models --dataset IPK --data DATA.npz \\
      --meta META.json --runs RUN_DIR --positions POSITIONS.csv.gz --dest OUT.csv [--summary OUT_summary.csv]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

TOL_SD = 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--production-code", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--positions", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--summary", default=None)
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.production_code))
    import canola_production_lib as L
    import canola_production_run as R

    with open(a.meta, encoding="utf-8") as f:
        meta = json.load(f)
    z = np.load(a.data)
    G, T, M = z["G"].astype(float), z["T"].astype(float), z["M"].astype(float)
    K_G = L.grm(G)
    K_T, _ = L.linear_kernel_global(T)
    # ENET features as fit_target_multi builds them (auto mode: PCA-reduced when the data are wide)
    wide_enet = G.shape[1] + T.shape[1] > L.ENET_WIDE_THRESHOLD
    splits = R.build_outer_splits(meta["n"], K_G)
    tix = {t: i for i, t in enumerate(meta["m_ids"])}
    res_by = {}
    for run in a.runs:
        for fn in sorted(os.listdir(run)):
            if fn.endswith(".pkl"):
                with open(os.path.join(run, fn), "rb") as f:
                    pay = pickle.load(f)
                for t, r in pay["results"].items():
                    res_by[(fn[:-4], int(t))] = r
    pos = pd.read_csv(a.positions)
    pos = pos[(pos.on_grid == True)]  # noqa: E712
    pos = pos[(pos.at_lower == True) | (pos.at_upper == True)]  # noqa: E712

    def hp(r, fam, split):
        return r["candidate_parameters"].get(fam, {})

    def usage(r, fam, split):
        sel = r["best"]
        if fam == "LIN-G":
            if sel == "LIN-G":
                return 1.0
            if sel == "LIN-GT" and hp(r, "LIN-GT", split).get("w1", 0) > 0:
                return float(hp(r, "LIN-GT", split)["w1"])
            if sel == "BLEND" and hp(r, "BLEND", split).get("w", 0) > 0:
                return float(hp(r, "BLEND", split)["w"])
            return None
        if fam == "LIN-T":
            if sel == "LIN-T":
                return 1.0
            if sel == "LIN-GT" and hp(r, "LIN-GT", split).get("w2", 0) > 0:
                return float(hp(r, "LIN-GT", split)["w2"])
            if sel == "BLEND" and hp(r, "BLEND", split).get("w", 1) < 1:
                return 1.0 - float(hp(r, "BLEND", split)["w"])
            return None
        return 1.0 if sel == fam else None

    rows = []
    for split, grp in pos.groupby("split"):
        tr, te = splits[split]
        cache = {}
        for _, row in grp.iterrows():
            ti = tix[row.target]
            r = res_by[(split, ti)]
            wgt = usage(r, row.family, split)
            if wgt is None:
                continue
            end = "lower" if row.at_lower == True else "upper"  # noqa: E712
            rec = dict(dataset=a.dataset, split=split, split_type="final" if split == "final" else "outer",
                       target=row.target, selected=r["best"], family=row.family, parameter=row.parameter, end=end,
                       value=float(row.value), weight=wgt, max_abs_change_sd=np.nan, weighted_change_sd=np.nan,
                       two_step_change_sd=np.nan, two_step_change_alpha_scaled_sd=np.nan, min_eigenvalue=np.nan,
                       classification="")
            y = M[:, ti]
            ma = np.isfinite(y[tr])
            a_obs = tr[ma]
            yo = y[a_obs]
            sd, mean = float(np.std(yo)), float(np.mean(yo))
            mkey = ma.tobytes()
            fam, par = row.family, row.parameter
            if par == "w":
                rec["classification"] = "natural (bounded weight)"
                rows.append(rec)
                continue
            if fam == "KRR" and par == "gamma_mult":
                # gamma end of the final grid: refit at the end point and two further factor-2 steps beyond it,
                # alpha held at its selected value (two_step_change_sd) and alpha scaled by the same factor
                # (two_step_change_alpha_scaled_sd: the small-gamma limit is then a linear kernel ridge fit)
                h = hp(r, "KRR", split)
                ckey = ("KRR", mkey)
                if ckey not in cache:
                    st = L.feature_state(G[tr], min_sd=L.KRR_MIN_SD)
                    Xa, cols = L.feature_matrix(G, tr, st)
                    Xb, _ = L.feature_matrix(G, te, st, cols)
                    cache[ckey] = (Xa[ma], Xb, max(len(cols), 1))
                Xo, Xb, p = cache[ckey]
                gm, al = float(row.value), float(h["alpha"])
                yc = yo - mean
                fac = 0.25 if end == "lower" else 4.0

                def _krr_g(gmult, alpha):
                    g_ = gmult / p
                    Kt_, Kc_ = L._rbf_kernel(Xo, Xo, g_), L._rbf_kernel(Xb, Xo, g_)
                    return Kc_ @ np.linalg.solve(Kt_ + alpha * np.eye(len(Kt_)), yc) + mean
                p_end = _krr_g(gm, al)
                ch = float(np.max(np.abs(_krr_g(gm * fac, al) - p_end))) / sd if sd > 0 else np.nan
                chs = float(np.max(np.abs(_krr_g(gm * fac, al * fac) - p_end))) / sd if sd > 0 else np.nan
                rec.update(max_abs_change_sd=ch, weighted_change_sd=ch * wgt, two_step_change_sd=ch,
                           two_step_change_alpha_scaled_sd=chs,
                           classification=("natural (two-step change <= 1e-3 SD)" if ch <= TOL_SD
                                           else "genuine (two-step change > 1e-3 SD)"))
                rows.append(rec)
                continue
            if fam == "ENET":
                # the ENET grid is stored in descending order: grid index 0 (at_lower in the position table) is
                # alpha_max, the all-zero model; the last index is the smallest alpha. 'end' is written in value
                # order (alpha_max = upper end).
                if row.at_lower == True:  # noqa: E712
                    rec.update(end="upper", max_abs_change_sd=0.0, weighted_change_sd=0.0, two_step_change_sd=0.0,
                               classification="natural (alpha_max, all-zero model)")
                    rows.append(rec)
                    continue
                rec["end"] = "lower"
                # smallest alpha: the production path (descending, warm-started) continued by two further points
                # of the same log spacing; its first points are the production fits themselves
                ekey = ("ENET", mkey)
                if ekey not in cache:
                    if wide_enet:
                        cache[ekey] = L.gt_concat_feature_of_pca(G, T, tr, te, L.ENET_PCA_Q)
                    else:
                        cache[ekey] = L.gt_concat_feature_of(G, T, tr, te)
                Xa_full, Xb_full = cache[ekey]
                Xo = Xa_full[ma]
                amax = max(float(np.max(np.abs(Xo.T @ (yo - yo.mean())))) / (max(len(yo), 1) * L.ENET_L1_RATIO), 1e-8)
                grid = np.geomspace(amax, amax * 1e-3, L.ENET_N_ALPHA)
                step = 1e-3 ** (1.0 / (L.ENET_N_ALPHA - 1))
                extra = int(row.grid_size) - L.ENET_N_ALPHA
                if extra > 0:
                    grid = np.concatenate([grid, grid[-1] * step ** np.arange(1, extra + 1)])
                grid_ext = np.concatenate([grid, grid[-1] * step ** np.arange(1, 3)])
                models = L._enet_path_fit(Xo, yo, grid_ext, L.ENET_L1_RATIO)
                p_end, p_two = models[len(grid) - 1].predict(Xb_full), models[-1].predict(Xb_full)
                ch2 = float(np.max(np.abs(p_two - p_end))) / sd if sd > 0 else np.nan
                rec.update(two_step_change_sd=ch2, max_abs_change_sd=ch2, weighted_change_sd=ch2 * wgt,
                           classification=("natural (two-step change <= 1e-3 SD)" if ch2 <= TOL_SD
                                           else "genuine (two-step change > 1e-3 SD)"))
                if abs(float(grid[-1]) - float(row.value)) > 1e-9 * float(row.value):
                    rec["classification"] += " [grid end differs from the stored value]"
                rows.append(rec)
                continue
            if par == "delta":
                if end == "lower" and float(row.value) == 0.0:
                    rec["classification"] = "natural (bounded: delta = 0, h2 = 1, on the grid)"
                    rows.append(rec)
                    continue
                if fam == "LIN-G":
                    kkey = ("G", mkey)
                    K = K_G
                else:
                    w = float(hp(r, "WK", split)["w"])
                    kkey = ("WK", w, mkey)
                    K = w * K_G + (1.0 - w) * K_T
                if kkey not in cache:
                    cache[kkey] = (L.REMLEigen(K[np.ix_(a_obs, a_obs)]), K[np.ix_(te, a_obs)])
                reml, Kc = cache[kkey]
                U, d, it = reml.U, reml.d, reml.it
                yt = U.T @ yo

                def _gblup(delta):
                    wv = 1.0 / (d + delta + 1e-12)
                    b0 = float(np.sum(wv * it * yt) / np.sum(wv * it * it))
                    return b0 + Kc @ (U @ (wv * (yt - it * b0)))
                delta = float(row.value)
                p_end = _gblup(delta)
                p_two = _gblup(delta * 10.0 ** (0.1 if end == "upper" else -0.1))
                p_lim = np.full(len(te), mean) if end == "upper" else _gblup(0.0)
                rec["min_eigenvalue"] = float(d.min())
            elif fam == "LIN-T":
                tkey = ("T", mkey)
                if tkey not in cache:
                    st = L.feature_state(T[tr])
                    Xa, cols = L.feature_matrix(T, tr, st)
                    Xb, _ = L.feature_matrix(T, te, st, cols)
                    cache[tkey] = L.DualRidgePath(Xa, Xb, ma)
                path = cache[tkey]
                frac = float(row.value)
                p_end = path.path(yo, [frac])[0]
                p_two = path.path(yo, [frac * 10.0 ** (0.3 if end == "upper" else -0.3)])[0]
                if end == "upper":
                    p_lim = np.full(len(te), mean)
                else:
                    proj = path.project @ (yo - mean)
                    keep = path.v > 1e-12 * float(path.v.max())
                    p_lim = mean + path.cross[:, keep] @ (proj[keep] / path.v[keep])
                rec["min_eigenvalue"] = float(path.v.min())
            elif fam == "KRR" and par == "alpha":
                h = hp(r, "KRR", split)
                ckey = ("KRR", mkey)
                if ckey not in cache:
                    st = L.feature_state(G[tr], min_sd=L.KRR_MIN_SD)
                    Xa, cols = L.feature_matrix(G, tr, st)
                    Xb, _ = L.feature_matrix(G, te, st, cols)
                    cache[ckey] = (Xa[ma], Xb, max(len(cols), 1))
                Xo, Xb, p = cache[ckey]
                gamma = float(h["gamma_mult"]) / p
                Kt, Kc = L._rbf_kernel(Xo, Xo, gamma), L._rbf_kernel(Xb, Xo, gamma)
                yc = yo - mean
                dK, UK = np.linalg.eigh(Kt)
                al = float(row.value)

                def _krr(alpha):
                    return Kc @ np.linalg.solve(Kt + alpha * np.eye(len(Kt)), yc) + mean
                p_end = _krr(al)
                p_two = _krr(al * (100.0 if end == "upper" else 0.01))
                if end == "upper":
                    p_lim = np.full(len(te), mean)
                else:
                    keep = dK > 1e-12 * float(dK.max())
                    p_lim = Kc @ (UK[:, keep] @ ((UK[:, keep].T @ yc) / dK[keep])) + mean
                rec["min_eigenvalue"] = float(dK.min())
            else:
                rec["classification"] = "not measured"
                rows.append(rec)
                continue
            ch = float(np.max(np.abs(p_lim - p_end))) / sd if sd > 0 else np.nan
            rec["max_abs_change_sd"] = ch
            rec["weighted_change_sd"] = ch * wgt
            rec["two_step_change_sd"] = float(np.max(np.abs(p_two - p_end))) / sd if sd > 0 else np.nan
            if ch <= TOL_SD:
                rec["classification"] = "natural (limit change <= 1e-3 SD)"
            elif par == "delta":
                rec["classification"] = "natural (bounded h2), limit change > 1e-3 SD"
            else:
                rec["classification"] = "genuine (limit change > 1e-3 SD)"
            rows.append(rec)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.dest)), exist_ok=True)
    df.to_csv(a.dest, index=False)
    if a.summary and len(df):
        g = df.groupby(["dataset", "split_type", "family", "parameter", "end", "classification"], dropna=False)
        g.agg(n=("target", "size"), min_change_sd=("max_abs_change_sd", "min"), max_change_sd=("max_abs_change_sd", "max"),
              max_weighted_change_sd=("weighted_change_sd", "max"),
              min_two_step_change_sd=("two_step_change_sd", "min"), max_two_step_change_sd=("two_step_change_sd", "max"),
              min_two_step_change_alpha_scaled_sd=("two_step_change_alpha_scaled_sd", "min"),
              max_two_step_change_alpha_scaled_sd=("two_step_change_alpha_scaled_sd", "max")).reset_index().to_csv(a.summary, index=False)
    print(json.dumps(dict(dataset=a.dataset, rows=len(df),
                          by_class=df.classification.value_counts().to_dict() if len(df) else {})))


if __name__ == "__main__":
    main()
