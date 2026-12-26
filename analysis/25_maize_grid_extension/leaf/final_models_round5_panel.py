"""Round-5 deployable panel models: panel_GT = NNLS(ridge_full_T, GE4 GBLUP-ext, GE5 RKHS-ext) for the 20 matched
CUBIC leaf metabolites (protocol_round5.json -> tracks.D_panel.D4_deploy).

Same model and refit procedure as round 4 (final_models_round4.py), extended from 5 to 20 metabolites:
  * standard T (no technical hook: flowcell / GC-MS sample order are unavailable for new samples);
  * refit on all data (T: 390 CUBIC lines; G: 1,379 genotyped GC-MS lines; extra-line labels from the 1,379-line
    GC-MS table), hyperparameters (alpha_T, alpha_G4, (h, alpha_G5)) by 5-fold CV over the 390 analysis lines (frozen
    random-scheme outer folds; extra genotyped lines always in training), NNLS stacking weights (+ intercept) on the
    CV out-of-fold component predictions;
  * predictions on the L1 scale (log2 relative peak area with the CUBIC GC-MS sample-number trend removed).
Computation is shared across metabolites (all 20 labels are complete, so one eigendecomposition per kernel serves
every metabolite: ridge_multi performs the operations of cc.masked_ridge column by column). For the five round-4
targets the refit reproduces the round-4 model.npz files (checked in the round-5 panel report).
The training T matrix is stored in float32 (as in round 4); the stored-precision features define the deployed model
and are also used for the training-time fitted values written to fitted_a390.csv (reload check).

Usage inside the maize-ml env:
    import final_models_round5_panel as fm
    fm.refit_all(out_dir)                                  # <out_dir>/<metabolite>/model.npz + shared files
    P = fm.predict_many(out_dir, T_new, G_new)             # DataFrame: one column per metabolite (L1 scale)
T_new: n x 39,756 log1p TPM in the transcript order of shared_T_training.npz (gene_names);
G_new: n x 90,256 genotype dosages (0/1/2, NaN = missing) in the marker order of shared_G_params.npz (marker_names);
the genotype file GENO_NPZ of the training lines must be available (as in round 4).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import nnls

R5DIR = r"/work/maize/leaf/code"
if R5DIR not in sys.path:
    sys.path.insert(0, R5DIR)
import round5_common as r5  # noqa: E402

r4, cc, r3c = r5.r4, r5.cc, r5.r3c
GENO_NPZ = r"/work/maize/leaf/inputs/cubic_grid20kb.npz"
H_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
ALPHAS_T = list(cc.ALPHAS)
ALPHAS_G = list(r4.FINE_ALPHAS)
COMPONENTS = ["ridge_full_T", "GE4_gblup_ext", "GE5_rkhs_ext"]


# ----------------------------------------------------------------------------- kernels (unchanged from round 4)
def t_features(T_train, T_new):
    ft = cc.FeatureTransform("T").fit(T_train)
    return ft, ft.transform(T_train), ft.transform(T_new)


def geno_standardiser(G_all):
    call = np.isfinite(G_all).mean(0)
    p = np.nanmean(G_all, 0) / 2
    keep = (call >= 0.9) & (np.minimum(p, 1 - p) >= 0.05)
    Z = G_all[:, keep].astype(np.float64)
    mu = np.nanmean(Z, 0)
    Z = np.where(np.isfinite(Z), Z, mu)
    sd = Z.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (Z - mu) / sd
    K = Z @ Z.T / Z.shape[1]
    n = len(K)
    P = np.eye(n) - 1.0 / n
    gower = float(np.trace(P @ K @ P) / (n - 1))
    return dict(keep=keep, mu=mu, sd=sd, m=int(Z.shape[1]), gower=gower), Z, K / gower


def geno_cross(params, Z_train, G_new):
    Zn = G_new[:, params["keep"]].astype(np.float64)
    Zn = np.where(np.isfinite(Zn), Zn, params["mu"])
    Zn = (Zn - params["mu"]) / params["sd"]
    Kx = Zn @ Z_train.T / params["m"] / params["gower"]
    knn = np.sum(Zn * Zn, 1) / params["m"] / params["gower"]
    return Kx, knn


def rkhs(Ktr, Kev, kdiag_tr, kdiag_ev, h, med=None):
    dtr = np.maximum(kdiag_tr[:, None] + kdiag_tr[None, :] - 2 * Ktr, 0.0)
    dtr = (dtr + dtr.T) / 2
    np.fill_diagonal(dtr, 0.0)
    dev = np.maximum(kdiag_ev[:, None] + kdiag_tr[None, :] - 2 * Kev, 0.0)
    if med is None:
        med = float(np.median(dtr[np.triu_indices(len(dtr), 1)]))
    return np.exp(-h * dtr / med), np.exp(-h * dev / med), med


def ridge_multi(train, cross, Ymat, fractions=None, per_col=None):
    """cc.masked_ridge for every column of Ymat (one eigendecomposition per finite-label mask)."""
    train = np.asarray(train, dtype=np.float64)
    cross = np.asarray(cross, dtype=np.float64)
    Ymat = np.asarray(Ymat, dtype=np.float64).reshape(len(train), -1)
    masks = np.isfinite(Ymat)
    groups = {}
    for j in range(Ymat.shape[1]):
        groups.setdefault(masks[:, j].tobytes(), []).append(j)
    out = [None] * Ymat.shape[1]
    for cols in groups.values():
        mask = masks[:, cols[0]]
        k = train[np.ix_(mask, mask)]
        mean = k.mean(axis=0)
        grand = float(k.mean())
        centered = k - mean[None, :] - mean[:, None] + grand
        evaluation = cross[:, mask]
        evaluation = evaluation - evaluation.mean(axis=1, keepdims=True) - mean[None, :] + grand
        values, vectors = eigh(centered, check_finite=False)
        tolerance = 1e-9 * max(1., float(np.max(np.abs(values))))
        if values.min() < -tolerance:
            raise ValueError("Materially indefinite training kernel")
        values = np.maximum(values, 0.)
        for j in cols:
            y = Ymat[:, j]
            fr = np.asarray(per_col[j] if per_col is not None else fractions, dtype=np.float64)
            y_mean = float(y[mask].mean())
            projected = vectors.T @ (y[mask] - y_mean)
            duals = vectors @ (projected[:, None] / (values[:, None] + len(y) * fr[None, :]))
            out[j] = (y_mean + evaluation @ duals).T
    return out


def _l1(y, order, tr, ev):
    return cc.order_residual_labels(y, order)(tr, ev)


def panel20():
    return list(r4.cubic()["Y"].columns)


# ----------------------------------------------------------------------------- refit
def refit_selection(targets, Kall, log=print):
    """Round-4 refit_target for many metabolites: CV OOF over the frozen random folds, selection, NNLS weights."""
    cu = r4.cubic()
    ext = r4.extended()
    n0, ne = len(cu["ids"]), len(ext)
    m85 = r5.metabolome1379()
    Y390 = np.column_stack([r5.labels_any(t) for t in targets])
    Yall = np.vstack([Y390, np.column_stack([m85.loc[ext.line, r5.cubic_name(t)].to_numpy(np.float64) for t in targets])])
    oall = np.concatenate([cu["order"], ext.sample_no.to_numpy(dtype=np.float64)])
    T = cu["co"].T
    folds = [(np.asarray(p["train"]), np.asarray(p["test"])) for p in cu["parts"]["random"]]
    ext_idx = np.arange(n0, n0 + ne)
    nt_ = len(targets)
    oof_T = np.full((nt_, len(ALPHAS_T), n0), np.nan)
    oof_G4 = np.full((nt_, len(ALPHAS_G), n0), np.nan)
    oof_G5 = {h: np.full((nt_, len(ALPHAS_G), n0), np.nan) for h in H_GRID}
    yv_all = np.full((n0, nt_), np.nan)
    dK = np.diag(Kall)
    for kf, (tr, va) in enumerate(folds):
        Ytr_T = np.empty((len(tr), nt_))
        trg = np.concatenate([tr, ext_idx])
        Ytr_G = np.empty((len(trg), nt_))
        for j in range(nt_):
            a, b = _l1(Y390[:, j], cu["order"], tr, va)
            yv_all[va, j] = b[va]
            Ytr_T[:, j] = a[tr]
            ag, _ = _l1(Yall[:, j], oall, trg, va)
            Ytr_G[:, j] = ag[trg]
        _, Xtr, Xva = t_features(T[tr], T[va])
        k, c = cc.block_kernel(Xtr, Xva)
        for j, P in enumerate(ridge_multi(k, c, Ytr_T, ALPHAS_T)):
            oof_T[j][:, va] = P
        kk, cr, _ = cc.center_trace(Kall[np.ix_(trg, trg)], Kall[np.ix_(va, trg)])
        for j, P in enumerate(ridge_multi(kk, cr, Ytr_G, ALPHAS_G)):
            oof_G4[j][:, va] = P
        for h in H_GRID:
            ktr, kev, _ = rkhs(Kall[np.ix_(trg, trg)], Kall[np.ix_(va, trg)], dK[trg], dK[va], h)
            kk, cr, _ = cc.center_trace(ktr, kev)
            for j, P in enumerate(ridge_multi(kk, cr, Ytr_G, ALPHAS_G)):
                oof_G5[h][j][:, va] = P
        log(f"refit CV fold {kf} done")
    sel = []
    for j, t in enumerate(targets):
        yv = yv_all[:, j]
        mse = lambda P: np.nanmean((P - yv[None, :]) ** 2, axis=1)  # noqa: E731
        jT = int(np.argmin(mse(oof_T[j])))
        j4 = int(np.argmin(mse(oof_G4[j])))
        best5 = min(((float(mse(oof_G5[h][j])[jj]), h, jj) for h in H_GRID for jj in range(len(ALPHAS_G))),
                    key=lambda q: q[0])
        _, h5, j5 = best5
        Z = np.column_stack([oof_T[j][jT], oof_G4[j][j4], oof_G5[h5][j][j5]])
        zm, ym = Z.mean(0), yv.mean()
        w, _ = nnls(Z - zm, yv - ym)
        b0 = float(ym - zm @ w)
        cv = Z @ w + b0
        r2cv = float(1 - np.sum((yv - cv) ** 2) / np.sum((yv - yv.mean()) ** 2))
        sel.append(dict(target=t, alpha_T=ALPHAS_T[jT], alpha_G4=ALPHAS_G[j4], alpha_G5=ALPHAS_G[j5], h_G5=float(h5),
                        weights=w, intercept=b0, refit_cv_R2_single_level=r2cv))
    a390 = np.arange(n0)
    allidx = np.arange(n0 + ne)
    YT = np.column_stack([_l1(Y390[:, j], cu["order"], a390, a390)[0][a390] for j in range(nt_)])
    YG = np.column_stack([_l1(Yall[:, j], oall, allidx, allidx)[0][allidx] for j in range(nt_)])
    return sel, YT, YG


def refit_all(out_dir, targets=None, tech_flags=None, log=print):
    """Refit and write the deployment bundle. tech_flags: optional {cubic_name: dict} copied into model_meta.json."""
    targets = panel20() if targets is None else list(targets)
    os.makedirs(out_dir, exist_ok=True)
    cu = r4.cubic()
    ids_all, _ = r4.grm_all()
    gz = np.load(GENO_NPZ, allow_pickle=True)
    gidx = {g: i for i, g in enumerate(gz["ids"].astype(str))}
    G_all = gz["G"][[gidx[i] for i in ids_all]]
    gparams, Ztr, Kall = geno_standardiser(G_all)
    del G_all
    log("genotype kernel built")
    sel, YT, YG = refit_selection(targets, Kall, log=log)
    ft = cc.FeatureTransform("T").fit(cu["co"].T)
    Xs = ft.transform(cu["co"].T).astype(np.float32)
    np.savez_compressed(os.path.join(out_dir, "shared_T_training.npz"), X=Xs, keep=ft.keep, mean=ft.mean,
                        scale=ft.scale, gene_names=np.asarray(cu["co"].gene_names), ids=cu["ids"])
    np.savez_compressed(os.path.join(out_dir, "shared_G_params.npz"), keep=gparams["keep"], mu=gparams["mu"],
                        sd=gparams["sd"], m=gparams["m"], gower=gparams["gower"], ids_all=ids_all,
                        marker_names=gz["marker_names"].astype(str))
    # training-time fitted values of the deployed model for the 390 lines (stored-precision T features)
    X64 = Xs.astype(np.float64)
    kT, cT = cc.block_kernel(X64, X64)
    pT = ridge_multi(kT, cT, YT, per_col=[[s["alpha_T"]] for s in sel])
    n0 = len(cu["ids"])
    kk, cr, _ = cc.center_trace(Kall, Kall[:n0])
    p4 = ridge_multi(kk, cr, YG, per_col=[[s["alpha_G4"]] for s in sel])
    p5 = [None] * len(sel)
    dK = np.diag(Kall)
    for h in sorted({s["h_G5"] for s in sel}):
        cols = [j for j, s in enumerate(sel) if s["h_G5"] == h]
        ktr, kev, _ = rkhs(Kall, Kall[:n0], dK, dK[:n0], h)
        kk5, cr5, _ = cc.center_trace(ktr, kev)
        P = ridge_multi(kk5, cr5, YG[:, cols], per_col=[[sel[j]["alpha_G5"]] for j in cols])
        for jj, j in enumerate(cols):
            p5[j] = P[jj]
    summary = []
    for j, (t, s) in enumerate(zip(targets, sel)):
        nm = r5.file_name(t)
        d = os.path.join(out_dir, nm)
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, "model.npz"), yT=YT[:, j], yG=YG[:, j], weights=s["weights"],
                            intercept=s["intercept"], alpha_T=s["alpha_T"], alpha_G4=s["alpha_G4"],
                            alpha_G5=s["alpha_G5"], h_G5=s["h_G5"])
        comp = np.column_stack([pT[j][0], p4[j][0], p5[j][0]])
        fit = s["intercept"] + comp @ s["weights"]
        pd.DataFrame({"line": cu["ids"], "pred_T": comp[:, 0], "pred_G4": comp[:, 1], "pred_G5": comp[:, 2],
                      "pred_stack": fit}).to_csv(os.path.join(d, "fitted_a390.csv"), index=False)
        meta = dict(target=t, cubic_name=r5.cubic_name(t), components=COMPONENTS,
                    weights=[float(x) for x in s["weights"]], intercept=float(s["intercept"]),
                    alpha_T=float(s["alpha_T"]), alpha_G4=float(s["alpha_G4"]), alpha_G5=float(s["alpha_G5"]),
                    h_G5=float(s["h_G5"]), refit_cv_R2_single_level=float(s["refit_cv_R2_single_level"]),
                    technical_axis=(tech_flags or {}).get(r5.cubic_name(t)),
                    note="Accuracy to quote = nested-CV estimate (panel_GT) in the round-5 panel report; "
                         "refit_cv_R2_single_level reuses the folds used to choose hyperparameters and stacking "
                         "weights and is optimistic.")
        json.dump(meta, open(os.path.join(d, "model_meta.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        summary.append(meta)
    json.dump(dict(metabolites=[r5.file_name(t) for t in targets], components=COMPONENTS),
              open(os.path.join(out_dir, "bundle_index.json"), "w", encoding="utf-8"), indent=1)
    return summary


# ----------------------------------------------------------------------------- deployment
def load(out_dir, name):
    d = os.path.join(out_dir, name.replace(" ", "_"))
    m = dict(np.load(os.path.join(d, "model.npz"), allow_pickle=True))
    m["meta"] = json.load(open(os.path.join(d, "model_meta.json"), encoding="utf-8"))
    return m


_ZCACHE = {}


def _z_train(Gp):
    key = (int(Gp["m"]), float(Gp["gower"]))
    if key not in _ZCACHE:
        gz = np.load(GENO_NPZ, allow_pickle=True)
        gidx = {g: i for i, g in enumerate(gz["ids"].astype(str))}
        G_all = gz["G"][[gidx[i] for i in Gp["ids_all"].astype(str)]]
        Z = G_all[:, Gp["keep"]].astype(np.float64)
        Z = np.where(np.isfinite(Z), Z, Gp["mu"])
        _ZCACHE[key] = (Z - Gp["mu"]) / Gp["sd"]
    return _ZCACHE[key]


def predict_many(out_dir, T_new, G_new, names=None, return_components=False):
    """Stacked L1-scale predictions for every metabolite of the bundle (shared kernels, one eigendecomposition per
    kernel and label mask). Returns a DataFrame (n x metabolites) [and a dict of component matrices]."""
    idx = json.load(open(os.path.join(out_dir, "bundle_index.json"), encoding="utf-8"))
    names = idx["metabolites"] if names is None else [n.replace(" ", "_") for n in names]
    models = [load(out_dir, n) for n in names]
    Tp = dict(np.load(os.path.join(out_dir, "shared_T_training.npz"), allow_pickle=True))
    keep, mean, scale = Tp["keep"], Tp["mean"], Tp["scale"]
    z = np.asarray(T_new, dtype=np.float64)[:, keep]
    z = (np.where(np.isfinite(z), z, mean[keep]) - mean[keep]) / scale[keep]
    k, c = cc.block_kernel(Tp["X"].astype(np.float64), z)
    YT = np.column_stack([m["yT"] for m in models])
    pT = ridge_multi(k, c, YT, per_col=[[float(m["alpha_T"])] for m in models])
    Gp = {kk: (v.item() if np.ndim(v) == 0 else v) for kk, v in
          dict(np.load(os.path.join(out_dir, "shared_G_params.npz"), allow_pickle=True)).items()}
    Ztr = _z_train(Gp)
    Ktr = Ztr @ Ztr.T / Gp["m"] / Gp["gower"]
    Kx, knn = geno_cross(Gp, Ztr, np.asarray(G_new, dtype=np.float64))
    YG = np.column_stack([m["yG"] for m in models])
    kk, cr, _ = cc.center_trace(Ktr, Kx)
    p4 = ridge_multi(kk, cr, YG, per_col=[[float(m["alpha_G4"])] for m in models])
    p5 = [None] * len(models)
    for h in sorted({float(m["h_G5"]) for m in models}):
        cols = [j for j, m in enumerate(models) if float(m["h_G5"]) == h]
        ktr, kev, _ = rkhs(Ktr, Kx, np.diag(Ktr), knn, h)
        kk5, cr5, _ = cc.center_trace(ktr, kev)
        P = ridge_multi(kk5, cr5, YG[:, cols], per_col=[[float(models[j]["alpha_G5"])] for j in cols])
        for jj, j in enumerate(cols):
            p5[j] = P[jj]
    out, comps = {}, {}
    for j, (n, m) in enumerate(zip(names, models)):
        C = np.column_stack([pT[j][0], p4[j][0], p5[j][0]])
        out[n] = float(m["intercept"]) + C @ np.asarray(m["weights"], float)
        comps[n] = C
    df = pd.DataFrame(out)
    return (df, comps) if return_components else df
