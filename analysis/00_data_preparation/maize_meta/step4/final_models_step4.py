"""step4 deployable models: reduced G+T stack (ridge_full_T + GE4 GBLUP + GE5 RKHS, NNLS weights).

Refit on all data (T: 390 CUBIC lines; G: 1,379 genotyped GC-MS lines). Hyperparameters chosen by 5-fold CV over the
390 analysis lines (the fixed random-scheme folds; extra genotyped lines always in training), with the same kernel
pipelines and selection rules as the nested-CV evaluation. Predictions are on the L1 scale (log2 relative peak area,
sample-number trend removed) of the CUBIC GC-MS data.

Usage inside the maize-ml env:
    import final_models_step4 as fm
    fm.refit_all(out_dir)                         # writes <out_dir>/<metabolite>/model.npz + shared files
    m = fm.load(out_dir, "Fructose")
    yhat = fm.predict(m, T_new, G_new)            # T_new: n x 39,756 log1p TPM (transcript order of the training
                                                  # data); G_new: n x 90,256 markers (0/1/2, marker order of
                                                  # cubic_grid20kb.npz)
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, r"data/cubic/meta/step4")
import leaf_tuning_common as r4  # noqa: E402

cc, r3c = r4.cc, r4.r3c
GENO_NPZ = r"data/cubic/geno/cubic_grid20kb.npz"
H_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
ALPHAS_T = list(cc.ALPHAS)
ALPHAS_G = list(r4.FINE_ALPHAS)


# ----------------------------------------------------------------------------- kernels
def t_features(T_train, T_new):
    ft = cc.FeatureTransform("T").fit(T_train)
    return ft, ft.transform(T_train), ft.transform(T_new)


def geno_standardiser(G_all):
    """Exactly cc.grm's marker filter/standardisation over the training genotypes; returns params + Z."""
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


def krr_fit_predict(Ktr, Kev, y, alpha):
    k, c, _ = cc.center_trace(Ktr, Kev)
    return cc.masked_ridge(k, c, y, [alpha])[0][0]


def rkhs(Ktr, Kev, tgain_kernel_diag_tr, tgain_kernel_diag_ev, h, med=None):
    dtr = np.maximum(tgain_kernel_diag_tr[:, None] + tgain_kernel_diag_tr[None, :] - 2 * Ktr, 0.0)
    dtr = (dtr + dtr.T) / 2
    np.fill_diagonal(dtr, 0.0)
    dev = np.maximum(tgain_kernel_diag_ev[:, None] + tgain_kernel_diag_tr[None, :] - 2 * Kev, 0.0)
    if med is None:
        med = float(np.median(dtr[np.triu_indices(len(dtr), 1)]))
    return np.exp(-h * dtr / med), np.exp(-h * dev / med), med


# ----------------------------------------------------------------------------- refit
def _l1(y, order, tr, ev):
    a, b = cc.order_residual_labels(y, order)(tr, ev)
    return a, b


def refit_target(target, Kall, G_all_ids):
    cu = r4.cubic()
    ext = r4.extended()
    n0, ne = len(cu["ids"]), len(ext)
    y390 = r4.labels(target)
    yall = np.concatenate([y390, ext[r4.CUBIC_NAME[target]].to_numpy(dtype=np.float64)])
    oall = np.concatenate([cu["order"], ext.sample_no.to_numpy(dtype=np.float64)])
    T = cu["co"].T
    folds = [(np.asarray(p["train"]), np.asarray(p["test"])) for p in cu["parts"]["random"]]
    ext_idx = np.arange(n0, n0 + ne)
    # ---- 5-fold CV over the 390 lines: OOF predictions for every candidate hyperparameter
    oof_T = np.full((len(ALPHAS_T), n0), np.nan)
    oof_G4 = np.full((len(ALPHAS_G), n0), np.nan)
    oof_G5 = {h: np.full((len(ALPHAS_G), n0), np.nan) for h in H_GRID}
    yv_all = np.full(n0, np.nan)
    dK = np.diag(Kall)
    for tr, va in folds:
        ytr_full, yva_full = _l1(y390, cu["order"], tr, va)
        yv_all[va] = yva_full[va]
        _, Xtr, Xva = t_features(T[tr], T[va])
        k, c = cc.block_kernel(Xtr, Xva)
        oof_T[:, va] = cc.masked_ridge(k, c, ytr_full[tr], ALPHAS_T)[0]
        trg = np.concatenate([tr, ext_idx])
        a, _ = _l1(yall, oall, trg, va)
        kk, cr, _ = cc.center_trace(Kall[np.ix_(trg, trg)], Kall[np.ix_(va, trg)])
        oof_G4[:, va] = cc.masked_ridge(kk, cr, a[trg], ALPHAS_G)[0]
        for h in H_GRID:
            ktr, kev, _ = rkhs(Kall[np.ix_(trg, trg)], Kall[np.ix_(va, trg)], dK[trg], dK[va], h)
            kk, cr, _ = cc.center_trace(ktr, kev)
            oof_G5[h][:, va] = cc.masked_ridge(kk, cr, a[trg], ALPHAS_G)[0]
    sdy = np.nanstd(yv_all)
    mse = lambda P: np.nanmean((P - yv_all[None, :]) ** 2, axis=1)
    jT = int(np.argmin(mse(oof_T)))
    j4 = int(np.argmin(mse(oof_G4)))
    best5 = min(((float(mse(oof_G5[h])[j]), h, j) for h in H_GRID for j in range(len(ALPHAS_G))), key=lambda t: t[0])
    _, h5, j5 = best5
    Z = np.column_stack([oof_T[jT], oof_G4[j4], oof_G5[h5][j5]])
    zm, ym = Z.mean(0), yv_all.mean()
    w, _ = nnls(Z - zm, yv_all - ym)
    b0 = float(ym - zm @ w)
    # ---- full-data labels and training sets
    a390 = np.arange(n0)
    yT_full, _ = _l1(y390, cu["order"], a390, a390)
    allidx = np.arange(n0 + ne)
    yG_full, _ = _l1(yall, oall, allidx, allidx)
    return dict(target=target, alpha_T=ALPHAS_T[jT], alpha_G4=ALPHAS_G[j4], alpha_G5=ALPHAS_G[j5], h_G5=h5,
                weights=w, intercept=b0, yT=yT_full[a390], yG=yG_full[allidx],
                cv_oof=Z @ w + b0, cv_y=yv_all, cv_components=Z, cv_sd=sdy)


def refit_all(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cu = r4.cubic()
    ids_all, _ = r4.grm_all()
    gz = np.load(GENO_NPZ, allow_pickle=True)
    gidx = {g: i for i, g in enumerate(gz["ids"].astype(str))}
    G_all = gz["G"][[gidx[i] for i in ids_all]]
    gparams, Ztr, Kall = geno_standardiser(G_all)
    ft = cc.FeatureTransform("T").fit(cu["co"].T)
    Xtr = ft.transform(cu["co"].T).astype(np.float32)
    np.savez_compressed(os.path.join(out_dir, "shared_T_training.npz"), X=Xtr, keep=ft.keep, mean=ft.mean, scale=ft.scale,
                        gene_names=np.asarray(cu["co"].gene_names), ids=cu["ids"])
    np.savez_compressed(os.path.join(out_dir, "shared_G_params.npz"), keep=gparams["keep"], mu=gparams["mu"], sd=gparams["sd"],
                        m=gparams["m"], gower=gparams["gower"], ids_all=ids_all, marker_names=gz["marker_names"].astype(str))
    summary = []
    for t in r4.PRIMARY + r4.SECONDARY:
        res = refit_target(t, Kall, ids_all)
        d = os.path.join(out_dir, r4.CUBIC_NAME[t].replace(" ", "_"))
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, "model.npz"), yT=res["yT"], yG=res["yG"], weights=res["weights"],
                            intercept=res["intercept"], alpha_T=res["alpha_T"], alpha_G4=res["alpha_G4"],
                            alpha_G5=res["alpha_G5"], h_G5=res["h_G5"])
        r2cv = float(1 - np.sum((res["cv_y"] - res["cv_oof"]) ** 2) / np.sum((res["cv_y"] - res["cv_y"].mean()) ** 2))
        meta = dict(target=t, cubic_name=r4.CUBIC_NAME[t], components=["ridge_full_T", "GE4_gblup_ext", "GE5_rkhs_ext"],
                    weights=[float(x) for x in res["weights"]], intercept=res["intercept"], alpha_T=res["alpha_T"],
                    alpha_G4=res["alpha_G4"], alpha_G5=res["alpha_G5"], h_G5=res["h_G5"],
                    refit_cv_R2_single_level=r2cv,
                    note="Accuracy to quote = nested-CV estimate in the step4 report; refit_cv_R2_single_level reuses the "
                         "folds used to choose hyperparameters and stacking weights and is optimistic.")
        json.dump(meta, open(os.path.join(d, "model_meta.json"), "w", encoding="utf-8"), indent=1)
        summary.append(meta)
    return summary


# ----------------------------------------------------------------------------- deployment
def load(out_dir, cubic_name):
    d = os.path.join(out_dir, cubic_name.replace(" ", "_"))
    m = dict(np.load(os.path.join(d, "model.npz"), allow_pickle=True))
    m["meta"] = json.load(open(os.path.join(d, "model_meta.json"), encoding="utf-8"))
    m["T"] = dict(np.load(os.path.join(out_dir, "shared_T_training.npz"), allow_pickle=True))
    m["Gp"] = dict(np.load(os.path.join(out_dir, "shared_G_params.npz"), allow_pickle=True))
    return m


_ZCACHE = {}


def _z_train(Gp):
    key = int(Gp["m"])
    if key not in _ZCACHE:
        gz = np.load(GENO_NPZ, allow_pickle=True)
        gidx = {g: i for i, g in enumerate(gz["ids"].astype(str))}
        G_all = gz["G"][[gidx[i] for i in Gp["ids_all"].astype(str)]]
        Z = G_all[:, Gp["keep"]].astype(np.float64)
        Z = np.where(np.isfinite(Z), Z, Gp["mu"])
        _ZCACHE[key] = (Z - Gp["mu"]) / Gp["sd"]
    return _ZCACHE[key]


def predict(m, T_new, G_new):
    """T_new: n x 39,756 log1p TPM; G_new: n x 90,256 markers. Returns the stacked L1-scale prediction (and components)."""
    Tp = m["T"]
    keep, mean, scale = Tp["keep"], Tp["mean"], Tp["scale"]
    z = np.asarray(T_new, dtype=np.float64)[:, keep]
    z = (np.where(np.isfinite(z), z, mean[keep]) - mean[keep]) / scale[keep]
    k, c = cc.block_kernel(Tp["X"].astype(np.float64), z)
    pT = cc.masked_ridge(k, c, m["yT"], [float(m["alpha_T"])])[0][0]
    Gp = {kk: (v.item() if np.ndim(v) == 0 else v) for kk, v in m["Gp"].items()}
    Ztr = _z_train(Gp)
    Ktr = Ztr @ Ztr.T / Gp["m"] / Gp["gower"]
    Kx, knn = geno_cross(Gp, Ztr, np.asarray(G_new, dtype=np.float64))
    p4 = krr_fit_predict(Ktr, Kx, m["yG"], float(m["alpha_G4"]))
    ktr, kev, _ = rkhs(Ktr, Kx, np.diag(Ktr), knn, float(m["h_G5"]))
    p5 = krr_fit_predict(ktr, kev, m["yG"], float(m["alpha_G5"]))
    P = np.column_stack([pT, p4, p5])
    return float(m["intercept"]) + P @ np.asarray(m["weights"], float), P
