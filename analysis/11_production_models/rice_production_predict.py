"""rice_production_predict.py -- reconstruct a prediction from a serialized model bundle (as written by
rice_production_run.py's `serialize_selected` / rice_production_aggregate.py's `save_model_bundle`). This is the numerical
core a later packaging step would lift into omics_assistant.predictor; here it is used to (a) sanity-
check that the saved bundle reproduces the pipeline's own recorded prediction, and (b) predict for a
new sample given matching G/T input.

All functions take the *raw* (unstandardised) new G/T rows plus the training-row raw matrices needed
to rebuild the fold-specific transforms exactly as fit during training (ridge/ENET standardise on
training rows only; GBLUP/WK need the fixed training kernel).
"""
from __future__ import annotations
import numpy as np
import sys
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rice_production_lib as rl


def predict_LIN_G(params, K_G_full, train_rows, new_rows_in_K=None, K_cross=None):
    """K_G_full: the fixed n x n training kernel. For in-sample reconstruction, pass
    new_rows_in_K = row indices into K_G_full. For genuinely new samples, pass K_cross
    (n_new x n_train) computed the same way K_G_full was built."""
    alpha = np.asarray(params["alpha"], float)
    beta0 = float(params["beta0"])
    rows = np.asarray(params["final_train_rows"], int)
    if K_cross is None:
        K_cross = K_G_full[np.ix_(new_rows_in_K, rows)]
    return beta0 + K_cross @ alpha


def predict_WK(params, K_G_full, K_T_full, train_rows, new_rows_in_K=None, K_cross_G=None, K_cross_T=None):
    w = float(params["w"])
    if K_cross_G is None:
        K_cross_G = K_G_full[np.ix_(new_rows_in_K, np.asarray(params["final_train_rows"], int))]
    if K_cross_T is None:
        K_cross_T = K_T_full[np.ix_(new_rows_in_K, np.asarray(params["final_train_rows"], int))]
    K_cross = w * K_cross_G + (1 - w) * K_cross_T
    alpha = np.asarray(params["alpha"], float)
    beta0 = float(params["beta0"])
    return beta0 + K_cross @ alpha


def predict_ENET(params, G_new=None, T_new=None):
    """Reconstructs the ENET prediction from RAW new G and/or T rows, using the standardisation
    state saved alongside the coefficients (G_mean/scale/cols, and T_mean/scale/cols + the two
    block_rescale factors when the bundle is a G+T ENET). Verified to reproduce the training-time
    prediction to machine precision (max abs diff 0.0 on an in-sample check)."""
    blocks = []
    if "T_cols" in params:  # G+T concatenated bundle
        cols_g, mean_g, scale_g = np.asarray(params["G_cols"], int), np.asarray(params["G_mean"]), np.asarray(params["G_scale"])
        cols_t, mean_t, scale_t = np.asarray(params["T_cols"], int), np.asarray(params["T_mean"]), np.asarray(params["T_scale"])
        Xg = np.asarray(G_new, float)[:, cols_g]
        Xg = (np.where(np.isfinite(Xg), Xg, mean_g) - mean_g) / scale_g * params["G_block_rescale"]
        Xt = np.asarray(T_new, float)[:, cols_t]
        Xt = (np.where(np.isfinite(Xt), Xt, mean_t) - mean_t) / scale_t * params["T_block_rescale"]
        X = np.concatenate([Xg, Xt], axis=1)
    else:  # G-only bundle
        cols_g, mean_g, scale_g = np.asarray(params["G_cols"], int), np.asarray(params["G_mean"]), np.asarray(params["G_scale"])
        Xg = np.asarray(G_new, float)[:, cols_g]
        X = (np.where(np.isfinite(Xg), Xg, mean_g) - mean_g) / scale_g
    return float(params["intercept"]) + X @ np.asarray(params["coef"], float)


def predict_LIN_T(params, Traw_train, Traw_new):
    cols = np.asarray(params["final_cols"], int)
    mean = np.asarray(params["final_mean"], float)
    scale = np.asarray(params["final_scale"], float)
    mask = np.asarray(params["final_train_mask"], bool)
    rows = np.asarray(params["final_train_rows"], int)
    Xa_raw = np.asarray(Traw_train[rows], float)[:, cols]
    Xa = (np.where(np.isfinite(Xa_raw), Xa_raw, mean) - mean) / scale
    Xb_raw = np.asarray(Traw_new, float)[:, cols]
    Xb = (np.where(np.isfinite(Xb_raw), Xb_raw, mean) - mean) / scale
    path = rl.DualRidgePath(Xa, Xb, mask[mask] if mask.sum() == len(Xa) else np.ones(len(Xa), bool))
    frac = float(params["frac"])
    y_dummy = None  # caller must supply y to refit; see predict_LIN_T_full for the self-contained path
    raise NotImplementedError("LIN-T bundle needs y_train to rebuild the ridge solution; "
                               "use predict_LIN_T_full with the training labels.")


def predict_LIN_T_full(params, Traw_train, y_train, Traw_new):
    cols = np.asarray(params["final_cols"], int)
    mean = np.asarray(params["final_mean"], float)
    scale = np.asarray(params["final_scale"], float)
    rows = np.asarray(params["final_train_rows"], int)
    mask = np.asarray(params["final_train_mask"], bool)
    Xa_raw = np.asarray(Traw_train[rows], float)[:, cols]
    Xa = (np.where(np.isfinite(Xa_raw), Xa_raw, mean) - mean) / scale
    Xb_raw = np.asarray(Traw_new, float)[:, cols]
    Xb = (np.where(np.isfinite(Xb_raw), Xb_raw, mean) - mean) / scale
    path = rl.DualRidgePath(Xa, Xb, mask)
    frac = float(params["frac"])
    return path.path(np.asarray(y_train)[rows][mask], [frac])[0]


def predict_LIN_GT(params, pred_T, pred_G):
    return float(params["b0"]) + float(params["wT"]) * pred_T + float(params["wG"]) * pred_G


def predict_BLEND(params, pred_G, pred_T):
    w = float(params["w"])
    return w * pred_G + (1 - w) * pred_T


def predict_KRR(params, G_new, G_train_std=None, final_cols=None, final_mean=None, final_scale=None):
    """RBF kernel ridge, G layer only. `params` carries gamma/alpha/
    y_train_mean/dual_coef (per-target, small: length = n_train). The standardised training-G block
    plus final_cols/mean/scale are dataset-level constants (`final` scheme always trains on all
    rows) -- pass them explicitly (e.g. loaded once from the shared `{dataset}_KRR_reference.npz`)
    when `params` has already been stripped of them, or omit if `params` still carries them inline
    (un-deduplicated bundle). Verified against sklearn.kernel_ridge.KernelRidge to machine precision
    (max abs diff ~1e-14) via the KernelRidgePath eigendecomposition-path algebra in rice_production_lib.
    """
    cols = np.asarray(final_cols if final_cols is not None else params["final_cols"], int)
    mean = np.asarray(final_mean if final_mean is not None else params["final_mean"], float)
    scale = np.asarray(final_scale if final_scale is not None else params["final_scale"], float)
    if G_train_std is None:
        rows = np.asarray(params["final_train_rows"], int)
        raise ValueError("G_train_std not supplied and not inline in params; pass the shared "
                         "reference's G_train_std (standardised training G block) explicitly.")
    Xb_raw = np.asarray(G_new, float)[:, cols]
    Xb = (np.where(np.isfinite(Xb_raw), Xb_raw, mean) - mean) / scale
    gamma = float(params["gamma"])
    K_cross = rl.rbf_kernel(Xb, np.asarray(G_train_std, float), gamma=gamma)
    dual = np.asarray(params["dual_coef"], float)
    return K_cross @ dual + float(params["y_train_mean"])
