"""Numerically equivalent wrappers around immutable deployment kernels.

T is already aligned log1p(TPM); G is aligned 0/1/2 dosage. Public tools
permit only registered deployment modes. T-only fallback cards use the same
frozen T component; other partial components remain validation-only.
"""
from __future__ import annotations
import importlib.util
import hashlib
import os
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .config import MODELS_DIR
from .registry import get_card, load_bundle, _shared

LEAF_SHARED = MODELS_DIR / "models/maize/leaf_shared"
_CROSS_CACHE = {}


def _array_key(array):
    array = np.asarray(array)
    digest = hashlib.sha256()
    for start in range(0, len(array), 64):
        digest.update(np.ascontiguousarray(array[start:start+64]).view(np.uint8))
    return (array.shape, array.dtype.str, digest.hexdigest())


def kernel_predict_precomputed(model, kernels, G=None):
    loader = frozen_loader("kernel")
    cross, diagonal = kernels
    parameters = model["model"]
    components, names = loader.components_of(cross, diagonal, parameters, G)
    pred = float(parameters["stack_intercept"]) + components @ parameters["stack_weights"]
    warnings = []
    if "fe_lead_columns" in parameters and G is not None:
        lead = np.asarray(G, float)[:, np.asarray(parameters["fe_lead_columns"], int)]
        missing = ~np.isfinite(lead)
        if missing.any():
            names_lead = [str(x) for x in parameters.get("fe_lead_names", parameters["fe_lead_columns"])]
            absent = [n for n, m in zip(names_lead, missing.any(axis=0)) if m]
            warnings.append(f"Lead marker(s) {', '.join(absent)} of the fixed-effect component missing in "
                            f"{int(missing.any(axis=1).sum())} of {len(lead)} lines; the training mean dosage was used for them.")
    return dict(prediction=pred, components=components, mode="G", deployable=True,
                component_names=names, warnings=warnings)


@lru_cache(maxsize=2)
def frozen_loader(kind):
    """Deployed numerical kernels (leaf G+T stack or kernel G stack), imported from the package."""
    name = ".leaf_model" if kind == "leaf" else ".kernel_model"
    old = {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    try:
        module = importlib.import_module(name, __package__)
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return module


@lru_cache(maxsize=1)
def leaf_reference():
    """Store dosages as int8; exact 0/1/2 values and explicit missing code."""
    gp = _shared(str(LEAF_SHARED / "shared_G_params.npz"))
    with np.load(LEAF_SHARED / "shared_G_training.npz") as z:
        raw = z["G"]
    for start in range(0, len(raw), 64):
        block = raw[start:start+64]
        finite = block[np.isfinite(block)]
        if not np.isin(finite, [0, 1, 2]).all():
            raise ValueError("Fixed genotype training matrix contains non-0/1/2 dosage values.")
    G = np.where(np.isfinite(raw), raw, -9).astype(np.int8)
    del raw
    K = np.zeros((len(G), len(G)), float)
    for ii, Z in _training_blocks(G, gp):
        K += Z @ Z.T
    K = K / int(gp["m"]) / float(gp["gower"])
    return G, gp, K


def _training_blocks(G, gp):
    kept = np.flatnonzero(gp["keep"])
    for start in range(0, len(kept), 1024):
        jj = np.arange(start, min(start + 1024, len(kept)))
        ii = kept[jj]
        raw = G[:, ii].astype(float)
        raw[raw == -9] = np.nan
        Z = (np.where(np.isfinite(raw), raw, gp["mu"][jj]) - gp["mu"][jj]) / gp["sd"][jj]
        yield ii, Z


def leaf_cross(G_new):
    G, gp, K = leaf_reference()
    cross = np.zeros((len(G_new), len(G)), float)
    diag = np.zeros(len(G_new), float)
    kept_offset = 0
    for ii, Z in _training_blocks(G, gp):
        sl = slice(kept_offset, kept_offset + len(ii))
        raw = np.asarray(G_new[:, ii], dtype=float)
        N = (np.where(np.isfinite(raw), raw, gp["mu"][sl]) - gp["mu"][sl]) / gp["sd"][sl]
        cross += N @ Z.T
        diag += np.sum(N * N, axis=1)
        kept_offset += len(ii)
    scale = int(gp["m"])
    return K, cross / scale / float(gp["gower"]), diag / scale / float(gp["gower"])


def leaf_predict_precomputed(model, T=None, kernels=None, mode="G+T"):
    """Reuse frozen ridge and centering operations; chunked Gram sums bound RAM."""
    loader = frozen_loader("leaf")
    n = len(T) if T is not None else len(kernels[1])
    components = np.full((n, 3), np.nan)
    if T is not None:
        tp = model["T"]
        keep, mean, scale = tp["keep"], tp["mean"], tp["scale"]
        raw = np.asarray(T, float)[:, keep]
        z = (np.where(np.isfinite(raw), raw, mean[keep]) - mean[keep]) / scale[keep]
        k, c = loader.block_kernel(tp["X"].astype(float), z)
        components[:, 0] = loader.ridge_multi(k, c, model["yT"][:, None], per_col=[[float(model["alpha_T"])]])[0][0]
    if kernels is not None:
        K, Kx, diagonal = kernels
        k, c, _ = loader.center_trace(K, Kx)
        components[:, 1] = loader.ridge_multi(k, c, model["yG"][:, None], per_col=[[float(model["alpha_G4"])]])[0][0]
        kt, ke, _ = loader.rkhs(K, Kx, np.diag(K), diagonal, float(model["h_G5"]))
        k, c, _ = loader.center_trace(kt, ke)
        components[:, 2] = loader.ridge_multi(k, c, model["yG"][:, None], per_col=[[float(model["alpha_G5"])]])[0][0]
    if mode == "G+T":
        pred = float(model["intercept"]) + components @ np.asarray(model["weights"], float)
    elif mode == "T":
        pred = components[:, 0]
    else:
        # This partial stack is a check output, never a backup model.
        pred = components[:, 1:] @ np.asarray(model["weights"], float)[1:]
    return dict(prediction=pred, components=components,
                component_names=["ridge_full_T", "GE4_gblup_ext", "GE5_rkhs_ext"],
                mode=mode, deployable=mode == "G+T")


def predict_arrays(card_or_id, T=None, G=None, mode="G+T"):
    card = get_card(card_or_id) if isinstance(card_or_id, str) else card_or_id
    if mode not in ("G+T", "T", "G"):
        raise ValueError("Input mode must be G+T, T, or G.")
    if card.get("is_fallback") and mode != "T":
        raise ValueError("The transcriptome-only backup model can only use T mode.")
    model = load_bundle(card)
    with threadpool_limits(limits=1):
        if card["bundle_type"] in ("kernel", "kernel_fe"):
            if G is None or T is not None:
                raise ValueError("Grain model requires G genotype input.")
            array = np.asarray(G)
            if array.ndim != 2 or array.shape[1] != len(model["shared"]["marker_names"]):
                raise ValueError("G must provide all 90256 markers in model order.")
            valid = array[np.isfinite(array)]
            if len(valid) and (valid.min() < 0 or valid.max() > 2):
                raise ValueError("G must be 0/1/2 dosage or missing values.")
            key = (_array_key(array), model["model"]["train_rows"].tobytes())
            if _CROSS_CACHE.get("kernel_key") != key:
                _CROSS_CACHE["kernel"] = frozen_loader("kernel").cross_kernel(array, model["shared"], model["model"]["train_rows"])
                _CROSS_CACHE["kernel_key"] = key
            return kernel_predict_precomputed(model, _CROSS_CACHE["kernel"], array)
        if mode in ("G+T", "T") and (T is None or np.ndim(T) != 2 or T.shape[1] != len(model["T"]["gene_names"])):
            raise ValueError("T must provide all 39756 transcripts in model order.")
        if mode in ("G+T", "G") and (G is None or np.ndim(G) != 2 or G.shape[1] != len(model["Gp"]["marker_names"])):
            raise ValueError("G must provide all 90256 markers in model order.")
        if T is not None and G is not None and len(T) != len(G):
            raise ValueError("T and G have inconsistent sample counts.")
        if G is not None:
            valid = np.asarray(G)[np.isfinite(G)]
            if len(valid) and (valid.min() < 0 or valid.max() > 2):
                raise ValueError("G must be 0/1/2 dosage or missing values.")
        kernels = None
        if mode in ("G+T", "G"):
            key = _array_key(G)
            if _CROSS_CACHE.get("leaf_key") != key:
                _CROSS_CACHE["leaf"] = leaf_cross(G)
                _CROSS_CACHE["leaf_key"] = key
            kernels = _CROSS_CACHE["leaf"]
        result = leaf_predict_precomputed(model, T if mode in ("G+T", "T") else None, kernels, mode)
        result["deployable"] = mode == "G+T" or (mode == "T" and card.get("is_fallback", False))
        return result
