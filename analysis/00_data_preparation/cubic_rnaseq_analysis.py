"""CUBIC external validation: approach A (locked WiDiv models) vs approach B (within-CUBIC retraining).

Implements protocol_cubic.json. Functions are imported by the driver cells; nothing here touches
labels until run_all() is called with the analysis label vector.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import cubic_core as cc

B_BOOT = 10000
SEED = 20261008
RANDOM_SET_SEEDS = list(range(20261101, 20261301))


# ----------------------------------------------------------------------------- data assembly
def assemble_T(root, gene_names):
    qd = os.path.join(root, "quant")
    lines, tpm, cnt, meta = [], [], [], []
    gn = np.asarray(gene_names)
    for ln in sorted(os.listdir(qd)):
        dj = os.path.join(qd, ln, "DONE.json")
        if not os.path.exists(dj):
            continue
        ab = pd.read_csv(os.path.join(qd, ln, "abundance.tsv"), sep="\t", index_col=0).reindex(gn)
        if ab.tpm.isna().any():
            raise ValueError(f"{ln}: transcripts missing from abundance.tsv")
        lines.append(ln)
        tpm.append(ab.tpm.to_numpy())
        cnt.append(ab.est_counts.to_numpy())
        meta.append(json.load(open(dj)))
    return np.array(lines), np.vstack(tpm), np.vstack(cnt), pd.DataFrame(meta)


def qc_pass(meta: pd.DataFrame, n_pairs=5_500_000, min_aligned=40.0):
    return (meta.p_pseudoaligned >= min_aligned) & (meta.n_processed >= n_pairs)


# ----------------------------------------------------------------------------- approach A
def frozen_scores(T_log1p, frozen_dir, gene_names):
    """Apply exported fixed models. Returns {(model, scaling): score vector}."""
    gn = pd.Index(np.asarray(gene_names))
    out = {}
    for model in ("enzyme_T", "full_T", "legacy_full_T"):
        w = pd.read_csv(os.path.join(frozen_dir, f"frozen_{model}_weights.csv"))
        meta = json.load(open(os.path.join(frozen_dir, "frozen_models_meta.json")))[model]
        X = T_log1p[:, gn.get_indexer(w.transcript)]
        z_train = (X - w.train_mean_log1pTPM.to_numpy()) / w.train_scale.to_numpy()
        out[(model, "train")] = meta["intercept"] + z_train @ w.weight_per_SD.to_numpy()
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-12] = 1.0
        out[(model, "cohort")] = meta["intercept"] + ((X - mu) / sd) @ w.weight_per_SD.to_numpy()
    return out


def recalibrated_oof(f, y, partitions):
    """Out-of-fold linear recalibration y ~ a + b f fitted on each outer training set."""
    p = np.full(len(y), np.nan)
    for part in partitions:
        tr, te = part["train"], part["test"]
        m = np.isfinite(y[tr])
        b, a = np.polyfit(f[tr][m], y[tr][m], 1)
        p[te] = a + b * f[te]
    return p


def adjusted_labels_all(y, order):
    """Order-adjusted labels fitted on all analysis lines (label-only; for fixed evaluation)."""
    b, _ = cc.order_basis(order, order)
    X = np.column_stack([np.ones(len(y)), b])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ coef


# ----------------------------------------------------------------------------- metrics
def point_metrics(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    return dict(r=float(np.corrcoef(y[m], p[m])[0, 1]), rho=float(stats.spearmanr(y[m], p[m])[0]),
                R2=cc.r2(y[m], p[m]), n=int(m.sum()))


def boot_table(y, preds: dict, W, ref=None):
    """Point estimates and percentile CIs of r, rho (rank-transformed Pearson) and R2 for each prediction,
    plus paired deltas against `ref` (a key of preds)."""
    keys = list(preds)
    P = np.column_stack([preds[k] for k in keys])
    ry = stats.rankdata(y)
    Pr = np.column_stack([stats.rankdata(P[:, j]) for j in range(P.shape[1])])
    Rb = cc.weighted_corr(W, y, P)
    RHOb = cc.weighted_corr(W, ry, Pr)
    R2b = cc.weighted_r2(W, y, P)
    rows = []
    for j, k in enumerate(keys):
        pm = point_metrics(y, P[:, j])
        row = dict(prediction=k, **pm)
        for nm, Bm in (("r", Rb), ("rho", RHOb), ("R2", R2b)):
            row[f"{nm}_lo"], row[f"{nm}_hi"] = np.percentile(Bm[:, j], [2.5, 97.5])
        if ref is not None and k != ref:
            i = keys.index(ref)
            for nm, Bm in (("r", Rb), ("rho", RHOb), ("R2", R2b)):
                d = Bm[:, j] - Bm[:, i]
                row[f"d{nm}_vs_{ref}"] = row[nm] - point_metrics(y, P[:, i])[nm]
                row[f"d{nm}_lo"], row[f"d{nm}_hi"] = np.percentile(d, [2.5, 97.5])
                row[f"d{nm}_boot_gt0"] = float((d > 0).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def verdict(lo, hi):
    if lo > 0:
        return "first better"
    if hi < 0:
        return "second better"
    return "no detectable difference"


# ----------------------------------------------------------------------------- approach B runs
def run_within(co, y, order, partitions, frozen_enzyme_train, random_seeds=RANDOM_SET_SEEDS, log=print):
    """All prespecified within-CUBIC nested-CV runs for one partition scheme.
    Returns dict name -> NestedResult."""
    out = {}
    pol = cc.standard_policies()
    out["main_raw"] = cc.nested_cv(co, partitions, y, pol, cc.KernelRequest())
    log("main_raw done")
    out["main_adj"] = cc.nested_cv(co, partitions, y, pol, cc.KernelRequest(),
                                   label_fn=cc.order_residual_labels(y, order))
    log("main_adj done")
    out["order_only"] = cc.nested_cv(co, partitions, y,
                                     {"order_only": dict(kernels=[cc.kernel("O", {"O": 1.0}, 0.0)], alphas=cc.ALPHAS)},
                                     cc.KernelRequest(t_universes=(), need_G=False, extra=cc.order_block_fn(order)))
    log("order_only done")
    stack_pol = {"frozen_F_only": dict(kernels=[cc.kernel("F", {"F": 1.0}, 1.0)], alphas=cc.ALPHAS),
                 "enzyme_TF": dict(kernels=cc.mix_kernels("T:enzyme", "F", "TF"), alphas=cc.ALPHAS)}
    out["stacked"] = cc.nested_cv(co, partitions, y, stack_pol,
                                  cc.KernelRequest(t_universes=("enzyme",), need_G=False,
                                                   extra=cc.scalar_block_fn(frozen_enzyme_train)))
    log("stacked done")
    if random_seeds:
        rpol = {f"random_{s}_T": dict(kernels=[cc.T_kernel(f"random_{s}")], alphas=cc.ALPHAS) for s in random_seeds}
        out["random_sets"] = cc.nested_cv(co, partitions, y, rpol,
                                          cc.KernelRequest(t_universes=tuple(f"random_{s}" for s in random_seeds),
                                                           need_G=False))
        log("random_sets done")
    return out
