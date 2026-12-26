"""Cohort-generic version of the round-2 kernel-ridge protocol (pipeline_core.py) for the CUBIC
external-validation study.

The model, preprocessing and selection rule are those of the project's frozen
`sucrose_full_kernel_v1` protocol (re-implemented in round-2 pipeline_core.py):
  * G block: FeatureTransform('G') (call >= 0.9, MAF >= 0.05, mean imputation, allele-frequency scaling)
  * T block: FeatureTransform('T') (log1p TPM, TPM > 0.1 in >= 50% training rows, z-scored)
  * block kernel = X X' / mean training row energy, training-centred and trace-normalised
  * additive kernels (1-g) K_a + g K_b over CONFIG g_fractions
  * ridge alpha = n_train * fraction (masked_ridge, unpenalised intercept)
  * selection = pooled inner 3-fold MSE standardised by inner-training nanstd(y)
Only the data source is generalised (a Cohort object instead of the 653-line package).
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MZ = r"/work/maize/leaf/out"
if MZ not in sys.path:
    sys.path.insert(0, MZ)
from paired653_data import FeatureTransform  # noqa: E402
from sucrose_kernel_core_v1 import center_trace, masked_ridge  # noqa: E402
from sucrose_feature_universes_v1 import build_universes  # noqa: E402

with open(os.path.join("/work/maize/leaf/inputs", "configs", "sucrose_full_kernel_v1.json"), encoding="utf-8") as _fh:
    CONFIG = json.load(_fh)
ALPHAS = [float(a) for a in CONFIG["ridge_alpha_per_training_sample"]]
LEGACY_ALPHAS = [float(a) for a in CONFIG["legacy_alpha_fractions"]]
G_FRACTIONS = [float(g) for g in CONFIG["g_fractions"]]
RANDOM_SEEDS_V1 = [int(s) for s in CONFIG["random_gene_seeds"]]
BINS = int(CONFIG["random_matching_bins"])


@dataclass
class Cohort:
    ids: np.ndarray
    G: np.ndarray | None = None          # n x markers, 0/1/2 or NaN
    T: np.ndarray | None = None          # n x genes, log1p TPM
    marker_names: np.ndarray | None = None
    gene_names: np.ndarray | None = None
    enzyme: np.ndarray | None = None     # enzyme transcript names (subset of gene_names)


def block_kernel(x_train, x_eval):
    energy = float(np.mean(np.sum(x_train * x_train, axis=1)))
    k, c, _ = center_trace((x_train @ x_train.T) / energy, (x_eval @ x_train.T) / energy)
    return k, c


@dataclass
class KernelRequest:
    t_universes: tuple = ("full", "enzyme")
    need_G: bool = True
    t_hook: object = None
    extra: object = None


def build_blocks(co: Cohort, train, evaluation, req: KernelRequest) -> dict:
    train, evaluation = np.asarray(train), np.asarray(evaluation)
    blocks = {}
    if req.need_G:
        gs = FeatureTransform("G").fit(co.G[train])
        blocks["G"] = block_kernel(gs.transform(co.G[train]), gs.transform(co.G[evaluation]))
    if req.t_universes:
        ts = FeatureTransform("T").fit(co.T[train])
        seeds = sorted({int(u.split("_", 1)[1]) for u in req.t_universes if u.startswith("random_")})
        if tuple(req.t_universes) != ("full",):
            raise ValueError("Only the requested full T universe is staged")
        universes = {"full": np.arange(np.count_nonzero(ts.keep))}
        t, v = ts.transform(co.T[train]), ts.transform(co.T[evaluation])
        if req.t_hook is not None:
            t, v = req.t_hook(t, v, train, evaluation)
        for u in req.t_universes:
            cols = universes[u]
            blocks["T:" + u] = block_kernel(t[:, cols], v[:, cols])
        del t, v
    if req.extra is not None:
        blocks.update(req.extra(train, evaluation))
    return blocks


def kernel(name, weights, g):
    return {"name": name, "weights": weights, "g": float(g)}


def T_kernel(u):
    return kernel(f"T:{u}", {f"T:{u}": 1.0}, 0.0)


def G_kernel():
    return kernel("G", {"G": 1.0}, 1.0)


def mix_kernels(a, b, tag):
    """(1-g) K_a + g K_b over the frozen g_fractions (g is the weight of block b)."""
    return [kernel(f"{tag}:{g}", {a: 1.0 - g, b: g}, g) for g in G_FRACTIONS]


def standard_policies(universes=("full", "enzyme"), with_G=True, with_GT=("full", "enzyme"), random_seeds=()):
    pol = {}
    if "full" in universes:
        pol["legacy_full_T"] = dict(kernels=[T_kernel("full")], alphas=LEGACY_ALPHAS)
    for u in universes:
        pol[f"{u}_T"] = dict(kernels=[T_kernel(u)], alphas=ALPHAS)
    for s in random_seeds:
        pol[f"random_{s}_T"] = dict(kernels=[T_kernel(f"random_{s}")], alphas=ALPHAS)
    if with_G:
        pol["full_G"] = dict(kernels=[G_kernel()], alphas=ALPHAS)
    for u in with_GT:
        pol[f"{u}_GT"] = dict(kernels=mix_kernels(f"T:{u}", "G", f"GT:{u}"), alphas=ALPHAS)
    return pol


def _combine(blocks, weights):
    k = sum(w * blocks[b][0] for b, w in weights.items())
    c = sum(w * blocks[b][1] for b, w in weights.items())
    return k, c


def _nanstd_scale(y):
    s = float(np.nanstd(y))
    return 1.0 if s < 1e-8 else s


@dataclass
class NestedResult:
    predictions: dict
    selections: pd.DataFrame
    inner_loss: dict = field(default_factory=dict)
    eval_labels: np.ndarray | None = None


def nested_cv(co: Cohort, partitions, y, policies, req: KernelRequest, label_fn=None, progress=None):
    """Same selection rule as pipeline_core.nested_cv, for an arbitrary cohort."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    eval_labels = np.full(n, np.nan)
    labels = label_fn if label_fn is not None else (lambda tr, va: (y, y))
    kernels, kindex = [], {}
    for p in policies.values():
        for kd in p["kernels"]:
            if kd["name"] not in kindex:
                kindex[kd["name"]] = len(kernels)
                kernels.append(kd)
    all_alphas = sorted({a for p in policies.values() for a in p["alphas"]})
    preds = {pol: np.full(n, np.nan) for pol in policies}
    rows, losses = [], {}
    for part in partitions:
        loss = {kd["name"]: np.zeros(len(all_alphas)) for kd in kernels}
        count = 0
        for (tr, va) in part["inner"]:
            blocks = build_blocks(co, tr, va, req)
            ytr_full, yva_full = labels(tr, va)
            ytr = np.asarray(ytr_full, dtype=np.float64)[tr]
            scale = _nanstd_scale(ytr)
            truth = np.asarray(yva_full, dtype=np.float64)[va]
            m = np.isfinite(truth)
            for kd in kernels:
                k, c = _combine(blocks, kd["weights"])
                p, _ = masked_ridge(k, c, ytr, all_alphas)
                loss[kd["name"]] += np.sum(((p[:, m] - truth[m]) / scale) ** 2, axis=1)
            count += int(m.sum())
            del blocks
        chosen = {}
        for pol, spec in policies.items():
            cands = []
            for kd in spec["kernels"]:
                for a in spec["alphas"]:
                    cands.append((loss[kd["name"]][all_alphas.index(a)] / count, 0.0, kd["g"], len(cands), kd, a))
            best = min(cands, key=lambda t: t[:4])
            chosen[pol] = best
            losses[(part["outer"], pol)] = np.array([c[0] for c in cands])
        blocks = build_blocks(co, part["train"], part["test"], req)
        ytr_full, yte_full = labels(part["train"], part["test"])
        ytr = np.asarray(ytr_full, dtype=np.float64)[part["train"]]
        eval_labels[part["test"]] = np.asarray(yte_full, dtype=np.float64)[part["test"]]
        cache = {}
        for pol, best in chosen.items():
            kd, a = best[4], best[5]
            if kd["name"] not in cache:
                k, c = _combine(blocks, kd["weights"])
                cache[kd["name"]] = masked_ridge(k, c, ytr, all_alphas)[0]
            preds[pol][part["test"]] = cache[kd["name"]][all_alphas.index(a)]
            rows.append(dict(outer=part["outer"], policy=pol, kernel=kd["name"], g=kd["g"], alpha_fraction=a,
                             inner_loss=best[0], inner_finite_labels=count))
        del blocks
        if progress:
            progress(part["outer"])
    return NestedResult(preds, pd.DataFrame(rows), losses, eval_labels)


# ----------------------------------------------------------------------------- partitions & structure
def make_partitions(n, seed, groups=None, n_outer=5, n_inner=3):
    """Shuffled KFold (groups=None) or size-balanced group folds; identical logic to pipeline_core."""
    rng = np.random.default_rng(seed)

    def folds(rows, k):
        rows = np.asarray(rows)
        if groups is None:
            perm = rng.permutation(rows)
            return [np.sort(part) for part in np.array_split(perm, k)]
        g = groups[rows]
        uniq = rng.permutation(np.unique(g))
        sizes = {u: int((g == u).sum()) for u in uniq}
        order = sorted(uniq, key=lambda u: -sizes[u])
        load = np.zeros(k)
        assign = {}
        for u in order:
            j = int(np.argmin(load))
            assign[u] = j
            load[j] += sizes[u]
        return [np.sort(rows[np.isin(g, [u for u in uniq if assign[u] == j])]) for j in range(k)]

    out = []
    for k, test in enumerate(folds(np.arange(n), n_outer)):
        train = np.setdiff1d(np.arange(n), test)
        inner = [(np.setdiff1d(train, val), val) for val in folds(train, n_inner)]
        out.append(dict(outer=k, train=train, test=test, inner=inner))
    return out


def grm(G):
    """VanRaden GRM (call >= 0.9, MAF >= 0.05, standardised markers, Gower-scaled). Label-free."""
    call = np.isfinite(G).mean(0)
    p = np.nanmean(G, 0) / 2
    keep = (call >= 0.9) & (np.minimum(p, 1 - p) >= 0.05)
    Z = G[:, keep].astype(np.float64)
    mu = np.nanmean(Z, 0)
    Z = np.where(np.isfinite(Z), Z, mu)
    sd = Z.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (Z - mu) / sd
    K = Z @ Z.T / Z.shape[1]
    n = len(K)
    P = np.eye(n) - 1.0 / n
    return K / (np.trace(P @ K @ P) / (n - 1))


def ward_clusters(K, n_pcs=10, ks=(25, 50)):
    """Ward clustering on the top PCs of a GRM; returns {k: labels} for each requested cut."""
    from scipy.cluster.hierarchy import fcluster, linkage
    s, U = np.linalg.eigh(K)
    idx = np.argsort(s)[::-1][:n_pcs]
    pcs = U[:, idx] * np.sqrt(np.clip(s[idx], 0, None))
    Z = linkage(pcs, method="ward")
    return {k: fcluster(Z, k, criterion="maxclust") for k in ks}, pcs


def fold_vector(partitions, n):
    f = np.full(n, -1)
    for p in partitions:
        f[p["test"]] = p["outer"]
    return f


# ----------------------------------------------------------------------------- order helpers (as round 2)
def order_basis(x_train, x_eval):
    x_train = np.asarray(x_train, dtype=np.float64)
    x_eval = np.asarray(x_eval, dtype=np.float64)
    lo, hi = float(x_train.min()), float(x_train.max())
    span = hi - lo if hi > lo else 1.0
    knots = (np.quantile(x_train, [0.2, 0.4, 0.6, 0.8]) - lo) / span

    def basis(x):
        u = (np.clip(x, lo, hi) - lo) / span
        return np.column_stack([u, u ** 2, u ** 3] + [np.clip(u - k, 0, None) ** 3 for k in knots])
    return basis(x_train), basis(x_eval)


def order_block_fn(order, name="O"):
    order = np.asarray(order, dtype=np.float64)

    def extra(tr, ev):
        btr, bev = order_basis(order[tr], order[ev])
        mu, sd = btr.mean(0), btr.std(0)
        sd[sd < 1e-12] = 1.0
        return {name: block_kernel((btr - mu) / sd, (bev - mu) / sd)}
    return extra


def order_residual_labels(y, order):
    y = np.asarray(y, dtype=np.float64)
    order = np.asarray(order, dtype=np.float64)

    def fn(tr, ev):
        btr, bev = order_basis(order[tr], order[ev])
        xtr = np.column_stack([np.ones(len(tr)), btr])
        xev = np.column_stack([np.ones(len(ev)), bev])
        m = np.isfinite(y[tr])
        coef, *_ = np.linalg.lstsq(xtr[m], y[tr][m], rcond=None)
        out_tr = np.full(len(y), np.nan)
        out_ev = np.full(len(y), np.nan)
        out_tr[tr] = y[tr] - xtr @ coef
        out_ev[ev] = y[ev] - xev @ coef
        return out_tr, out_ev
    return fn


def scalar_block_fn(score, name="F"):
    """extra-block builder for a 1-D score (e.g. frozen-model prediction), training-standardised."""
    score = np.asarray(score, dtype=np.float64)

    def extra(tr, ev):
        mu, sd = score[tr].mean(), score[tr].std()
        sd = sd if sd > 1e-12 else 1.0
        return {name: block_kernel(((score[tr] - mu) / sd)[:, None], ((score[ev] - mu) / sd)[:, None])}
    return extra


# ----------------------------------------------------------------------------- frozen model
def frozen_fit_apply(co_train: Cohort, y, T_ext, universe, alphas, sel_partitions, scaling="train"):
    """Select alpha by pooled standardised MSE over sel_partitions (outer folds of the training cohort),
    refit on all training rows, and predict external samples.

    scaling='train'  : external T standardised with the training-cohort mean/SD (pure frozen model)
    scaling='cohort' : external T standardised with its own mean/SD (label-free re-centring)
    """
    y = np.asarray(y, dtype=np.float64)
    loss, count = np.zeros(len(alphas)), 0
    for part in sel_partitions:
        tr, te = np.asarray(part["train"]), np.asarray(part["test"])
        ts = FeatureTransform("T").fit(co_train.T[tr])
        uni, _ = build_universes(co_train.gene_names, ts.keep, ts.mean, ts.scale, co_train.enzyme,
                                 seeds=(RANDOM_SEEDS_V1[0],), bins=BINS)
        cols = uni[universe]
        k, c = block_kernel(ts.transform(co_train.T[tr])[:, cols], ts.transform(co_train.T[te])[:, cols])
        p, _ = masked_ridge(k, c, y[tr], alphas)
        truth = y[te]
        m = np.isfinite(truth)
        loss += np.sum(((p[:, m] - truth[m]) / _nanstd_scale(y[tr])) ** 2, axis=1)
        count += int(m.sum())
    a = alphas[int(np.argmin(loss))]
    ts = FeatureTransform("T").fit(co_train.T)
    uni, _ = build_universes(co_train.gene_names, ts.keep, ts.mean, ts.scale, co_train.enzyme,
                             seeds=(RANDOM_SEEDS_V1[0],), bins=BINS)
    cols = uni[universe]
    x_tr = ts.transform(co_train.T)[:, cols]
    if scaling == "train":
        x_ev = ts.transform(T_ext)[:, cols]
    elif scaling == "cohort":
        kept = np.asarray(T_ext, dtype=np.float64)[:, np.asarray(ts.keep)]
        mu, sd = kept.mean(0), kept.std(0)
        sd[sd < 1e-12] = 1.0
        x_ev = ((kept - mu) / sd)[:, cols]
    else:
        raise ValueError(scaling)
    k, c = block_kernel(x_tr, x_ev)
    p, _ = masked_ridge(k, c, y, [a])
    return np.asarray(p[0], dtype=np.float64), a, loss / count, int(len(cols))


# ----------------------------------------------------------------------------- scoring
def r2(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    y, p = np.asarray(y)[m], np.asarray(p)[m]
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def make_weights(clusters, B, seed):
    """Cluster-bootstrap count weights (B x n), unstratified."""
    rng = np.random.default_rng(seed)
    ucl = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in ucl]
    draws = rng.integers(0, len(ucl), size=(B, len(ucl)))
    counts = np.zeros((B, len(ucl)))
    np.add.at(counts, (np.repeat(np.arange(B), len(ucl)), draws.ravel()), 1.0)
    W = np.zeros((B, len(clusters)))
    for j, mem in enumerate(members):
        W[:, mem] += counts[:, [j]]
    return W


def weighted_r2(W, y, P):
    wt = W.sum(1, keepdims=True)
    ybar = (W @ y)[:, None] / wt
    vy = (W @ (y ** 2))[:, None] / wt - ybar ** 2
    return 1 - ((W @ ((y[:, None] - P) ** 2)) / wt) / vy


def weighted_corr(W, y, P):
    """Weighted Pearson correlation of y with each column of P for every bootstrap replicate."""
    wt = W.sum(1, keepdims=True)
    my = (W @ y)[:, None] / wt
    mp = (W @ P) / wt
    cov = (W @ (y[:, None] * P)) / wt - my * mp
    vy = (W @ (y ** 2))[:, None] / wt - my ** 2
    vp = (W @ (P ** 2)) / wt - mp ** 2
    return cov / np.sqrt(vy * vp)
