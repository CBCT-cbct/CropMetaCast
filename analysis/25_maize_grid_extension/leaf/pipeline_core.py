"""Round-2 shared pipeline for the maize leaf sucrose G/T -> M evidence study.

Exact re-implementation of the project's `sucrose_full_kernel_v1` nested kernel-ridge
protocol (run_sucrose_kernels_v1.py), generalised so that round-2 experiments can supply
  * custom partitions (repeated splits),
  * a hook that modifies the QC'd/standardised T blocks inside each training partition
    (e.g. collection-order residualisation),
  * a custom label vector (e.g. fold-internally batch-corrected sucrose).

Everything that touches data is fitted on training rows only. The project's own modules are
imported read-only from the user's project folder; nothing is written there.

Protocol facts reproduced here (see configs/sucrose_full_kernel_v1.json):
  - G block: FeatureTransform('G') (MAF>=0.05, call rate>=0.9, 2p(1-p) scaling, mean imputation)
  - T block: FeatureTransform('T') (log1p TPM, TPM>0.1 in >=50% training rows, z-scored)
  - block kernel = X X' / mean_row_energy, then training-centred and trace-normalised
  - additive G+T kernel = (1-g) K_T + g K_G, g in config g_fractions
  - ridge alpha = n_train_rows * fraction (masked_ridge, unpenalised intercept)
  - selection = pooled inner (3-fold) MSE standardised by each inner-training nanstd(y);
    ties broken by (loss, eta, g, option order)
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

from paired653_data import Paired653Dataset, FittedGTPreprocessor  # noqa: E402
from sucrose_kernel_core_v1 import center_trace, masked_ridge  # noqa: E402
from sucrose_feature_universes_v1 import load_enzyme_names, build_universes  # noqa: E402

with open(os.path.join("/work/maize/leaf/inputs", "configs", "sucrose_full_kernel_v1.json"), encoding="utf-8") as _fh:
    CONFIG = json.load(_fh)
ALPHAS = [float(a) for a in CONFIG["ridge_alpha_per_training_sample"]]
LEGACY_ALPHAS = [float(a) for a in CONFIG["legacy_alpha_fractions"]]
G_FRACTIONS = [float(g) for g in CONFIG["g_fractions"]]
RANDOM_SEEDS_V1 = [int(s) for s in CONFIG["random_gene_seeds"]]
BINS = int(CONFIG["random_matching_bins"])

_CACHE: dict = {}


# --------------------------------------------------------------------------- data access
def get_data() -> Paired653Dataset:
    if "data" not in _CACHE:
        _CACHE["data"] = Paired653Dataset()
    return _CACHE["data"]


def ids653() -> np.ndarray:
    return np.asarray(get_data().ids, dtype=str)


def sucrose_labels() -> np.ndarray:
    """Line-mean log2 relative sucrose for all 653 rows (NaN = not measured; 642 finite)."""
    data = get_data()
    y, mask, names = data._labels_for(np.arange(len(data.ids)))
    y = np.asarray(y[:, list(names).index("Sucrose")], dtype=np.float64)
    y[~np.isfinite(y)] = np.nan
    return y


def enzyme_names() -> np.ndarray:
    if "enzyme" not in _CACHE:
        data = get_data()
        _CACHE["enzyme"] = load_enzyme_names(os.path.join(MZ, "data", "optimization_pathways", "features.npz"),
                                             data.gene_names)
    return _CACHE["enzyme"]


def load_C() -> pd.DataFrame:
    """16 measurement-context columns (12 MS batch dummies, MS run order(+^2), collection order(+^2))."""
    z = np.load(os.path.join(MZ, "data", "processed", "maize654_GTM.npz"), allow_pickle=False)
    df = pd.DataFrame(z["C"], index=z["ids"].astype(str), columns=z["covariate_names"].astype(str))
    return df.loc[ids653()]


def collection_order() -> np.ndarray:
    return load_C()["collection_order"].to_numpy(dtype=np.float64)


def frozen_partitions(scheme: str) -> list[dict]:
    """The project's frozen paired653 outer/inner partitions (absolute 653-row indices)."""
    data = get_data()
    out = []
    for k in range(5):
        tr, te, _ = data.partition(scheme, k)
        inner = []
        for i in range(3):
            a, b, _ = data.partition(scheme, k, i)
            a, b = np.asarray(a), np.asarray(b)
            assert set(a) | set(b) == set(np.asarray(tr)) and not (set(a) & set(b))
            inner.append((a, b))
        out.append(dict(outer=k, train=np.asarray(tr), test=np.asarray(te), inner=inner))
    return out


def make_partitions(seed: int, groups: np.ndarray | None = None, n_outer: int = 5, n_inner: int = 3) -> list[dict]:
    """New nested partitions. groups=None -> shuffled KFold; else shuffled, size-balanced group folds
    (both outer and inner are group-isolated)."""
    n = len(ids653())
    rng = np.random.default_rng(seed)

    def folds(rows, k):
        rows = np.asarray(rows)
        if groups is None:
            perm = rng.permutation(rows)
            return [np.sort(part) for part in np.array_split(perm, k)]
        g = groups[rows]
        uniq = rng.permutation(np.unique(g))
        sizes = {u: int((g == u).sum()) for u in uniq}
        order = sorted(uniq, key=lambda u: -sizes[u])  # largest first, random tie order
        load = np.zeros(k)
        assign = {}
        for u in order:
            j = int(np.argmin(load)); assign[u] = j; load[j] += sizes[u]
        return [np.sort(rows[np.isin(g, [u for u in uniq if assign[u] == j])]) for j in range(k)]

    out = []
    for k, test in enumerate(folds(np.arange(n), n_outer)):
        train = np.setdiff1d(np.arange(n), test)
        inner = []
        for val in folds(train, n_inner):
            inner.append((np.setdiff1d(train, val), val))
        out.append(dict(outer=k, train=train, test=test, inner=inner))
    return out


# --------------------------------------------------------------------------- kernels
def block_kernel(x_train: np.ndarray, x_eval: np.ndarray):
    energy = float(np.mean(np.sum(x_train * x_train, axis=1)))
    k, c, _ = center_trace((x_train @ x_train.T) / energy, (x_eval @ x_train.T) / energy)
    return k, c


@dataclass
class KernelRequest:
    """What blocks a context needs.

    t_universes : names among {'full','enzyme'} plus 'random_<seed>' for any integer seed.
    need_G      : build the full-SNP G block.
    t_hook      : optional f(t_train, t_eval, train_idx, eval_idx) -> (t_train, t_eval) applied to the
                  QC'd, standardised T matrix (all kept genes) before universes are sliced.
    extra       : optional f(train_idx, eval_idx) -> dict name -> (K_train, K_cross) of additional blocks
                  (must already be centred/trace-scaled, e.g. via block_kernel).
    """
    t_universes: tuple = ("full", "enzyme")
    need_G: bool = True
    t_hook: object = None
    extra: object = None


def build_blocks(train: np.ndarray, evaluation: np.ndarray, req: KernelRequest) -> dict:
    data = get_data()
    pre = FittedGTPreprocessor().fit(data.G[train], data.T[train], data.ids[train],
                                     data.marker_names, data.gene_names)
    blocks = {}
    if req.need_G:
        gs = pre.transforms["G"]
        blocks["G"] = block_kernel(gs.transform(data.G[train]), gs.transform(data.G[evaluation]))
    if req.t_universes:
        ts = pre.transforms["T"]
        seeds = sorted({int(u.split("_", 1)[1]) for u in req.t_universes if u.startswith("random_")})
        universes, _ = build_universes(data.gene_names, ts.keep, ts.mean, ts.scale, enzyme_names(),
                                       seeds=tuple(seeds) if seeds else (RANDOM_SEEDS_V1[0],), bins=BINS)
        t, v = ts.transform(data.T[train]), ts.transform(data.T[evaluation])
        if req.t_hook is not None:
            t, v = req.t_hook(t, v, np.asarray(train), np.asarray(evaluation))
        for u in req.t_universes:
            cols = universes[u]
            blocks["T:" + u] = block_kernel(t[:, cols], v[:, cols])
        del t, v
    if req.extra is not None:
        blocks.update(req.extra(np.asarray(train), np.asarray(evaluation)))
    return blocks


# --------------------------------------------------------------------------- candidate kernels & policies
def T_kernel(universe: str) -> dict:
    return {"name": f"T:{universe}", "weights": {f"T:{universe}": 1.0}, "g": 0.0}


def G_kernel() -> dict:
    return {"name": "G", "weights": {"G": 1.0}, "g": 1.0}


def GT_kernel(universe: str, g: float) -> dict:
    return {"name": f"GT:{universe}:{g}", "weights": {f"T:{universe}": 1.0 - g, "G": g}, "g": float(g)}


def standard_policies(universes=("full", "enzyme"), with_G=True, with_GT=("full", "enzyme"),
                      random_seeds=()) -> dict:
    """policy -> dict(kernels=[...], alphas=[...]) mirroring the frozen v1 policy definitions."""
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
        pol[f"{u}_GT"] = dict(kernels=[GT_kernel(u, g) for g in G_FRACTIONS], alphas=ALPHAS)
    return pol


def _combine(blocks: dict, weights: dict):
    k = sum(w * blocks[b][0] for b, w in weights.items())
    c = sum(w * blocks[b][1] for b, w in weights.items())
    return k, c


def _nanstd_scale(y):
    s = float(np.nanstd(y))
    return 1.0 if s < 1e-8 else s


# --------------------------------------------------------------------------- nested CV
@dataclass
class NestedResult:
    predictions: dict            # policy -> 653-vector (NaN outside covered rows)
    selections: pd.DataFrame     # one row per (outer, policy)
    inner_loss: dict = field(default_factory=dict)  # (outer, policy) -> array over options
    eval_labels: np.ndarray | None = None  # outer-test labels actually used for scoring (653-vector)


def nested_cv(partitions: list[dict], y: np.ndarray, policies: dict, req: KernelRequest,
              y_eval: np.ndarray | None = None, progress=None, label_fn=None) -> NestedResult:
    """Run the frozen selection rule for every policy on the given partitions.

    y        : 653 label vector used for training and inner validation (NaN = missing).
    y_eval   : optional different label vector for inner validation loss (default y).
    label_fn : optional f(train_idx, eval_idx) -> (y_train_653, y_eval_653) giving partition-specific
               labels fitted on the training rows only (e.g. fold-internal batch correction). When given,
               it overrides y / y_eval inside every inner and outer partition; the outer-test labels it
               returns are stored in NestedResult.eval_labels for scoring.
    """
    y = np.asarray(y, dtype=np.float64)
    y_val = y if y_eval is None else np.asarray(y_eval, dtype=np.float64)
    n = len(y)
    eval_labels = np.full(n, np.nan)
    labels = label_fn if label_fn is not None else (lambda tr, va: (y, y_val))
    # distinct kernels across policies, preserving first-seen order
    kernels, kindex = [], {}
    for p in policies.values():
        for kd in p["kernels"]:
            if kd["name"] not in kindex:
                kindex[kd["name"]] = len(kernels); kernels.append(kd)
    all_alphas = sorted({a for p in policies.values() for a in p["alphas"]})
    preds = {pol: np.full(n, np.nan) for pol in policies}
    rows, losses = [], {}
    for part in partitions:
        loss = {kd["name"]: np.zeros(len(all_alphas)) for kd in kernels}
        count = 0
        for (tr, va) in part["inner"]:
            blocks = build_blocks(tr, va, req)
            ytr_full, yva_full = labels(tr, va)
            ytr = np.asarray(ytr_full, dtype=np.float64)[tr]
            scale = _nanstd_scale(ytr)
            truth = np.asarray(yva_full, dtype=np.float64)[va]; m = np.isfinite(truth)
            for kd in kernels:
                k, c = _combine(blocks, kd["weights"])
                p, _ = masked_ridge(k, c, ytr, all_alphas)
                loss[kd["name"]] += np.sum(((p[:, m] - truth[m]) / scale) ** 2, axis=1)
            count += int(m.sum())
            del blocks
            if progress: progress(part["outer"], "inner")
        chosen = {}
        for pol, spec in policies.items():
            cands = []
            for kd in spec["kernels"]:
                for a in spec["alphas"]:
                    cands.append((loss[kd["name"]][all_alphas.index(a)] / count, 0.0, kd["g"],
                                  len(cands), kd, a))
            best = min(cands, key=lambda t: t[:4])
            chosen[pol] = best
            losses[(part["outer"], pol)] = np.array([c[0] for c in cands])
        blocks = build_blocks(part["train"], part["test"], req)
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
        if progress: progress(part["outer"], "refit")
    return NestedResult(preds, pd.DataFrame(rows), losses, eval_labels)


# --------------------------------------------------------------------------- scoring & resampling
def r2(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    y, p = np.asarray(y)[m], np.asarray(p)[m]
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def clusters_table(path: str) -> pd.DataFrame:
    """Round-1 bootstrap clusters (sample_id, genetic_group, family_block, ward_cluster)."""
    t = pd.read_csv(path, dtype={"sample_id": str}).set_index("sample_id").loc[ids653()]
    return t


def make_weights(strata, clusters, B, rng, unit="cluster"):
    """Stratified bootstrap count weights (B x n); identical to round-1 evidence_core.make_weights."""
    n = len(strata)
    W = np.zeros((B, n), dtype=np.float64)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        if unit == "line":
            draws = rng.integers(0, len(idx), size=(B, len(idx)))
            rows = np.repeat(np.arange(B), len(idx))
            np.add.at(W, (rows, idx[draws.ravel()]), 1.0)
        else:
            cl = clusters[idx]
            ucl = np.unique(cl)
            members = [idx[cl == c] for c in ucl]
            draws = rng.integers(0, len(ucl), size=(B, len(ucl)))
            counts = np.zeros((B, len(ucl)))
            rows = np.repeat(np.arange(B), len(ucl))
            np.add.at(counts, (rows, draws.ravel()), 1.0)
            for j, mem in enumerate(members):
                W[:, mem] += counts[:, [j]]
    return W


def round1_weights(clusters_csv: str, finite_mask: np.ndarray, B: int = 10000, unit: str = "ward"):
    """Re-create the round-1 primary bootstrap weights over the finite-label rows.

    unit='ward'  : 50 Ward clusters nested in 5 genetic groups, rng seed 20261007 (round-1 primary)
    unit='family': relatedness family blocks, fresh rng seed 20261007 (round-1 sensitivity)
    """
    t = clusters_table(clusters_csv)
    strata = t["genetic_group"].to_numpy()[finite_mask]
    if unit == "ward":
        return make_weights(strata, t["ward_cluster"].to_numpy()[finite_mask], B, np.random.default_rng(20261007), "cluster")
    if unit == "family":
        return make_weights(strata, t["family_block"].to_numpy()[finite_mask], B, np.random.default_rng(20261007), "cluster")
    raise ValueError(unit)


def weighted_r2(W, y, P):
    """R2 for every bootstrap replicate (rows of W) and model (columns of P)."""
    wt = W.sum(1, keepdims=True)
    ybar = (W @ y)[:, None] / wt
    vy = (W @ (y ** 2))[:, None] / wt - ybar ** 2
    E2 = (y[:, None] - P) ** 2
    return 1 - ((W @ E2) / wt) / vy


def paired_contrast(y, pA, pB, W, folds=None):
    """Delta R2 (A - B) on finite rows, percentile 95% CI over bootstrap weights W (B x n_finite)."""
    m = np.isfinite(y)
    yv, a, b = y[m], pA[m], pB[m]
    R = weighted_r2(W, yv, np.column_stack([a, b]))
    d = R[:, 0] - R[:, 1]
    out = dict(R2_A=r2(yv, a), R2_B=r2(yv, b))
    out["delta"] = out["R2_A"] - out["R2_B"]
    out["ci_lo"], out["ci_hi"] = np.percentile(d, [2.5, 97.5])
    out["boot_prop_gt0"] = float((d > 0).mean())
    if folds is not None:
        f = np.asarray(folds)[m]; vy = np.var(yv)
        contrib = [((np.mean((yv[f == k] - b[f == k]) ** 2) - np.mean((yv[f == k] - a[f == k]) ** 2)) * np.mean(f == k) / vy)
                   for k in np.unique(f)]
        out["folds_with_delta_gt0"] = int(np.sum(np.array(contrib) > 0))
    return out


def fold_vector(partitions: list[dict]) -> np.ndarray:
    f = np.full(len(ids653()), -1)
    for p in partitions:
        f[p["test"]] = p["outer"]
    return f


# --------------------------------------------------------------------------- collection-order helpers
def order_basis(x_train: np.ndarray, x_eval: np.ndarray):
    """Truncated-power cubic spline basis (no intercept) with knots at TRAINING quantiles .2/.4/.6/.8.
    x is rescaled to [0,1] by the training range; evaluation x is clipped to that range."""
    x_train = np.asarray(x_train, dtype=np.float64); x_eval = np.asarray(x_eval, dtype=np.float64)
    lo, hi = float(x_train.min()), float(x_train.max())
    span = hi - lo if hi > lo else 1.0
    knots = (np.quantile(x_train, [0.2, 0.4, 0.6, 0.8]) - lo) / span

    def basis(x):
        u = (np.clip(x, lo, hi) - lo) / span
        return np.column_stack([u, u ** 2, u ** 3] + [np.clip(u - k, 0, None) ** 3 for k in knots])
    return basis(x_train), basis(x_eval)


def order_residual_hook(order: np.ndarray):
    """t_hook: OLS-residualise every QC'd T column on intercept + order spline, training rows only."""
    order = np.asarray(order, dtype=np.float64)

    def hook(t, v, tr, ev):
        btr, bev = order_basis(order[tr], order[ev])
        xtr = np.column_stack([np.ones(len(tr)), btr]); xev = np.column_stack([np.ones(len(ev)), bev])
        coef, *_ = np.linalg.lstsq(xtr, t, rcond=None)
        return t - xtr @ coef, v - xev @ coef
    return hook


def order_block_fn(order: np.ndarray, name: str = "O"):
    """extra-block builder: linear kernel of the training-standardised order spline basis."""
    order = np.asarray(order, dtype=np.float64)

    def extra(tr, ev):
        btr, bev = order_basis(order[tr], order[ev])
        mu, sd = btr.mean(0), btr.std(0); sd[sd < 1e-12] = 1.0
        return {name: block_kernel((btr - mu) / sd, (bev - mu) / sd)}
    return extra


def order_residual_labels(y: np.ndarray, order: np.ndarray):
    """label_fn: residualise y on intercept + order spline fitted on finite TRAINING labels."""
    y = np.asarray(y, dtype=np.float64); order = np.asarray(order, dtype=np.float64)

    def fn(tr, ev):
        btr, bev = order_basis(order[tr], order[ev])
        xtr = np.column_stack([np.ones(len(tr)), btr]); xev = np.column_stack([np.ones(len(ev)), bev])
        m = np.isfinite(y[tr])
        coef, *_ = np.linalg.lstsq(xtr[m], y[tr][m], rcond=None)
        out_tr = np.full(len(y), np.nan); out_ev = np.full(len(y), np.nan)
        out_tr[tr] = y[tr] - xtr @ coef
        out_ev[ev] = y[ev] - xev @ coef
        return out_tr, out_ev
    return fn


# --------------------------------------------------------------------------- MS batch helpers
BATCH_COLUMNS = [f"MS_batch_{i}" for i in range(1, 13)]


def batch_design() -> tuple[np.ndarray, list]:
    """653 x 13 design: MS batch dummies 2..12 (batch 1 = reference) + MS run order + run order^2."""
    C = load_C()
    names = BATCH_COLUMNS[1:] + ["MS_run_order", "MS_run_order_squared"]
    return C[names].to_numpy(dtype=np.float64), names


def _reml_gls(X, y, K):
    """GLS fixed effects under y = Xb + g + e, g ~ N(0, s2g K), with REML variance ratio. X includes intercept."""
    from scipy.optimize import minimize_scalar
    n, p = X.shape
    s, U = np.linalg.eigh(K); s = np.clip(s, 0, None)
    Xs, ys = U.T @ X, U.T @ y

    def fit(logd):
        w = 1.0 / (s + np.exp(logd))
        A = Xs.T @ (Xs * w[:, None]); b = np.linalg.lstsq(A, Xs.T @ (ys * w), rcond=None)[0]
        r = ys - Xs @ b
        sig = (r * w) @ r / (n - p)
        sign, logdet = np.linalg.slogdet(A)
        return 0.5 * ((n - p) * np.log(sig) - np.log(w).sum() + logdet), b

    grid = np.linspace(-8, 10, 181); vals = [fit(g)[0] for g in grid]; i = int(np.argmin(vals))
    opt = minimize_scalar(lambda g: fit(g)[0], bounds=(grid[max(i - 2, 0)], grid[min(i + 2, 180)]), method="bounded")
    logd = opt.x if opt.fun <= vals[i] else grid[i]
    return fit(logd)[1], float(1.0 / (1.0 + np.exp(logd)))


def batch_corrected_labels(y: np.ndarray, method: str = "gls", K: np.ndarray | None = None, report: list | None = None):
    """label_fn: remove MS batch + run-order effects estimated on finite TRAINING labels only.

    method 'gls' (primary): GRM random effect, REML variance ratio; 'ols' (sensitivity).
    Columns are standardised on training rows; a column constant within the training rows (absent batch)
    gets coefficient 0 (rows of that batch are then treated as the reference batch).
    """
    y = np.asarray(y, dtype=np.float64)
    X, names = batch_design()
    if method == "gls" and K is None:
        K = grm_full()

    def fn(tr, ev):
        m = tr[np.isfinite(y[tr])]
        mu, sd = X[tr].mean(0), X[tr].std(0)
        live = sd > 1e-12
        Z = np.zeros_like(X); Z[:, live] = (X[:, live] - mu[live]) / sd[live]
        D = np.column_stack([np.ones(len(m)), Z[m][:, live]])
        if method == "gls":
            b, h2 = _reml_gls(D, y[m], K[np.ix_(m, m)])
        else:
            b = np.linalg.lstsq(D, y[m], rcond=None)[0]; h2 = np.nan
        comp = Z[:, live] @ b[1:]
        comp = comp - comp[m].mean()
        out_tr = np.full(len(y), np.nan); out_ev = np.full(len(y), np.nan)
        out_tr[tr] = y[tr] - comp[tr]; out_ev[ev] = y[ev] - comp[ev]
        if report is not None:
            absent = [names[j] for j in np.flatnonzero(~live)]
            n_affected = int(np.sum(np.isfinite(y[ev]) & (X[ev][:, ~live].sum(1) > 0))) if absent else 0
            report.append(dict(n_train=len(tr), n_eval=len(ev), method=method, reml_h2=h2,
                               absent_columns=";".join(absent), eval_rows_in_absent_batches=n_affected))
        return out_tr, out_ev
    return fn


# --------------------------------------------------------------------------- genetics helpers (label-free GRM)
def grm_full() -> np.ndarray:
    """VanRaden GRM over all 653 lines (MAF>=0.05, call>=0.9; standardised; Gower-scaled). Label-free."""
    if "K" in _CACHE:
        return _CACHE["K"]
    G = get_data().G
    call = np.isfinite(G).mean(0)
    p = np.nanmean(G, 0) / 2
    keep = (call >= 0.9) & (np.minimum(p, 1 - p) >= 0.05)
    Z = G[:, keep].astype(np.float32)
    mu = np.nanmean(Z, 0); Z = np.where(np.isfinite(Z), Z, mu)
    Z = (Z - mu) / Z.std(0)
    K = (Z.astype(np.float64) @ Z.T.astype(np.float64)) / Z.shape[1]
    n = len(K); P = np.eye(n) - 1.0 / n
    K = K / (np.trace(P @ K @ P) / (n - 1))
    _CACHE["K"] = K
    return K


def reml_h2(y, K):
    """Single-trait REML (intercept only) on finite rows; returns (h2, lo, hi, n) with profile-likelihood CI."""
    from scipy.optimize import minimize_scalar
    m = np.isfinite(y); y = np.asarray(y)[m]; Kf = K[np.ix_(m, m)]
    nn = len(y); Pc = np.eye(nn) - 1.0 / nn
    Kf = Kf / (np.trace(Pc @ Kf @ Pc) / (nn - 1))
    s, U = np.linalg.eigh(Kf); s = np.clip(s, 0, None)
    ys = U.T @ y; xs = U.T @ np.ones(nn)

    def negll(logd):
        d = s + np.exp(logd); w = 1 / d
        b = (xs * w) @ ys / ((xs * w) @ xs); r = ys - xs * b
        sig = (r * w) @ r / (nn - 1)
        return 0.5 * ((nn - 1) * np.log(sig) + np.log(d).sum() + np.log((xs * w) @ xs))

    grid = np.linspace(-8, 10, 361); vals = np.array([negll(g) for g in grid])
    i = int(vals.argmin())
    opt = minimize_scalar(negll, bounds=(grid[max(i - 2, 0)], grid[min(i + 2, 360)]), method="bounded")
    best = min(opt.fun, vals.min()); ld = opt.x if opt.fun <= vals.min() else grid[i]
    h2 = 1 / (1 + np.exp(ld))
    hgrid = np.linspace(1e-4, 0.9999, 2000)
    nl = np.array([negll(np.log((1 - h) / h)) for h in hgrid])
    inside = hgrid[nl - best <= 1.92]
    return float(h2), float(inside.min()), float(inside.max()), int(nn)
