"""Training pipeline of cropmetacast.train: the per-metabolite final-model procedure of the article
(Methods, "Per-metabolite final models"; Supplementary Methods 3 and 8) applied to a new population.

Steps: marker QC -> relationship matrix (all genotyped lines, label-free) -> per-metabolite REML h2, N,
M_e, E_D, A1 on the training lines -> nested cross-validation (inner 5-fold selection among the
candidate models; outer random 5-fold x repeats and one relatedness-based 5-fold split) -> r and R2 ->
90% CV+ interval half-width -> predictive-ability label (random-split R2 <= 0: none) -> refit on all
training lines after rerunning the inner selection -> predictions, intervals and per-line reliability
for the lines without metabolite values.

The model algebra is analysis/11_production_models/rice_production_lib.py, imported unchanged as
cropmetacast.train._production; the per-target worker mirrors rice_production_run.fit_chunk.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from . import _production as rl
from . import expectation as E
from . import reliability as R

BASE_SEED = 20261133
DEFAULT_GRID = "v1.3b"
CANDIDATE_ORDER = ("LIN-G", "LIN-T", "LIN-GT", "WK", "BLEND", "ENET", "KRR")
G_ONLY = ("LIN-G", "ENET", "KRR")
T_NEEDED = {"LIN-T", "LIN-GT", "WK", "BLEND"}
FAMILY_LAYERS = {"LIN-G": ["G"], "LIN-T": ["T"], "LIN-GT": ["G", "T"], "WK": ["G", "T"], "BLEND": ["G", "T"],
                 "KRR": ["G"]}
FAMILY_LABEL = {"LIN-G": "Genomic linear model (GBLUP)", "LIN-T": "Transcriptome ridge regression",
                "LIN-GT": "Genome + transcriptome linear stacking", "WK": "Genome-transcriptome weighted kernel GBLUP",
                "BLEND": "Convex blend of the best genomic and transcriptome models", "ENET": "Elastic net",
                "KRR": "Genomic RBF kernel ridge regression"}
MISSING_MAX = 0.20


def scheme_code(scheme):
    fixed = {"random0": 1, "random1": 2, "genetic": 3, "final": 4}
    if scheme in fixed:
        return fixed[scheme]
    return 10 + int(scheme.replace("random", ""))


def default_candidates(has_T):
    return CANDIDATE_ORDER if has_T else G_ONLY


# ------------------------------------------------------------------------------------------ folds
def make_outer_folds(train_pos, K_tp, n_folds=5, n_repeats=2, seed=BASE_SEED, n_clusters=25):
    """Random folds (seed + repeat, rice_production_lib.random_folds) and relatedness-based folds (Ward
    clustering on the top 10 principal components of K, whole clusters to folds, largest first;
    rice_production_lib.ward_kinship_folds). Indices are positions in the training population."""
    n = len(train_pos)
    out = {}
    for rep in range(n_repeats):
        out[f"random{rep}"] = rl.random_folds(n, k=n_folds, seed=seed + rep)
    gen, clusters = rl.ward_kinship_folds(K_tp, n, k=n_folds, n_pcs=10, n_clusters=n_clusters, seed=seed)
    out["genetic"] = gen
    return out, clusters


def folds_from_record(record):
    """Folds in the format of the production <dataset>_folds.json (random_folds: repeats x folds x
    [train, test]; genetic_folds: folds x [train, test]); positions in the training population."""
    out = {}
    for rep, folds in enumerate(record["random_folds"]):
        out[f"random{rep}"] = [(np.asarray(a, int), np.asarray(b, int)) for a, b in folds]
    out["genetic"] = [(np.asarray(a, int), np.asarray(b, int)) for a, b in record["genetic_folds"]]
    return out


# ------------------------------------------------------------------------------------------ one target, one fold
def fit_candidates(y, levels, K_G, K_T, T_raw, G_raw, plan, cache, candidates):
    """rice_production_lib.fit_all_candidates_multi for the primary grid, restricted to `candidates`
    (LIN-G is always fitted: it is the fallback and carries the per-line reliability)."""
    nm = plan.primary
    outer_train, outer_test = levels[-1]
    cand = set(candidates)
    res = {}
    rG = rl.gblup_fit_multi(K_G, y, levels, plan, outer_cache=cache, kernel_tag="G")[nm]
    res["LIN-G"] = rG
    if K_T is not None and T_raw is not None:
        if cand & {"LIN-T", "LIN-GT", "BLEND"}:
            rT = rl.ridge_fit_multi(T_raw, y, levels, plan, outer_cache=cache)[nm]
            res["LIN-T"] = rT
            if "LIN-GT" in cand:
                res["LIN-GT"] = rl.stack_fit(rG, rT, y, outer_train)
        if "WK" in cand:
            res["WK"] = rl.wk_fit_multi(K_G, K_T, y, levels, plan, outer_cache=cache)[nm]
        if "BLEND" in cand:
            res["BLEND"] = rl.blend_fit(rG, res["LIN-T"], y, outer_train)
        if "ENET" in cand and G_raw is not None:
            res["ENET"] = rl.enet_fit_multi(rl.make_feature_of_gt(G_raw, T_raw), y, levels, plan, outer_cache=cache)[nm]
    elif "ENET" in cand and G_raw is not None:
        res["ENET"] = rl.enet_fit_multi(rl.make_feature_of_single(G_raw), y, levels, plan, outer_cache=cache)[nm]
    if "KRR" in cand and G_raw is not None:
        res["KRR"] = rl.krr_fit_multi(G_raw, y, levels, plan, outer_cache=cache)[nm]
    valid = {k: res[k] for k in CANDIDATE_ORDER if k in res and k in cand
             and np.isfinite(res[k].get("inner_mse", np.nan))}
    best = "LIN-G" if not valid else min(valid, key=lambda k: valid[k]["inner_mse"])
    return res, best


def _num(x):
    return float(x) if x is not None and np.isfinite(x) else None


def grid_ends(selected, hyperparameters, grid):
    """Hyperparameters of the selected final model that lie at an end of the grid searched (grid configuration
    `grid`, used as given: the grid is not extended automatically). Returns a list such as
    ["KRR alpha at the lower end of the grid"]; empty when every value lies inside the grid. The weights w of WK and
    BLEND (0 to 1) are bounded by definition and are not reported."""
    C = rl.GRID_CONFIGS[grid]
    out = []

    def check(label, value, values, log=True):
        if value is None or not np.isfinite(value):
            return
        v = np.log10(value) if log else float(value)
        vals = np.log10(np.asarray(values, float)) if log else np.asarray(values, float)
        if abs(v - vals.min()) <= 1e-9:
            out.append(f"{label} at the lower end of the grid")
        elif abs(v - vals.max()) <= 1e-9:
            out.append(f"{label} at the upper end of the grid")

    hp = hyperparameters or {}
    delta_grid = 10.0 ** np.asarray(C["reml_log_delta"], float)
    if selected in ("LIN-G", "WK"):
        check(f"{selected} REML delta", (hp.get(selected) or {}).get("delta"), delta_grid)
    if selected in ("LIN-GT", "BLEND"):
        check("GBLUP component REML delta", (hp.get("LIN-G") or {}).get("delta"), delta_grid)
        check("ridge component fraction", (hp.get("LIN-T") or {}).get("frac"), C["ridge_frac"])
    if selected == "LIN-T":
        check("ridge fraction", (hp.get("LIN-T") or {}).get("frac"), C["ridge_frac"])
    if selected == "KRR":
        k = hp.get("KRR") or {}
        check("KRR gamma multiplier", k.get("gamma_mult"), C["krr_gamma_mult"])
        check("KRR alpha", k.get("alpha"), C["krr_alpha"])
    if selected == "ENET":
        idx = (hp.get("ENET") or {}).get("alpha_index")
        if idx is not None:
            n = int(C["enet_n_alpha"]) + int(C["enet_extra_low"])
            if int(idx) == n - 1:
                out.append("ENET alpha at the lower end of the grid")
            elif int(idx) == 0:
                out.append("ENET alpha at the upper end of the grid (all coefficients zero)")
    return out


def serialize(name, res, all_res, G_raw, T_raw, outer_train):
    """Parameters of the selected final model (enough to recompute its predictions, see bundle.py)."""
    def gblup(r):
        f = r["final_fit"]
        return dict(delta=float(f["delta"]), beta0=float(f["beta0"]), alpha=np.asarray(f["alpha"], float),
                    final_train_rows=np.asarray(r["final_train_rows"], np.int64))

    def ridge(r, y_train):
        return dict(frac=float(r["frac"]), final_train_rows=np.asarray(r["final_train_rows"], np.int64),
                    y_train=np.asarray(y_train, float))

    out = dict(family=name)
    if name == "LIN-G":
        out.update(gblup(res))
    elif name == "WK":
        out.update(gblup(res), w=float(res["w"]))
    elif name == "LIN-T":
        out.update(ridge(res, all_res["_y"][outer_train]))
    elif name in ("LIN-GT", "BLEND"):
        out["component_G"] = gblup(all_res["LIN-G"])
        out["component_T"] = ridge(all_res["LIN-T"], all_res["_y"][outer_train])
        if name == "LIN-GT":
            out.update(wT=float(res["wT"]), wG=float(res["wG"]), b0=float(res["b0"]))
        else:
            out.update(w=float(res["w"]))
    elif name == "ENET":
        m = res["final_model"]
        out.update(alpha=float(res["alpha"]), l1_ratio=float(res["l1_ratio"]), coef=np.asarray(m.coef_, float),
                   intercept=float(m.intercept_))
    elif name == "KRR":
        out.update(gamma_mult=float(res["gamma_mult"]), alpha=float(res["alpha"]), gamma=float(res["gamma"]),
                   y_train_mean=float(res["y_train_mean"]), dual_coef=np.asarray(res["dual_coef"], float),
                   final_train_rows=np.asarray(res["final_train_rows"], np.int64))
    return out


def fit_chunk(chunk, scheme, fold_idx, train, test, Y, K_G, K_T, T_raw, G_raw, grid, candidates):
    """Every target of one chunk for one outer fold (rice_production_run.fit_chunk). Inner folds: seed
    [20261133, 3, scheme code, target index, outer fold index]."""
    from threadpoolctl import threadpool_limits
    plan = rl.GridPlan((grid,))
    cache = {}
    rows = []
    with threadpool_limits(limits=1):
        for ti in chunk:
            y = Y[:, ti]
            seed = [BASE_SEED, 3, int(scheme_code(scheme)), int(ti), int(fold_idx)]
            levels = rl.build_levels(train, test, inner_seed=seed)
            res, best = fit_candidates(y, levels, K_G, K_T, T_raw, G_raw, plan, cache, candidates)
            rec = dict(target=int(ti), scheme=scheme, fold=int(fold_idx), selected=best,
                       inner_mse={k: _num(v.get("inner_mse")) for k, v in res.items()},
                       hyperparameters={k: rl.candidate_hyperparameters(k, v) for k, v in res.items()},
                       pred=np.asarray(res[best]["pred"], float))
            if scheme == "final":
                res["_y"] = y
                rec["params"] = serialize(best, res[best], res, G_raw, T_raw, train)
                rec["lin_g"] = dict(delta=float(res["LIN-G"]["final_fit"]["delta"]),
                                    rows=np.asarray(res["LIN-G"]["final_train_rows"], np.int64))
                if "WK" in res:
                    rec["wk"] = dict(w=float(res["WK"]["w"]), delta=float(res["WK"]["final_fit"]["delta"]),
                                     rows=np.asarray(res["WK"]["final_train_rows"], np.int64))
            rows.append(rec)
    return rows


# ------------------------------------------------------------------------------------------ accuracy, intervals
def accuracy(y, oof):
    return dict(r=rl.pearson_r(y, oof), R2=rl.r2_score(y, oof))


def interval_rank(pred_by_rep, y, folds_by_rep, level=0.9):
    """CV+ half-width: finite-sample order statistic of rank ceil((n + 1) level) of the pooled absolute
    outer residuals of the random repeats; coverage: each outer fold with the half-width computed
    from the other folds (canola_production_lib.cv_plus_calibrate)."""
    res, labels = [], []
    for rep, (pred, folds) in enumerate(zip(pred_by_rep, folds_by_rep)):
        for fi, (_, te) in enumerate(folds):
            m = np.isfinite(y[te]) & np.isfinite(pred[te])
            res.append(np.abs(y[te][m] - pred[te][m]))
            labels.append(np.full(int(m.sum()), rep * 100 + fi))
    res, labels = np.concatenate(res), np.concatenate(labels)
    if len(res) < 10:
        return None

    def q(v):
        rank = min(len(v), math.ceil((len(v) + 1) * level))
        return float(np.partition(v, rank - 1)[rank - 1])
    covered = np.zeros(len(res), bool)
    for f in np.unique(labels):
        t = labels == f
        covered[t] = res[t] <= q(res[~t])
    return dict(level=level, q90=q(res), coverage=float(covered.mean()), n=int(len(res)),
                source="pooled outer out-of-fold absolute residuals of the random repeats",
                method="CV_plus_finite_sample_rank", coverage_method="each outer fold excluded from its own quantile")


def interval_interpolated(pred_by_rep, y, rng, level=0.9, n_splits=200, calib_frac=0.8):
    """Rice final models (rice_production_aggregate.cv_plus_intervals): interpolated quantile of the pooled
    absolute residuals; coverage = mean over n_splits random calibration/check splits. `rng` is shared
    across metabolites in metabolite order, as in the release."""
    pooled = []
    for pred in pred_by_rep:
        m = np.isfinite(y) & np.isfinite(pred)
        pooled.append(np.abs(y[m] - pred[m]))
    pooled = np.concatenate(pooled) if pooled else np.array([])
    if len(pooled) < 10:
        return None
    n = len(pooled)
    n_calib = max(5, int(round(calib_frac * n)))
    covered = []
    for _ in range(n_splits):
        perm = rng.permutation(n)
        calib, check = pooled[perm[:n_calib]], pooled[perm[n_calib:]]
        if len(check) == 0:
            continue
        covered.append(np.mean(check <= np.quantile(calib, level)))
    return dict(level=level, q90=float(np.quantile(pooled, level)), coverage=float(np.mean(covered)),
                coverage_sd=float(np.std(covered)), n=int(n),
                source="pooled outer out-of-fold absolute residuals of the random repeats",
                method="CV_plus_repeated_calibration_check_split", n_splits=n_splits, calib_frac=calib_frac)


# ------------------------------------------------------------------------------------------ main routine
def run(data, out_dir=None, candidates=None, n_folds=5, n_repeats=2, seed=BASE_SEED, n_jobs=1, grid=DEFAULT_GRID,
        grm_method="standardized", interval="rank", n_clusters=None, chunk_size=8, folds=None, targets=None,
        log=print):
    """Train and evaluate one model per metabolite. `data` is a TrainingData (see io.py).
    Returns a result dict (tables and arrays); report.write_outputs turns it into files."""
    from joblib import Parallel, delayed
    t0 = time.time()
    has_T = data.T is not None
    cand = tuple(candidates) if candidates else default_candidates(has_T)
    bad = [c for c in cand if c not in CANDIDATE_ORDER]
    if bad:
        raise ValueError(f"Unknown candidate model(s): {bad}; choose from {CANDIDATE_ORDER}.")
    if not has_T and set(cand) & T_NEEDED:
        dropped = sorted(set(cand) & T_NEEDED)
        cand = tuple(c for c in cand if c not in T_NEEDED)
        log(f"No transcriptome supplied: {', '.join(dropped)} removed from the candidates.")
    if grid not in rl.GRID_CONFIGS:
        raise ValueError(f"Unknown grid configuration {grid}; choose from {sorted(rl.GRID_CONFIGS)}.")

    # relationship matrices from all genotyped lines (label-free, as in the article)
    G = np.asarray(data.G, float)
    K_G, kstate = E.build_grm(G, grm_method)
    K_T = rl.linear_kernel_from_raw(np.asarray(data.T, float)) if has_T else None
    tp = np.asarray(data.train_pos, np.int64)
    n_all = len(data.ids)
    Y = np.full((n_all, data.Y.shape[1]), np.nan)
    Y[:] = data.Y
    # metabolite QC on the training lines
    with np.errstate(invalid="ignore"):
        miss = 1 - np.isfinite(Y[tp]).mean(0)
        var = np.nanvar(Y[tp], axis=0)
    keep = (miss <= MISSING_MAX + 1e-12) & (np.nan_to_num(var) > 0)
    excluded = [dict(metabolite=n, missing_fraction=float(mf), reason=("more than 20% missing" if mf > MISSING_MAX + 1e-12
                     else "zero variance")) for n, mf, k in zip(data.metabolites, miss, keep) if not k]
    kept = np.flatnonzero(keep)
    if targets is not None:
        kept = np.asarray([j for j in kept if j in set(targets)], int)
    names = [data.metabolites[j] for j in kept]
    Yk = Y[:, kept]
    log(f"{len(tp)} training lines, {n_all - len(tp)} lines to predict, {G.shape[1]} markers"
        + (f", {data.T.shape[1]} transcript features" if has_T else "") + f"; {len(kept)} metabolites "
        f"({len(excluded)} excluded); candidates {', '.join(cand)}")

    # expectation
    exp_rows, Me = E.expectation_table(K_G, tp, Yk, names)
    log(f"M_e = {Me:.2f}; median h2 = {np.median([r['h2'] for r in exp_rows]):.3f}")

    # folds (positions in the training population -> global indices)
    if folds is None:
        ncl = n_clusters if n_clusters else 25
        fpos, clusters = make_outer_folds(tp, K_G[np.ix_(tp, tp)], n_folds, n_repeats, seed, ncl)
    else:
        fpos, clusters = folds_from_record(folds), None
    schemes = [s for s in fpos if s.startswith("random")] + ["genetic"]
    outer = {s: [(tp[a], tp[b]) for a, b in fpos[s]] for s in schemes}
    outer["final"] = [(tp, np.arange(n_all))]

    nt = len(kept)
    chunks = [list(range(i, min(i + chunk_size, nt))) for i in range(0, nt, chunk_size)]
    tasks = [(s, fi, ch) for s in schemes + ["final"] for fi in range(len(outer[s])) for ch in chunks]
    G_raw = G.astype(np.float32) if np.all(np.isin(G[np.isfinite(G)], (0.0, 1.0, 2.0))) else G
    T_raw = np.asarray(data.T, np.float32) if has_T else None
    log(f"Nested cross-validation: {len(tasks)} tasks on {n_jobs} process(es)")
    results = Parallel(n_jobs=n_jobs, backend="loky" if n_jobs != 1 else "sequential", batch_size=1)(
        delayed(fit_chunk)(ch, s, fi, outer[s][fi][0], outer[s][fi][1], Yk, K_G, K_T, T_raw, G_raw, grid, cand)
        for s, fi, ch in tasks)
    wall = time.time() - t0
    log(f"Model fitting finished in {wall:.0f} s")

    # collect
    oof = {s: np.full((nt, n_all), np.nan) for s in schemes}
    final = {}
    diag = {j: [] for j in range(nt)}
    for recs in results:
        for rec in recs:
            j, s, fi = rec["target"], rec["scheme"], rec["fold"]
            if s == "final":
                final[j] = rec
            else:
                oof[s][j, outer[s][fi][1]] = rec["pred"]
            diag[j].append(dict(scheme=s, fold=fi, selected=rec["selected"], inner_mse=rec["inner_mse"],
                                hyperparameters=rec["hyperparameters"]))

    rng = np.random.default_rng(BASE_SEED)
    rand = [s for s in schemes if s.startswith("random")]
    table = []
    for j in range(nt):
        y = Yk[:, j]
        row = dict(metabolite=names[j], **{k: exp_rows[j][k] for k in ("N", "h2", "h2_at_grid_edge", "M_e", "E_D", "A1")})
        rr = [accuracy(y, oof[s][j]) for s in rand]
        row["r_random"] = float(np.nanmean([a["r"] for a in rr]))
        row["R2_random"] = float(np.nanmean([a["R2"] for a in rr]))
        row["r_random_lo"], row["r_random_hi"] = float(np.nanmin([a["r"] for a in rr])), float(np.nanmax([a["r"] for a in rr]))
        row["R2_random_lo"], row["R2_random_hi"] = float(np.nanmin([a["R2"] for a in rr])), float(np.nanmax([a["R2"] for a in rr]))
        for s, a in zip(rand, rr):
            row[f"r_{s}"], row[f"R2_{s}"] = a["r"], a["R2"]
        g = accuracy(y, oof["genetic"][j])
        row["r_genetic"], row["R2_genetic"] = g["r"], g["R2"]
        votes = {}
        for d in diag[j]:
            if d["scheme"] != "final":
                votes[d["selected"]] = votes.get(d["selected"], 0) + 1
        row["selection_votes"] = votes
        row["selected_model"] = final[j]["selected"]
        row["hyperparameter_at_grid_end"] = "; ".join(grid_ends(final[j]["selected"], final[j]["hyperparameters"], grid))
        if interval == "interpolated":
            iv = interval_interpolated([oof[s][j] for s in rand], y, rng)
        else:
            iv = interval_rank([oof[s][j] for s in rand], y, [outer[s] for s in rand])
        row["interval"] = iv
        row["interval_halfwidth_90"] = iv["q90"] if iv else np.nan
        row["interval_coverage_90"] = iv["coverage"] if iv else np.nan
        row["no_predictive_signal"] = bool(not (row["R2_random"] > 0))
        table.append(row)

    # final predictions, reliability and relatedness for the lines to predict
    new = np.asarray(data.new_pos, np.int64)
    pred = np.full((n_all, nt), np.nan)
    lower = np.full((n_all, nt), np.nan)
    upper = np.full((n_all, nt), np.nan)
    rel = np.full((n_all, nt), np.nan)
    rel_basis = []
    training_fit = np.full((n_all, nt), np.nan)
    engines = {}
    for j in range(nt):
        rec = final[j]
        p = np.asarray(rec["pred"], float)
        y = Yk[:, j]
        train_mean = float(np.nanmean(y[tp]))
        sd_fit = float(np.nanstd(p[tp][np.isfinite(y[tp])]))
        sd_y = float(np.nanstd(y[tp]))
        table[j]["constant_prediction"] = bool(sd_fit < 1e-6 * sd_y)
        table[j]["prediction_sd_over_trait_sd"] = sd_fit / sd_y if sd_y > 0 else np.nan
        table[j]["training_mean"] = train_mean
        training_fit[:, j] = p
        if table[j]["no_predictive_signal"]:
            p = np.full(n_all, train_mean)
        missing = ~np.isfinite(y)
        pred[missing, j] = p[missing]
        q = table[j]["interval_halfwidth_90"]
        if np.isfinite(q) and not table[j]["no_predictive_signal"]:
            lower[missing, j] = p[missing] - q
            upper[missing, j] = p[missing] + q
        # per-line reliability: exact for LIN-G / WK, GBLUP proxy otherwise
        fam = rec["selected"]
        if fam == "WK":
            w, delta, rows = rec["wk"]["w"], rec["wk"]["delta"], rec["wk"]["rows"]
            Kw = w * K_G + (1 - w) * K_T
            key = ("WK", w, rows.tobytes())
            if key not in engines:
                engines[key] = R.PEVEngine(Kw[np.ix_(rows, rows)])
            eng, Kx, dx = engines[key], Kw[np.ix_(np.flatnonzero(missing), rows)], np.diag(Kw)[missing]
            basis = "exact (WK kernel)"
        else:
            delta, rows = rec["lin_g"]["delta"], rec["lin_g"]["rows"]
            key = ("G", rows.tobytes())
            if key not in engines:
                engines[key] = R.PEVEngine(K_G[np.ix_(rows, rows)])
            eng, Kx, dx = engines[key], K_G[np.ix_(np.flatnonzero(missing), rows)], np.diag(K_G)[missing]
            basis = "exact (LIN-G)" if fam == "LIN-G" else "GBLUP proxy"
        if missing.any():
            rel[missing, j] = eng.reliability(eng.project(Kx), dx, delta)
        rel_basis.append(basis)
        table[j]["reliability_basis"] = basis
        table[j]["mean_reliability_new_lines"] = float(np.nanmean(rel[new, j])) if len(new) else np.nan

    K_tt = K_G[np.ix_(tp, tp)]
    loo = R.loo_max_relationship(K_tt)
    loo_q05 = float(np.percentile(loo, 5))
    relate = R.relatedness_indices(K_G[np.ix_(new, tp)], np.diag(K_G)[new], np.diag(K_tt), loo_q05=loo_q05) if len(new) else {}

    return dict(names=names, kept=kept, excluded=excluded, table=table, M_e=Me, oof=oof, schemes=schemes,
                outer=outer, folds_positions=fpos, clusters=clusters, diagnostics=diag, final=final,
                pred=pred, lower=lower, upper=upper, reliability=rel, training_fit=training_fit,
                relatedness=relate, loo_q05=loo_q05, K_G=K_G, K_T=K_T, kstate=kstate, Y=Yk,
                settings=dict(candidates=list(cand), n_folds=n_folds, n_repeats=n_repeats, seed=seed, n_jobs=n_jobs,
                              grid=grid, grm_method=grm_method, interval=interval,
                              n_clusters=(n_clusters or 25) if folds is None else None,
                              folds_supplied=folds is not None, chunk_size=chunk_size),
                wall_s=time.time() - t0)
