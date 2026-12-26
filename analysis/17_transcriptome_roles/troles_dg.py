"""Post-null analyses D and G, using the locked atlas random-fold predictions.

This module is deliberately inert on import. The orchestrator must run the A/B
null gate and real A and B before invoking D or G. No source predictions are read
while constructing the analysis software.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from datetime import datetime, timezone
import warnings

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats.contingency import odds_ratio

SEED = 20261115
BOOTSTRAPS = 10000
D_BOOTSTRAPS = 2000
DATASETS = ("CUBIC_leaf", "CUBIC_kernel", "WiDiv", "Rice210", "Canola_RIPR", "AMP_kernel")
T_DATASETS = tuple(x for x in DATASETS if x != "CUBIC_kernel")
CATEGORIES = ("neither", "T needed", "G sufficient", "unclear")


def runtime():
    import troles_runtime
    return troles_runtime


def now():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, float) and math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, Path):
        return str(value)
    return value


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def gate():
    out = runtime().OUT
    record = read_json(out / "gates/AG_null.json")
    if str(record.get("status", "")).upper() != "PASS":
        raise RuntimeError("D/G require a passing A/B null gate")


def checkpoint(analysis, ds, **details):
    out = runtime().OUT
    write_json(out / f"checkpoints/{analysis}/{ds}.json", dict(status="COMPLETE", analysis=analysis, dataset=ds,
        completed_at=now(), **details))


def metric(y, prediction):
    """Locked atlas pooled R2 and Pearson r, with the pre-specified eligibility."""
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    finite = np.isfinite(y) & np.isfinite(prediction)
    y, prediction = y[finite], prediction[finite]
    if len(y) < 50:
        return dict(n=int(len(y)), r2=np.nan, r=np.nan, reason="fewer_than_50_test_lines")
    ss = float(np.sum((y-y.mean())**2))
    if not ss > 0:
        return dict(n=int(len(y)), r2=np.nan, r=np.nan, reason="constant_observed_labels")
    if not np.ptp(prediction) > 0:
        return dict(n=int(len(y)), r2=np.nan, r=np.nan, reason="constant_predictions")
    r2 = 1-float(np.sum((y-prediction)**2))/ss
    r = float(np.corrcoef(y, prediction)[0, 1])
    return dict(n=int(len(y)), r2=r2, r=r, reason="")


def interval(values):
    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return np.nan, np.nan
    return tuple(float(v) for v in np.quantile(finite, [.025, .975]))


def bootstrap_location(values, rng, B, kind="median"):
    values = np.asarray(values, float)
    if not len(values):
        return np.empty(0)
    samples = np.empty(B)
    reducer = np.median if kind == "median" else np.mean
    for first in range(0, B, 128):
        stop = min(B, first+128)
        ix = rng.integers(0, len(values), size=(stop-first, len(values)))
        samples[first:stop] = reducer(values[ix], axis=1)
    return samples


def holm_full_family(pvalues):
    """Keep all pre-specified datasets in the family, including unavailable ones."""
    raw = np.asarray(pvalues, float)
    work = np.where(np.isfinite(raw), raw, 1.)
    order = np.argsort(work, kind="stable")
    adjusted = np.empty(len(work), float)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(work[order]*(len(work)-np.arange(len(work)))))
    adjusted[~np.isfinite(raw)] = np.nan
    return adjusted


def atlas_predictions(D, arms):
    """Read and validate all five stored random folds without refitting."""
    out = runtime().OUT
    nt, n = len(D["targets"]), int(D["n"])
    result = {arm: np.full((nt, n), np.nan) for arm in ("y",) + tuple(arms)}
    fold_index = np.full(n, -1, dtype=int)
    for fold, part in enumerate(D["parts"]["random"]):
        test = np.asarray(part["test"], int)
        path = out / f"results/base/{D['name']}_random_{fold}.npz"
        with np.load(path, allow_pickle=False) as stored:
            if not np.array_equal(stored["test"], test):
                raise RuntimeError(f"Locked test membership differs: {path}")
            if list(stored["targets"].astype(str)) != list(map(str, D["targets"])):
                raise RuntimeError(f"Locked target order differs: {path}")
            if np.any(fold_index[test] != -1):
                raise RuntimeError("Outer test memberships overlap")
            for arm in result:
                values = np.asarray(stored[arm], float)
                if values.shape != (nt, len(test)):
                    raise RuntimeError(f"Unexpected stored shape: {path}: {arm}")
                result[arm][:, test] = values
        fold_index[test] = fold
    if len(D["parts"]["random"]) != 5 or np.any(fold_index < 0):
        raise RuntimeError("Exactly five exhaustive locked random outer folds are required")
    return result, fold_index


def annotations(ds, targets):
    path = runtime().OUT / f"annotations/{ds}.json"
    rows = read_json(path)["rows"]
    if isinstance(rows, dict):
        mapping = {str(k): v for k, v in rows.items()}
    else:
        mapping = {}
        for row in rows:
            key = next((row[k] for k in ("compound_id", "target", "target_id") if k in row), None)
            if key is None:
                raise RuntimeError(f"Annotation lacks a target ID: {path}")
            if str(key) in mapping:
                raise RuntimeError(f"Duplicate annotation target: {key}")
            mapping[str(key)] = row
    result = []
    for target in targets:
        if str(target) not in mapping:
            raise RuntimeError(f"Missing annotation for {ds}/{target}")
        row = mapping[str(target)]
        raw = row.get("central_carbon")
        if raw is True or raw == "True":
            carbon = True
        elif raw is False or raw == "False":
            carbon = False
        else:
            # Never silently recode an unknown atlas annotation as non-carbon.
            raise RuntimeError(f"Unknown central_carbon flag for {ds}/{target}: {raw!r}")
        result.append(dict(central_carbon=carbon, classyfire_superclass=row.get("classyfire_superclass", "unassigned")))
    return result


def bootstrap_metrics(y, arms, rng, B):
    """Paired line resamples shared by every arm; stream in bounded batches."""
    y = np.asarray(y, float)
    predictions = np.asarray(arms, float)
    samples = np.full((B, predictions.shape[0], 2), np.nan)
    for first in range(0, B, 64):
        stop = min(B, first+64)
        ix = rng.integers(0, len(y), size=(stop-first, len(y)))
        yy = y[ix]
        dy = yy-yy.mean(axis=1, keepdims=True)
        ssy = np.sum(dy*dy, axis=1)
        for arm in range(predictions.shape[0]):
            pp = predictions[arm][ix]
            dp = pp-pp.mean(axis=1, keepdims=True)
            ssp = np.sum(dp*dp, axis=1)
            ok = (ssy > 0) & (ssp > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                samples[first:stop, arm, 0] = np.where(ok, 1-np.sum((yy-pp)**2, axis=1)/ssy, np.nan)
                samples[first:stop, arm, 1] = np.where(ok, np.sum(dy*dp, axis=1)/np.sqrt(ssy*ssp), np.nan)
    return samples


def run_d(ds):
    gate()
    if ds not in T_DATASETS:
        raise ValueError("Analysis D requires one of the five public T datasets")
    R = runtime()
    D = R.load(ds)
    stored, _ = atlas_predictions(D, ("G", "T", "GT"))
    ann = annotations(ds, D["targets"])
    rng = np.random.default_rng(SEED)
    rows = []
    for j, target in enumerate(D["targets"]):
        y = stored["y"][j]
        P = np.asarray([stored[arm][j] for arm in ("G", "T", "GT")])
        mask = np.isfinite(y) & np.all(np.isfinite(P), axis=0)
        y, P = y[mask], P[:, mask]
        scores = [metric(y, p) for p in P]
        reasons = sorted({score["reason"] for score in scores if score["reason"]})
        row = dict(dataset=ds, compound_id=str(target), compound=D.get("compounds", D["targets"])[j],
            n_test=int(len(y)), central_carbon=ann[j]["central_carbon"],
            classyfire_superclass=ann[j]["classyfire_superclass"], status="NOT_EVALUABLE" if reasons else "EVALUABLE",
            reason=";".join(reasons), category="not evaluable", bootstrap_B=D_BOOTSTRAPS, bootstrap_seed=SEED,
            interval_method="paired line bootstrap, percentile")
        for arm, score in zip(("G", "T", "GT"), scores):
            row[f"r2_{arm}"] = score["r2"]
            row[f"r_{arm}"] = score["r"]
            for quantity in ("r2", "r"):
                row[f"{quantity}_{arm}_ci_low"], row[f"{quantity}_{arm}_ci_high"] = np.nan, np.nan
        for name in ("gain_GT_G", "gain_T_G"):
            row[name] = np.nan
            row[f"{name}_ci_low"], row[f"{name}_ci_high"] = np.nan, np.nan
        if not reasons:
            boot = bootstrap_metrics(y, P, rng, D_BOOTSTRAPS)
            for k, arm in enumerate(("G", "T", "GT")):
                for q, quantity in enumerate(("r2", "r")):
                    row[f"{quantity}_{arm}_ci_low"], row[f"{quantity}_{arm}_ci_high"] = interval(boot[:, k, q])
            for name, k in (("gain_GT_G", 2), ("gain_T_G", 1)):
                row[name] = scores[k]["r2"]-scores[0]["r2"]
                row[f"{name}_ci_low"], row[f"{name}_ci_high"] = interval(boot[:, k, 0]-boot[:, 0, 0])
            if row["r2_GT"] < .05:
                row["category"] = "neither"
            elif row["gain_GT_G_ci_low"] > 0:
                row["category"] = "T needed"
            elif row["r2_G"] >= .05:
                row["category"] = "G sufficient"
            else:
                row["category"] = "unclear"
        rows.append(row)
    table = pd.DataFrame(rows)
    eligible = table[table.status == "EVALUABLE"]
    needed = eligible.category.eq("T needed").to_numpy()
    carbon = eligible.central_carbon.to_numpy(bool)
    contingency = np.asarray([[np.sum(needed & carbon), np.sum(needed & ~carbon)],
                              [np.sum(~needed & carbon), np.sum(~needed & ~carbon)]], int)
    test = dict(dataset=ds, status="EVALUABLE" if len(eligible) else "NOT_EVALUABLE", n_targets=len(eligible),
        n_not_evaluable=len(table)-len(eligible), contingency_rows=["T needed", "other categories"],
        contingency_columns=["central carbon", "not central carbon"], contingency=contingency.tolist(),
        test="Fisher exact, two-sided", p_value=np.nan, odds_ratio=np.nan, odds_ratio_ci_low=np.nan,
        odds_ratio_ci_high=np.nan, odds_ratio_method="conditional MLE; exact conditional 95% interval")
    if len(eligible):
        test["p_value"] = float(stats.fisher_exact(contingency, alternative="two-sided").pvalue)
        result = odds_ratio(contingency, kind="conditional")
        ci = result.confidence_interval(confidence_level=.95)
        test.update(odds_ratio=float(result.statistic), odds_ratio_ci_low=float(ci.low), odds_ratio_ci_high=float(ci.high))
    write_csv(R.OUT / f"tables/D/{ds}_targets.csv", table)
    write_json(R.OUT / f"results/D/{ds}_primary.json", test)
    count_rows = []
    count_rng = np.random.default_rng(SEED)
    for superclass, group in table.groupby("classyfire_superclass", dropna=False):
        for category in CATEGORIES + ("not evaluable",):
            count = int(group.category.eq(category).sum())
            # This is the exact marginal distribution of a nonparametric target
            # bootstrap within the superclass, conditional on assigned categories.
            boot_count = count_rng.binomial(len(group), count/len(group), size=BOOTSTRAPS)
            low, high = interval(boot_count)
            count_rows.append(dict(dataset=ds, classyfire_superclass=superclass, category=category,
                count=count, count_ci_low=low, count_ci_high=high, n_superclass_targets=len(group),
                interval_scope="target bootstrap within superclass, conditional on fixed assigned categories",
                bootstrap_B=BOOTSTRAPS, bootstrap_seed=SEED))
    counts = pd.DataFrame(count_rows)
    write_csv(R.OUT / f"tables/D/{ds}_category_counts.csv", counts)
    checkpoint("D", ds, n_targets=len(table), bootstrap_B=D_BOOTSTRAPS, primary_path=f"results/D/{ds}_primary.json")
    return test


def bootstrap_g(x, error, train_n, rng, B):
    samples = np.full((B, 4), np.nan)
    for b in range(B):
        ix = rng.integers(0, len(x), len(x))
        xx, ee = x[ix], error[ix]
        if np.ptp(xx) > 0 and np.ptp(ee) > 0:
            samples[b, 0] = stats.spearmanr(xx, -ee).statistic
        samples[b, 1] = np.median(xx)
        samples[b, 2] = np.median(ee)
        samples[b, 3] = np.median(train_n[ix])
    return samples


def properties(ds):
    path = runtime().OUT / "tables/atlas_properties_public.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path, dtype={"compound_id": str})
    required = {"dataset", "compound_id", "h2_snp"}
    if not required.issubset(frame.columns):
        raise RuntimeError("Locked atlas property table lacks dataset/compound_id/h2_snp")
    frame = frame[frame.dataset == ds].copy()
    frame["compound_id"] = frame.compound_id.astype(str)
    if frame.compound_id.duplicated().any():
        raise RuntimeError("Duplicate locked atlas h2 property")
    return frame.set_index("compound_id")


def run_g(ds):
    gate()
    if ds not in DATASETS:
        raise ValueError("Public-only analysis G received a non-public dataset")
    R = runtime()
    D = R.load(ds)
    stored, fold_index = atlas_predictions(D, ("G",))
    nt, n = stored["G"].shape
    target_rows = []
    target_rng = np.random.default_rng(SEED)
    evaluable = np.zeros(nt, bool)
    for j, target in enumerate(D["targets"]):
        score = metric(stored["y"][j], stored["G"][j])
        evaluable[j] = not score["reason"]
        target_row = dict(dataset=ds, compound_id=str(target), r2_G=score["r2"], r_G=score["r"],
            n_test=score["n"], status="EVALUABLE" if evaluable[j] else "NOT_EVALUABLE", reason=score["reason"],
            r2_G_ci_low=np.nan, r2_G_ci_high=np.nan, r_G_ci_low=np.nan, r_G_ci_high=np.nan,
            bootstrap_B=BOOTSTRAPS, bootstrap_seed=SEED, interval_method="paired line bootstrap, percentile")
        if evaluable[j]:
            finite = np.isfinite(stored["y"][j]) & np.isfinite(stored["G"][j])
            boot = bootstrap_metrics(stored["y"][j, finite], stored["G"][j, finite][None, :], target_rng, BOOTSTRAPS)
            target_row["r2_G_ci_low"], target_row["r2_G_ci_high"] = interval(boot[:, 0, 0])
            target_row["r_G_ci_low"], target_row["r_G_ci_high"] = interval(boot[:, 0, 1])
        target_rows.append(target_row)
    squared = np.full((nt, n), np.nan)
    relatedness = np.full(n, np.nan)
    train_n = np.zeros(n, int)
    denominator_rows = []
    for fold, part in enumerate(D["parts"]["random"]):
        train, test = np.asarray(part["train"], int), np.asarray(part["test"], int)
        if np.intersect1d(train, test).size:
            raise RuntimeError("Off-diagonal test-to-training relatedness requires disjoint folds")
        block = np.asarray(D["K"][np.ix_(test, train)], float)
        if not np.all(np.isfinite(block)):
            raise RuntimeError("Non-finite locked K: relatedness must not be imputed")
        relatedness[test] = np.max(block, axis=1)
        train_n[test] = len(train)
        for j, target in enumerate(D["targets"]):
            ytrain, ytest = R.labels(D, j)(train, test)
            observed = np.isfinite(ytrain)
            sd = float(np.std(np.asarray(ytrain)[observed], ddof=0)) if observed.any() else np.nan
            stored_y = stored["y"][j, test]
            if not np.allclose(ytest, stored_y, equal_nan=True, rtol=1e-9, atol=1e-10):
                raise RuntimeError(f"Label-cleaning mismatch for {ds}/{target}/fold{fold}")
            usable = bool(evaluable[j] and np.isfinite(sd) and sd > 0)
            denominator_rows.append(dict(dataset=ds, compound_id=str(target), fold=fold,
                n_training_total=len(train), n_training_observed=int(observed.sum()), cleaned_training_sd=sd,
                sd_ddof=0, status="EVALUABLE" if usable else "NOT_EVALUABLE",
                reason="" if usable else (target_rows[j]["reason"] or "zero_or_undefined_training_sd")))
            if usable:
                prediction = stored["G"][j, test]
                valid = np.isfinite(ytest) & np.isfinite(prediction)
                squared[j, test[valid]] = ((np.asarray(ytest)[valid]-prediction[valid])/sd)**2
    count = np.isfinite(squared).sum(axis=0)
    error = np.divide(np.nansum(squared, axis=0), count, out=np.full(n, np.nan), where=count > 0)
    valid = np.isfinite(relatedness) & np.isfinite(error)
    x, e, training = relatedness[valid], error[valid], train_n[valid]
    reason = ""
    if len(x) < 50:
        reason = "fewer_than_50_test_lines"
    elif np.ptp(x) == 0 or np.ptp(e) == 0:
        reason = "constant_relatedness_or_error"
    row = dict(dataset=ds, status="NOT_EVALUABLE" if reason else "EVALUABLE", reason=reason,
        n_test=int(valid.sum()), n_excluded=int((~valid).sum()), directional_prediction_applicable=bool(valid.sum() >= 100),
        spearman_rho=np.nan, spearman_rho_ci_low=np.nan, spearman_rho_ci_high=np.nan, p_value=np.nan,
        median_relatedness=float(np.median(x)) if len(x) else np.nan,
        median_standardised_error=float(np.median(e)) if len(e) else np.nan,
        median_training_n=float(np.median(training)) if len(training) else np.nan,
        bootstrap_B=BOOTSTRAPS, bootstrap_seed=SEED, interval_method="paired line bootstrap, percentile",
        denominator="outer-training cleaned-label observed-value population SD (ddof=0)",
        error_aggregation="mean over finite evaluable target squared standardised errors; no imputation",
        relatedness_definition="max off-diagonal locked K to original outer-training rows")
    if not reason:
        result = stats.spearmanr(x, -e, alternative="greater")
        row.update(spearman_rho=float(result.statistic), p_value=float(result.pvalue))
        boot = bootstrap_g(x, e, training, np.random.default_rng(SEED), BOOTSTRAPS)
        for k, field in enumerate(("spearman_rho", "median_relatedness", "median_standardised_error", "median_training_n")):
            row[field+"_ci_low"], row[field+"_ci_high"] = interval(boot[:, k])
    else:
        for field in ("median_relatedness", "median_standardised_error", "median_training_n"):
            row[field+"_ci_low"], row[field+"_ci_high"] = np.nan, np.nan
    lines = pd.DataFrame(dict(dataset=ds, row=np.arange(n), line_id=list(map(str, D["ids"])), fold=fold_index,
        relatedness=relatedness, mean_squared_standardised_error=error, n_contributing_targets=count,
        n_training_lines=train_n, status=np.where(valid, "EVALUABLE", "NOT_EVALUABLE")))
    targets = pd.DataFrame(target_rows)
    h2 = properties(ds)
    descriptive = dict(dataset=ds, median_relatedness=row["median_relatedness"],
        median_relatedness_ci_low=row["median_relatedness_ci_low"], median_relatedness_ci_high=row["median_relatedness_ci_high"],
        median_training_n=row["median_training_n"], median_training_n_ci_low=row["median_training_n_ci_low"],
        median_training_n_ci_high=row["median_training_n_ci_high"],
        population_type=D.get("population_type", "not specified in locked metadata"),
        median_r_G_over_sqrt_h2=np.nan, median_r_G_over_sqrt_h2_ci_low=np.nan, median_r_G_over_sqrt_h2_ci_high=np.nan,
        n_ratio_targets=0, ratio_status="PENDING_FROZEN_PROPERTIES" if h2 is None else "NOT_EVALUABLE")
    if h2 is not None:
        targets = targets.join(h2[["h2_snp"]], on="compound_id", validate="one_to_one")
        usable = (targets.h2_snp > 0) & np.isfinite(targets.h2_snp) & np.isfinite(targets.r_G)
        targets["r_G_over_sqrt_h2"] = np.where(usable, targets.r_G/np.sqrt(targets.h2_snp.clip(lower=0)), np.nan)
        for end in ("low", "high"):
            targets[f"r_G_over_sqrt_h2_ci_{end}"] = np.where(usable,
                targets[f"r_G_ci_{end}"]/np.sqrt(targets.h2_snp.clip(lower=0)), np.nan)
        ratio = targets.loc[usable, "r_G_over_sqrt_h2"].to_numpy(float)
        descriptive["n_ratio_targets"] = len(ratio)
        if len(ratio):
            descriptive["median_r_G_over_sqrt_h2"] = float(np.median(ratio))
            rng = np.random.default_rng(SEED)
            b = bootstrap_location(ratio, rng, BOOTSTRAPS)
            descriptive["median_r_G_over_sqrt_h2_ci_low"], descriptive["median_r_G_over_sqrt_h2_ci_high"] = interval(b)
            descriptive.update(ratio_status="DESCRIPTIVE", ratio_interval_method="target bootstrap, percentile; locked h2 point estimates")
    write_csv(R.OUT / f"tables/G/{ds}_lines.csv", lines)
    write_csv(R.OUT / f"tables/G/{ds}_target_scores.csv", targets)
    write_csv(R.OUT / f"tables/G/{ds}_training_denominators.csv", pd.DataFrame(denominator_rows))
    write_json(R.OUT / f"results/G/{ds}_primary.json", row)
    write_json(R.OUT / f"results/G/{ds}_descriptive.json", descriptive)
    checkpoint("G", ds, n_test=int(valid.sum()), bootstrap_B=BOOTSTRAPS, primary_path=f"results/G/{ds}_primary.json")
    return row


def aggregate():
    """Run only after every public D/G checkpoint; Holm families are five/six."""
    gate()
    out = runtime().OUT
    for analysis, datasets in (("D", T_DATASETS), ("G", DATASETS)):
        rows = []
        for ds in datasets:
            path = out / f"results/{analysis}/{ds}_primary.json"
            if not path.exists():
                raise RuntimeError(f"Cannot finalise Holm family: missing {path}")
            rows.append(read_json(path))
        adjusted = holm_full_family([np.nan if r["p_value"] is None else r["p_value"] for r in rows])
        for row, p in zip(rows, adjusted):
            row.update(p_holm=p, holm_family_size=len(datasets), holm_family=list(datasets))
        frame = pd.DataFrame(rows)
        for column in frame.columns:
            if frame[column].map(lambda v: isinstance(v, (list, dict))).any():
                frame[column] = frame[column].map(lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
        write_csv(out / f"tables/{analysis}_primary_tests.csv", frame)
    write_csv(out / "tables/D_targets.csv", pd.concat([pd.read_csv(out / f"tables/D/{ds}_targets.csv", dtype={"compound_id": str}) for ds in T_DATASETS], ignore_index=True))
    write_csv(out / "tables/D_category_counts.csv", pd.concat([pd.read_csv(out / f"tables/D/{ds}_category_counts.csv") for ds in T_DATASETS], ignore_index=True))
    write_csv(out / "tables/G_lines.csv", pd.concat([pd.read_csv(out / f"tables/G/{ds}_lines.csv") for ds in DATASETS], ignore_index=True))
    write_csv(out / "tables/G_cross_dataset_descriptive.csv", pd.DataFrame([read_json(out / f"results/G/{ds}_descriptive.json") for ds in DATASETS]))


def run_matched_n(ds, n_train=300, replicates=20):
    """Descriptive G-arm refits: 20 random subsets of 300 per locked outer fold.

    This is separately callable so the orchestrator can finish every primary G
    statistic before the additional fits, and estimate resource use first.
    """
    gate()
    if ds not in ("CUBIC_leaf", "WiDiv") or n_train != 300 or replicates != 20:
        raise ValueError("Pre-specified matched-n check is CUBIC_leaf/WiDiv, n=300, 20 subsamples")
    R = runtime()
    D = R.load(ds)
    out = R.OUT
    nt, n = len(D["targets"]), int(D["n"])
    if any(len(p["train"]) < n_train for p in D["parts"]["random"]):
        write_json(out / f"results/G/{ds}_matched_n.json", dict(status="NOT_EVALUABLE", reason="fewer_than_300_training_rows_in_locked_outer_fold"))
        return
    genetics = R.Genetics(D)
    scores, membership = [], []
    for rep in range(replicates):
        dest = out / f"results/G/matched_n/{ds}_{rep}.npz"
        record = dest.with_suffix(".json")
        if not dest.exists():
            prediction, truth = np.full((nt, n), np.nan), np.full((nt, n), np.nan)
            selected = []
            for fold, part in enumerate(D["parts"]["random"]):
                rng = np.random.default_rng(np.random.SeedSequence([SEED, rep, fold]))
                train = np.sort(rng.choice(np.asarray(part["train"], int), n_train, replace=False))
                test = np.asarray(part["test"], int)
                selected.append(dict(fold=fold, train=train.tolist(), test=test.tolist()))
                for j in range(nt):
                    ya, yb = R.labels(D, j)(train, test)
                    mask = np.isfinite(ya)
                    if mask.sum() < 3:
                        continue
                    prediction[j, test] = genetics.fit(train[mask], np.asarray(ya)[mask], test)[0]
                    truth[j, test] = yb
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = dest.with_suffix(".partial.npz")
            np.savez_compressed(temporary, G=prediction, y=truth, targets=np.asarray(D["targets"]))
            temporary.replace(dest)
            write_json(record, dict(dataset=ds, replicate=rep, n_train=n_train, seed=SEED, folds=selected))
        else:
            with np.load(dest, allow_pickle=False) as saved:
                prediction, truth = saved["G"], saved["y"]
        membership.append(read_json(record))
        for j, target in enumerate(D["targets"]):
            result = metric(truth[j], prediction[j])
            scores.append(dict(dataset=ds, replicate=rep, compound_id=str(target), training_n=n_train,
                r2_G=result["r2"], r_G=result["r"], n_test=result["n"], reason=result["reason"]))
    table = pd.DataFrame(scores)
    target_summaries = []
    target_rng = np.random.default_rng(SEED)
    for target, group in table.groupby("compound_id", sort=False):
        summary = dict(dataset=ds, compound_id=str(target), training_n=n_train,
            n_subsamples_evaluable=int(np.isfinite(group.r2_G).sum()), bootstrap_B=BOOTSTRAPS, bootstrap_seed=SEED,
            interval_method="percentile bootstrap across subsamples")
        for field in ("r2_G", "r_G"):
            values = group[field].to_numpy(float)
            values = values[np.isfinite(values)]
            summary["mean_"+field] = float(np.mean(values)) if len(values) else np.nan
            boot = bootstrap_location(values, target_rng, BOOTSTRAPS, kind="mean")
            summary["mean_"+field+"_ci_low"], summary["mean_"+field+"_ci_high"] = interval(boot)
        target_summaries.append(summary)
    per_rep = table.groupby("replicate").r2_G.median().to_numpy(float)
    per_rep = per_rep[np.isfinite(per_rep)]
    rng = np.random.default_rng(SEED)
    boot = bootstrap_location(per_rep, rng, BOOTSTRAPS, kind="mean")
    low, high = interval(boot)
    write_csv(out / f"tables/G/{ds}_matched_n_scores.csv", table)
    write_csv(out / f"tables/G/{ds}_matched_n_target_summaries.csv", pd.DataFrame(target_summaries))
    write_json(out / f"results/G/{ds}_matched_n.json", dict(dataset=ds, status="DESCRIPTIVE", training_n=n_train,
        subsamples=replicates, mean_of_subsample_median_r2_G=float(np.mean(per_rep)) if len(per_rep) else np.nan,
        ci_low=low, ci_high=high, interval_method="percentile bootstrap of 20 subsample median pooled OOF R2 values",
        bootstrap_B=BOOTSTRAPS, bootstrap_seed=SEED, membership_path=f"results/G/{ds}_matched_n_membership.json"))
    write_json(out / f"results/G/{ds}_matched_n_membership.json", membership)
    checkpoint("G_matched_n", ds, training_n=n_train, subsamples=replicates)


def figures():
    """Small public-only atlas-map and population diagnostic figures."""
    gate()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = runtime().OUT
    table = pd.read_csv(out / "tables/D_targets.csv")
    colors = {"neither": "#c6cbd0", "T needed": "#277da8", "G sufficient": "#d8a03b", "unclear": "#b99bc8"}
    fig, axes = plt.subplots(1, len(T_DATASETS), figsize=(17, 4), sharex=True, sharey=True)
    for ax, ds in zip(axes, T_DATASETS):
        current = table[(table.dataset == ds) & table.status.eq("EVALUABLE")]
        for category in CATEGORIES:
            q = current[current.category == category]
            ax.scatter(q.r2_G, q.r2_GT, s=9, alpha=.75, color=colors[category], label=category)
        ax.axhline(.05, lw=.7, color="grey", ls="--")
        ax.axvline(.05, lw=.7, color="grey", ls="--")
        ax.set_title(ds)
        ax.set_xlabel("G pooled OOF R²")
    axes[0].set_ylabel("GT pooled OOF R²")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures/D_complementarity_map.png", dpi=180)
    plt.close(fig)
    lines = pd.read_csv(out / "tables/G_lines.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, ds in zip(axes.flat, DATASETS):
        current = lines[(lines.dataset == ds) & lines.status.eq("EVALUABLE")]
        ax.scatter(current.relatedness, -current.mean_squared_standardised_error, s=7, alpha=.5)
        ax.set_title(ds)
        ax.set_xlabel("Maximum test-to-training K")
        ax.set_ylabel("Minus mean squared standardised error")
    fig.tight_layout()
    fig.savefig(out / "figures/G_relatedness_error.png", dpi=180)
    plt.close(fig)
    cross = pd.read_csv(out / "tables/G_cross_dataset_descriptive.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, field, label in zip(axes, ("median_relatedness", "median_training_n"), ("Median maximum test-to-training K", "Median training n")):
        for _, row in cross.iterrows():
            y = row.median_r_G_over_sqrt_h2
            if np.isfinite(y):
                x = row[field]
                xlow, xhigh = row[field+"_ci_low"], row[field+"_ci_high"]
                ylow, yhigh = row.median_r_G_over_sqrt_h2_ci_low, row.median_r_G_over_sqrt_h2_ci_high
                ax.errorbar(x, y, xerr=[[max(0., x-xlow)], [max(0., xhigh-x)]],
                    yerr=[[max(0., y-ylow)], [max(0., yhigh-y)]], fmt="o", ms=4, capsize=2)
                ax.annotate(row.dataset, (row[field], y), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel(label)
        ax.set_ylabel("Median r(G) / sqrt(h²)")
    fig.tight_layout()
    fig.savefig(out / "figures/G_cross_dataset.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("D", "G", "matched", "aggregate", "figures"))
    parser.add_argument("dataset", nargs="?")
    args = parser.parse_args()
    gate()
    if args.analysis == "aggregate":
        aggregate()
    elif args.analysis == "figures":
        figures()
    else:
        if args.dataset is None:
            parser.error("dataset is required")
        {"D": run_d, "G": run_g, "matched": run_matched_n}[args.analysis](args.dataset)


if __name__ == "__main__":
    main()
