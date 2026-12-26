"""step12 C1, Stack12 and Auto helpers; no outer evaluation labels.

Stack12 uses six-fold cross-fitting of meta-model weights for component and
method selection. This stricter interpretation of inner-loss selection is
recorded in every result; the supplied base OOF predictions have already been
used for component tuning, so this is not a third full nested-CV layer.
"""
from __future__ import annotations
import hashlib
import re
import types
import numpy as np
from threadpoolctl import threadpool_limits

RIDGE_PENALTIES = tuple(float(x) for x in 10. ** np.linspace(-4, 2, 13))


def _frozen(rt):
    value = getattr(rt, "_tuning_combination_frozen", None)
    if value is None:
        core = rt.extract("tuning_combine_center", rt.project/"kernel_ridge_core.py",
                          ["CenterScale", "center_trace"])
        cc = rt.extract("tuning_combine_block", rt.data/"meta/cubic_core.py",
                        ["block_kernel"], dict(center_trace=core.center_trace))
        km = rt.extract("tuning_combine_models",
                        rt.project/"reports/step8_20261023/kernel/scripts/kernel_models.py",
                        ["ridge_multi", "nnls_stack"])
        value = types.SimpleNamespace(core=core, cc=cc, km=km)
        rt._tuning_combination_frozen = value
    return value


def _hash_rows(rows):
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def fit_c1(rt, Xt_train, Xt_eval, Xg_train, Xg_eval, ytrain, weight, alphas):
    """Mix separately training-normalized T/G linear kernels on identical core rows."""
    T, Vt, G, Vg = [np.asarray(x, float) for x in (Xt_train, Xt_eval, Xg_train, Xg_eval)]
    y = np.asarray(ytrain, float)
    if any(x.ndim != 2 for x in (T, Vt, G, Vg)):
        raise ValueError("C1 features must be matrices")
    if len(T) != len(G) or len(Vt) != len(Vg) or y.shape != (len(T),):
        raise ValueError("C1 T/G matrices must share the same core train/evaluation row order")
    if T.shape[1] != Vt.shape[1] or G.shape[1] != Vg.shape[1]:
        raise ValueError("C1 train/evaluation feature columns differ")
    if not all(np.isfinite(x).all() for x in (T, Vt, G, Vg)):
        raise ValueError("Feature imputation/scaling must be training-fitted upstream")
    if len(y) < 2 or np.isfinite(y).sum() < 2:
        raise ValueError("C1 requires at least two finite training labels")
    if not 0 <= float(weight) <= 1 or not any(abs(float(weight)-x/20) < 1e-12 for x in range(21)):
        raise ValueError("C1 T-kernel weight must be 0, .05, ..., 1")
    aa = np.atleast_1d(np.asarray(alphas, dtype=float))
    if aa.ndim != 1 or not len(aa) or not np.isfinite(aa).all() or np.any(aa < 1e-15):
        raise ValueError("C1 alpha fractions must be >=1e-15")
    weight = float(weight)
    if ((weight > 0 and np.mean(np.sum(T*T, axis=1)) <= 0) or
            (weight < 1 and np.mean(np.sum(G*G, axis=1)) <= 0)):
        raise ValueError("C1 feature block has zero training energy")
    frozen = _frozen(rt)
    with threadpool_limits(limits=1):
        # Exact endpoint branches preserve the fixed single-block calculation,
        # including avoiding a redundant second numerical centering operation.
        if weight == 1.:
            k, c = frozen.cc.block_kernel(T, Vt)
        elif weight == 0.:
            k, c = frozen.cc.block_kernel(G, Vg)
        else:
            kt, ct = frozen.cc.block_kernel(T, Vt)
            kg, cg = frozen.cc.block_kernel(G, Vg)
            k, c, _ = frozen.core.center_trace(weight*kt + (1-weight)*kg,
                                               weight*ct + (1-weight)*cg)
        prediction = frozen.km.ridge_multi(k, c, y[:, None], aa)[:, :, 0]
    if not np.isfinite(prediction).all():
        raise FloatingPointError("C1 generated nonfinite predictions")
    result = {
        "predictions": prediction, "alphas": aa, "best_iteration": None, "edge_unresolved": False,
        "metadata": {"family": "C1", "T_weight": float(weight), "G_weight": 1-float(weight),
                     "n_core_train": len(T), "n_eval": len(Vt), "n_jobs": 1,
                     "kernel": "each block uses fixed block_kernel; weighted sum then fixed center_trace/ridge_multi",
                     "endpoint_rule": "weight 0 uses fixed G-only kernel and weight 1 uses fixed T-only kernel exactly",
                     "alpha_convention": "n_core_train * alpha_fraction, fixed ridge_multi",
                     "row_alignment": "caller supplies identical ordered core rows for T and G",
                     "evaluation_labels_received": False},
    }
    if len(aa) == 1:
        result["prediction"] = prediction[0]
    return result


def _is_amp(name, component):
    fields = [str(name), str(component.get("family", ""))]
    metadata = component.get("metadata", {})
    if isinstance(metadata, dict):
        fields.append(str(metadata.get("family", "")))
    if component.get("is_amp", False):
        return True
    pattern = r"(?:^|[^A-Z0-9])(?:G12|AMPSET|AMP_SET|AMP)(?:$|[^A-Z0-9])"
    return any(re.search(pattern, value.upper()) for value in fields)


def _eligible(components, include_amp):
    if not isinstance(components, dict) or not components:
        raise ValueError("At least one component is required")
    eligible, excluded = [], []
    for name, component in components.items():
        if not isinstance(name, str) or not isinstance(component, dict):
            raise ValueError("Components must map string names to dictionaries")
        if _is_amp(name, component) and not include_amp:
            excluded.append({"component": name, "reason": "G12 requires explicit include_amp=True"})
        else:
            eligible.append(name)
    if not eligible:
        raise ValueError("No eligible components remain after the AMP policy")
    return sorted(eligible), excluded


def _folds(inner_folds, n, y):
    if len(inner_folds) != 6:
        raise ValueError("Stack12 requires exactly six inner folds")
    seen = np.zeros(n, dtype=int)
    folds, audit = [], []
    all_rows = np.arange(n)
    for index, pair in enumerate(inner_folds):
        if isinstance(pair, dict):
            train, validation = pair["train"], pair.get("validation", pair.get("val"))
        elif hasattr(pair, "train") and hasattr(pair, "validation"):
            train, validation = pair.train, pair.validation
        else:
            train, validation = pair
        tr, va = np.asarray(train), np.asarray(validation)
        if any(a.ndim != 1 or not np.issubdtype(a.dtype, np.integer) for a in (tr, va)):
            raise ValueError("Inner fold indices must be integer positions in common core-row order")
        tr, va = tr.astype(int), va.astype(int)
        if (not len(tr) or not len(va) or len(np.unique(tr)) != len(tr) or len(np.unique(va)) != len(va)
                or np.any(tr < 0) or np.any(va < 0) or np.any(tr >= n) or np.any(va >= n)):
            raise ValueError("Invalid or duplicated inner fold indices")
        if np.intersect1d(tr, va).size or not np.array_equal(np.union1d(tr, va), all_rows):
            raise AssertionError("Each meta-training fold must be exactly the complement of its validation rows")
        seen[va] += 1
        fit_rows, score_rows = tr[np.isfinite(y[tr])], va[np.isfinite(y[va])]
        if len(fit_rows) < 2 or len(score_rows) == 0:
            raise ValueError("Every inner fold needs >=2 finite fitting labels and >=1 finite validation label")
        scale = float(np.std(y[fit_rows]))
        scale = 1. if scale < 1e-8 else scale
        folds.append((tr, va, fit_rows, score_rows, scale))
        audit.append({
            "inner_fold": index, "training_indices": tr.tolist(), "validation_indices": va.tolist(),
            "actual_finite_label_fit_indices": fit_rows.tolist(),
            "actual_finite_label_score_indices": score_rows.tolist(),
            "fit_rows_sha256": _hash_rows(fit_rows), "validation_rows_sha256": _hash_rows(va),
            "fit_excludes_validation": True, "training_label_sd": scale,
        })
    if not np.all(seen == 1):
        raise AssertionError("Six validation sets must cover every core row exactly once")
    return folds, audit


def _fit_meta(frozen, Z, y, method, penalty):
    """Fit on already-audited finite training rows only."""
    if not np.isfinite(Z).all() or not np.isfinite(y).all() or len(y) < 2:
        raise ValueError("Meta fitting rows must have complete component predictions and labels")
    if method == "nnls":
        # Use fixed NNLS with intercept; one dummy evaluation row extracts the
        # learned coefficients without ever supplying held-out truth.
        _, weights, intercepts = frozen.km.nnls_stack(
            Z[:, None, :], np.zeros((1, 1, Z.shape[1])), y[:, None])
        return weights[0], float(intercepts[0])
    if method != "ridge" or penalty not in RIDGE_PENALTIES:
        raise ValueError("Invalid stacking method or ridge penalty")
    zm, ym = Z.mean(axis=0), float(y.mean())
    X = Z - zm
    # Conventional SSE + lambda*||w||^2. Intercept is unpenalized. Predictors are
    # centered on meta-training rows but not rescaled; all are target-scale OOF.
    weights = np.linalg.solve(X.T@X + penalty*np.eye(Z.shape[1]), X.T@(y-ym))
    return weights, float(ym-zm@weights)


def _crossfit(frozen, Z, y, folds, method, penalty):
    pred = np.full(len(y), np.nan)
    losses = []
    fit_count = 0
    for tr, va, fit, score, scale in folds:
        if np.intersect1d(fit, va).size or not np.isin(fit, tr).all():
            raise AssertionError("Meta-fit rows leaked into this validation fold")
        weights, intercept = _fit_meta(frozen, Z[fit], y[fit], method, penalty)
        available = va[np.isfinite(Z[va]).all(axis=1)]
        pred[available] = intercept + Z[available]@weights
        if not np.isfinite(pred[score]).all():
            raise ValueError("Missing validation predictions on observed target rows")
        losses.append(float(np.mean(((pred[score]-y[score])/scale)**2)))
        fit_count += 1
    return dict(inner_oof=pred, mean_inner_loss=float(np.mean(losses)),
                inner_loss_per_fold=losses, meta_fits=fit_count,
                method=method, penalty=penalty)


def _score_key(result):
    return (result["mean_inner_loss"], 0 if result["method"] == "nnls" else 1,
            -float(result["penalty"] or 0.))


def combine_predictions(rt, components, y_core, inner_folds, *, minimum_improvement=.005,
                        include_amp=False, core_ids=None, outer_ids=None):
    """Choose Stack12 components/method with six-fold cross-fitted meta losses.

    components[name] contains aligned inner_oof (n_core,) and outer_pred
    (n_outer,). Optional core_ids/outer_ids in component records are checked.
    y_core is the aligned concatenation of each inner fold's evaluation labels
    (driver oof_y_eval), not labels corrected by the outer-training fit.
    The best singleton initializes forward selection; each additional component
    must improve the mean standardized held-out meta loss by >=0.5%.
    """
    if not np.isfinite(minimum_improvement) or not 0 <= minimum_improvement <= 1:
        raise ValueError("minimum_improvement must lie between zero and one")
    names, excluded = _eligible(components, include_amp)
    y = np.asarray(y_core, dtype=float)
    if y.ndim != 1 or np.isinf(y).any() or np.isfinite(y).sum() < 2:
        raise ValueError("y_core must be an aligned one-target vector with finite observed labels")
    matrices = {}
    expected_ids = None if core_ids is None else np.asarray(core_ids, dtype=str)
    if expected_ids is not None and (expected_ids.shape != y.shape or len(set(expected_ids)) != len(y)):
        raise ValueError("core_ids must be unique and match y_core")
    for name in names:
        value = np.asarray(components[name]["inner_oof"], dtype=float)
        if value.shape != y.shape:
            raise ValueError(f"Inner OOF shape mismatch for {name}")
        if not np.isfinite(value[np.isfinite(y)]).all():
            raise ValueError(f"Component {name} lacks OOF coverage on observed target rows")
        declared = components[name].get("core_ids")
        if declared is not None:
            declared = np.asarray(declared, dtype=str)
            if declared.shape != y.shape or len(set(declared)) != len(y):
                raise ValueError(f"Invalid core IDs for {name}")
            if expected_ids is None:
                expected_ids = declared.copy()
            elif not np.array_equal(declared, expected_ids):
                raise AssertionError(f"Component {name} uses a different core-row order")
        matrices[name] = value
    folds, scope_audit = _folds(inner_folds, len(y), y)
    frozen = _frozen(rt)
    cache = {}
    configuration_records = []
    total_meta_fits = 0
    configurations = [("nnls", None)] + [("ridge", p) for p in RIDGE_PENALTIES]

    def evaluate(selected):
        nonlocal total_meta_fits
        key = tuple(sorted(selected))
        if key not in cache:
            Z = np.column_stack([matrices[name] for name in key])
            results = []
            for method, penalty in configurations:
                result = _crossfit(frozen, Z, y, folds, method, penalty)
                total_meta_fits += result["meta_fits"]
                results.append(result)
                configuration_records.append({
                    "components": list(key), "method": method, "penalty": penalty,
                    "mean_inner_loss": result["mean_inner_loss"],
                    "inner_loss_per_fold": result["inner_loss_per_fold"],
                })
            cache[key] = {"best": min(results, key=_score_key), "results": results}
        return cache[key]

    selected, current, forward_order = [], None, []
    selection_records = []
    with threadpool_limits(limits=1):
        for stage in range(1, len(names)+1):
            candidates = []
            for name in names:
                if name in selected:
                    continue
                subset = sorted(selected+[name])
                best = evaluate(subset)["best"]
                improvement = None if current is None else (
                    (current["mean_inner_loss"]-best["mean_inner_loss"]) /
                    max(abs(current["mean_inner_loss"]), np.finfo(float).tiny))
                record = {
                    "stage": stage, "added_component": name, "components": subset,
                    "method": best["method"], "penalty": best["penalty"],
                    "mean_inner_loss": best["mean_inner_loss"],
                    "inner_loss_per_fold": best["inner_loss_per_fold"],
                    "relative_improvement": improvement, "chosen_at_stage": False, "accepted": False,
                }
                candidates.append((best, name, subset, record))
                selection_records.append(record)
            if not candidates:
                break
            winner = min(candidates, key=lambda c: (_score_key(c[0]), c[1]))
            best, name, subset, record = winner
            record["chosen_at_stage"] = True
            accept = (current is None or
                      (best["mean_inner_loss"] < current["mean_inner_loss"] and
                       record["relative_improvement"] >= minimum_improvement))
            record["accepted"] = accept
            if not accept:
                record["stop_reason"] = "best extra component fails the minimum relative improvement"
                break
            selected, current = subset, best
            forward_order.append(name)
        chosen_set = evaluate(selected)
        current = chosen_set["best"]
        Z = np.column_stack([matrices[name] for name in selected])
        # Read outer predictions only AFTER every selection decision is complete.
        outer_columns, n_outer = [], None
        expected_outer_ids = None if outer_ids is None else np.asarray(outer_ids, dtype=str)
        for name in selected:
            value = np.asarray(components[name]["outer_pred"], dtype=float)
            if value.ndim != 1 or not len(value) or not np.isfinite(value).all():
                raise ValueError(f"Selected component {name} has invalid outer predictions")
            if n_outer is None:
                n_outer = len(value)
            elif len(value) != n_outer:
                raise ValueError("Selected components have different outer row counts")
            declared = components[name].get("outer_ids")
            if declared is not None:
                declared = np.asarray(declared, dtype=str)
                if declared.shape != value.shape or len(set(declared)) != len(value):
                    raise ValueError("Invalid outer IDs")
                if expected_outer_ids is None:
                    expected_outer_ids = declared.copy()
                elif not np.array_equal(declared, expected_outer_ids):
                    raise AssertionError("Selected component outer row order differs")
            outer_columns.append(value)
        if expected_outer_ids is not None and expected_outer_ids.shape != (n_outer,):
            raise ValueError("outer_ids have incorrect length")
        if expected_ids is not None and expected_outer_ids is not None and set(expected_ids)&set(expected_outer_ids):
            raise AssertionError("Core training and outer evaluation IDs overlap")
        Outer = np.column_stack(outer_columns)
        actual_fit = np.flatnonzero(np.isfinite(y))
        pred_by_method, model_details, inner_oof_by_method = {}, {}, {}
        for method in ("nnls", "ridge"):
            best_method = min((v for v in chosen_set["results"] if v["method"] == method), key=_score_key)
            weights, intercept = _fit_meta(frozen, Z[actual_fit], y[actual_fit],
                                           method, best_method["penalty"])
            pred_by_method[method] = intercept + Outer@weights
            inner_oof_by_method[method] = best_method["inner_oof"]
            model_details[method] = {
                "penalty": best_method["penalty"], "weights": dict(zip(selected, weights.tolist())),
                "intercept": intercept, "mean_inner_loss": best_method["mean_inner_loss"],
                "inner_loss_per_fold": best_method["inner_loss_per_fold"],
                "refit_rows": actual_fit.tolist(),
            }
    return {
        "selected_components": selected, "candidate_pool": names,
        "forward_selection_order": forward_order,
        "method": current["method"], "penalty": current["penalty"],
        "mean_inner_loss": current["mean_inner_loss"], "inner_loss_per_fold": current["inner_loss_per_fold"],
        "outer_pred": pred_by_method[current["method"]], "inner_oof": current["inner_oof"],
        "pred_by_method": pred_by_method, "inner_oof_by_method": inner_oof_by_method,
        "fitted_meta_models": model_details, "selection_records": selection_records,
        "configuration_records": configuration_records, "excluded_components": excluded,
        "metadata": {
            "family": "Stack12", "include_amp": bool(include_amp),
            "selected_amp_components": [name for name in selected if _is_amp(name, components[name])],
            "minimum_relative_improvement": minimum_improvement,
            "forward_start": "best cross-fitted singleton; improvement threshold applies to additions",
            "score": "unweighted mean of six validation MSEs standardized by respective meta-training-label SD",
            "label_contract": "y_core is driver oof_y_eval in shared core-row order, using each inner fold's training-fitted correction; not coretrain_y_outer",
            "meta_weight_selection": "six-fold cross-fit; current validation labels never fit current meta weights",
            "implementation_interpretation": "Section 6 inner-loss component/method selection is implemented with cross-fitted meta weights, not fitting and scoring weights on the same OOF rows.",
            "remaining_inner_reuse": "Base OOF predictions were already used to tune components; cross-fitting meta weights does not create a third fully nested CV layer.",
            "ridge_penalty_convention": "sum squared residuals + lambda*sum(weights^2); intercept unpenalized; train centering only",
            "nnls": "fixed km.nnls_stack with intercept",
            "tie_break": "loss, NNLS before ridge, larger ridge penalty, lexicographic added component",
            "scope_audit": scope_audit, "crossfit_meta_fit_count": total_meta_fits,
            "all_meta_fit_rows_exclude_current_validation": True,
            "shared_core_id_order_verified": expected_ids is not None and all(
                components[name].get("core_ids") is not None for name in names),
            "component_core_id_order_not_declared": [name for name in names
                                                      if components[name].get("core_ids") is None],
            "outer_predictions_used_only_after_selection": True,
            "outer_evaluation_labels_received": False, "n_jobs": 1,
        },
    }


def auto_predictions(components, inner_losses, *, include_amp=False):
    """C3 AutoGT/AutoG: select solely from supplied standardized inner losses."""
    names, excluded = _eligible(components, include_amp)
    eligible = []
    for name in names:
        if name not in inner_losses:
            raise ValueError(f"Missing component inner loss: {name}")
        loss = inner_losses[name]
        if isinstance(loss, dict):
            loss = loss["mean_inner_loss"]
        loss = float(loss)
        if not np.isfinite(loss):
            raise ValueError(f"Nonfinite inner loss for {name}")
        eligible.append((loss, name))
    loss, name = min(eligible)
    outer = np.asarray(components[name]["outer_pred"], float)
    inner = np.asarray(components[name]["inner_oof"], float)
    if outer.ndim != 1 or not np.isfinite(outer).all() or inner.ndim != 1:
        raise ValueError("Selected Auto component predictions have invalid shapes or values")
    return {
        "selected_component": name, "candidate_pool": names,
        "inner_loss": loss, "outer_pred": outer.copy(), "inner_oof": inner.copy(),
        "excluded_components": excluded,
        "metadata": {"family": "Auto", "criterion": "minimum supplied mean standardized inner MSE",
                     "tie_break": "lexicographic component name", "include_amp": bool(include_amp),
                     "outer_predictions_used_only_after_selection": True,
                     "outer_evaluation_labels_received": False},
    }

