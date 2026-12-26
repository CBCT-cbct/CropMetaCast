"""Pure step12 estimators. Features are prepared outside this module.

Production entry point: fit_predict(family, params, X_train, y_train, X_eval,
y_eval=None, seed=0, refit_iterations=None). y_eval denotes INNER validation
labels only. Supplying y_eval together with refit_iterations is prohibited.
A1 retries restart the trial from the same seed. All returned iterations are
one-based counts, including XGBoost's converted best_iteration.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import math
import time
import numpy as np
from threadpoolctl import threadpool_limits


@dataclass(frozen=True)
class _IterationPolicy:
    initial: int
    extended: int
    patience: int

    def __post_init__(self):
        if not (0 < self.initial <= self.extended and self.patience > 0):
            raise ValueError("Invalid iteration policy")


_TREE_POLICY = _IterationPolicy(5000, 20000, 100)
_MLP_POLICY = _IterationPolicy(2000, 8000, 30)
_FAMILY_BACKENDS = {
    "T6": "lightgbm", "G6": "lightgbm",
    "T7": "xgboost", "G7": "xgboost",
    "T8": "random_forest", "G8": "random_forest",
    "T9": "extra_trees", "G9": "extra_trees",
    "T10": "mlp", "G10": "mlp", "T11": "multitask_mlp",
}


def _integer(value, name, minimum=1, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer count; round the inner median explicitly upstream")
    value = int(value)
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is outside [{minimum}, {maximum}]")
    return value


def _bounded(params, name, lo, hi, integer=False):
    value = params[name]
    if integer:
        return _integer(value, name, lo, hi)
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric")
    value = float(value)
    if not math.isfinite(value) or value < lo or (hi is not None and value > hi):
        raise ValueError(f"{name} is outside estimator domain [{lo}, {hi}]")
    return value


def _parameters(backend, supplied):
    params = dict(supplied)
    if backend == "lightgbm":
        aliases = {"feature_fraction": "colsample_bytree", "bagging_fraction": "subsample",
                   "bagging_freq": "subsample_freq", "lambda_l1": "reg_alpha", "lambda_l2": "reg_lambda"}
        defaults = dict(learning_rate=0.05, num_leaves=31, max_depth=-1, min_child_samples=20,
                        colsample_bytree=0.8, subsample=1.0, subsample_freq=0,
                        reg_alpha=1e-8, reg_lambda=1e-8, min_gain_to_split=0.0)
        # The tuner enforces locked INITIAL ranges and authorized expansions.
        # This backend validates physical domains, so valid expanded ranges work.
        bounds = {"learning_rate": (np.finfo(float).tiny, None), "num_leaves": (2, None), "min_child_samples": (1, None),
                  "colsample_bytree": (np.finfo(float).tiny, 1.), "subsample": (np.finfo(float).tiny, 1.0),
                  "reg_alpha": (0, None), "reg_lambda": (0, None), "min_gain_to_split": (0, None)}
        integer_names = {"num_leaves", "min_child_samples"}
        choices = {"max_depth": {-1, 2, 3, 4, 5, 6, 7, 8}, "subsample_freq": {0, 1, 5}}
    elif backend == "xgboost":
        aliases = {"eta": "learning_rate", "lambda": "reg_lambda", "alpha": "reg_alpha"}
        defaults = dict(learning_rate=.05, max_depth=3, min_child_weight=1,
                        subsample=1., colsample_bytree=.8, reg_lambda=1., reg_alpha=1e-8, gamma=0.)
        bounds = {"learning_rate": (np.finfo(float).tiny, None), "max_depth": (1, None), "min_child_weight": (0, None),
                  "subsample": (np.finfo(float).tiny, 1.), "colsample_bytree": (np.finfo(float).tiny, 1.),
                  "reg_lambda": (0, None), "reg_alpha": (0, None), "gamma": (0, None)}
        integer_names = {"max_depth"}
        choices = {}
    elif backend in ("random_forest", "extra_trees"):
        aliases = {}
        defaults = dict(max_features=.3, min_samples_leaf=1, max_depth=None, bootstrap=True, max_samples=1.)
        bounds, integer_names = {}, set()
        choices = {"max_features": {.001, .005, .01, .05, .1, .3, "sqrt"},
                   "min_samples_leaf": {1, 2, 3, 5, 10, 20}, "max_depth": {None, 5, 10, 20},
                   "bootstrap": {True, False}}
    else:
        aliases = {}
        defaults = dict(layers=2, width=64, dropout=.1, weight_decay=.01, learning_rate=.001, batch_size=32)
        bounds = {"layers": (1, None), "width": (1, None), "dropout": (0, 1. - np.finfo(float).eps),
                  "weight_decay": (0, None), "learning_rate": (np.finfo(float).tiny, None)}
        integer_names = {"layers", "width"}
        choices = {"batch_size": {16, 32, 64}}
    for alias, official in aliases.items():
        if alias in params:
            if official in params:
                raise ValueError(f"Specify only one of {alias} and {official}")
            params[official] = params.pop(alias)
    unknown = set(params) - set(defaults)
    if unknown:
        raise ValueError(f"Unsupported or protected parameters: {sorted(unknown)}; preprocessing belongs outside this backend")
    defaults.update(params)
    params = defaults
    for name, (lo, hi) in bounds.items():
        params[name] = _bounded(params, name, lo, hi, name in integer_names)
    for name, values in choices.items():
        if params[name] not in values:
            raise ValueError(f"{name} is outside the locked choices: {params[name]!r}")
    if backend in ("random_forest", "extra_trees"):
        if not isinstance(params["bootstrap"], (bool, np.bool_)):
            raise ValueError("bootstrap must be boolean")
        if not params["bootstrap"]:
            if "max_samples" in supplied and supplied["max_samples"] is not None:
                raise ValueError("max_samples is applicable only when bootstrap=True")
            params["max_samples"] = None
        elif params["max_samples"] not in {.5, .7, 1.}:
            raise ValueError("max_samples must be 0.5, 0.7 or 1.0 when bootstrap=True")
    return params


def _arrays(X_train, y_train, X_eval, y_eval, multitask, mlp):
    X = np.asarray(X_train, dtype=np.float32)
    V = np.asarray(X_eval, dtype=np.float32)
    if X.ndim != 2 or V.ndim != 2 or X.shape[1] != V.shape[1] or min(X.shape) < 1 or len(V) < 1:
        raise ValueError("Features must be nonempty 2D arrays with matching columns")
    if np.isinf(X).any() or np.isinf(V).any():
        raise ValueError("Infinite feature values are invalid")
    if mlp and (not np.isfinite(X).all() or not np.isfinite(V).all()):
        raise ValueError("MLP feature imputation must be fitted on training rows by the caller")
    y = np.asarray(y_train, dtype=np.float64)
    expected_ndim = 2 if multitask else 1
    if y.ndim != expected_ndim or len(y) != len(X) or np.isinf(y).any():
        raise ValueError("y_train shape or values do not match the model family")
    if multitask and y.shape[1] < 2:
        raise ValueError("T11 requires multiple target columns")
    Y = y if multitask else y[:, None]
    if np.any(np.isfinite(Y).sum(axis=0) == 0):
        raise ValueError("Every target needs at least one observed training label")
    keep = np.isfinite(Y).any(axis=1)
    X, y = np.ascontiguousarray(X[keep]), y[keep]
    ve = None
    if y_eval is not None:
        ve = np.asarray(y_eval, dtype=np.float64)
        if ve.ndim != expected_ndim or len(ve) != len(V) or np.isinf(ve).any():
            raise ValueError("Inner validation labels have invalid shape or values")
        if multitask and ve.shape[1] != y.shape[1]:
            raise ValueError("Inner validation targets differ from training targets")
        Vy = ve if multitask else ve[:, None]
        if np.any(np.isfinite(Vy).sum(axis=0) == 0):
            raise ValueError("Each target requires observed inner validation labels for early stopping")
    return X, y, np.ascontiguousarray(V), ve, int((~keep).sum())


def _iteration_runs(run_once, policy, refit_iterations):
    """A1 state machine; run_once receives cap and whether to use inner labels."""
    if refit_iterations is not None:
        count = _integer(refit_iterations, "refit_iterations", 1, policy.extended)
        result = run_once(count, False)
        result["edge_unresolved"] = False
        result["metadata"]["iteration_attempts"] = [{"cap": count, "best_iteration": count, "mode": "outer_refit"}]
        result["metadata"]["a1_extended"] = False
        result["metadata"]["inner_edge_status_not_reassessed_during_refit"] = True
        return result
    attempts = []
    for cap in (policy.initial, policy.extended):
        result = run_once(cap, True)
        best = int(result["best_iteration"])
        if not 1 <= best <= cap:
            raise RuntimeError("Estimator returned an invalid one-based best iteration")
        attempts.append({"cap": cap, "best_iteration": best, "mode": "inner_validation"})
        if best < cap or cap == policy.extended:
            break
    result["edge_unresolved"] = bool(result["best_iteration"] == policy.extended)
    result["metadata"]["iteration_attempts"] = attempts
    result["metadata"]["a1_extended"] = len(attempts) == 2
    result["metadata"]["early_stopping_patience"] = policy.patience
    return result


def _fit_boost(backend, params, X, y, V, ve, seed, cap, early, patience):
    fit_kwargs = {}
    if backend == "lightgbm":
        import lightgbm as lgb
        model = lgb.LGBMRegressor(
            **params, n_estimators=cap, objective="regression", n_jobs=1,
            random_state=seed, verbosity=-1, deterministic=True, force_col_wise=True)
        if early:
            valid = np.isfinite(ve)
            fit_kwargs = dict(eval_set=[(V[valid], ve[valid])], eval_metric="l2",
                              callbacks=[lgb.early_stopping(patience, first_metric_only=True, verbose=False)])
        model.fit(X, y, **fit_kwargs)
        best = int(model.best_iteration_) if early else cap
        pred = model.predict(V, num_iteration=best)
        fitted = int(model.booster_.current_iteration())
        version = lgb.__version__
    else:
        import xgboost as xgb
        model_kwargs = dict(params, n_estimators=cap, objective="reg:squarederror", eval_metric="rmse",
                            n_jobs=1, random_state=seed, tree_method="hist", device="cpu", verbosity=0)
        if early:
            model_kwargs["early_stopping_rounds"] = patience
            valid = np.isfinite(ve)
            fit_kwargs = dict(eval_set=[(V[valid], ve[valid])], verbose=False)
        model = xgb.XGBRegressor(**model_kwargs)
        model.fit(X, y, **fit_kwargs)
        best = int(model.best_iteration) + 1 if early else cap
        pred = model.predict(V, iteration_range=(0, best))
        fitted = int(model.get_booster().num_boosted_rounds())
        version = xgb.__version__
    return {"prediction": np.asarray(pred, dtype=np.float64), "best_iteration": best,
            "metadata": {"library_version": version, "fitted_iterations": fitted,
                         "evaluation_labels_used": bool(early), "best_iteration_is_one_based": True}}


def _fit_forest(backend, params, X, y, V, seed):
    import sklearn
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    cls = RandomForestRegressor if backend == "random_forest" else ExtraTreesRegressor
    model = cls(**params, n_estimators=500, n_jobs=1, random_state=seed)
    model.fit(X, y)
    return {"prediction": np.asarray(model.predict(V), dtype=np.float64), "best_iteration": 500,
            "edge_unresolved": False,
            "metadata": {"library_version": sklearn.__version__, "fitted_iterations": 500,
                         "evaluation_labels_used": False, "fixed_tree_count": 500}}


def _fit_mlp(params, X, y, V, ve, seed, cap, early, patience, multitask):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError as exc:
            raise RuntimeError("Torch interop threads must be configured to one before training") from exc
    Y = y if multitask else y[:, None]
    means = np.nanmean(Y, axis=0)
    scales = np.nanstd(Y, axis=0)
    scales = np.where(scales < 1e-8, 1., scales)
    mask = np.isfinite(Y)
    ys = np.where(mask, (Y - means) / scales, 0.).astype(np.float32)
    xt = torch.from_numpy(X)
    yt = torch.from_numpy(ys)
    mt = torch.from_numpy(mask)
    vt = torch.from_numpy(V)
    yvt, mvt = None, None
    if early:
        Ye = ve if multitask else ve[:, None]
        validmask = np.isfinite(Ye)
        yvt = torch.from_numpy(np.where(validmask, (Ye - means) / scales, 0.).astype(np.float32))
        mvt = torch.from_numpy(validmask)

    def masked_loss(pred, target, observed):
        # Sum of per-target standardized MSE; missing labels contribute no loss.
        counts = observed.sum(dim=0)
        squared = (pred - target).square() * observed
        return (squared.sum(dim=0) / counts.clamp(min=1)).sum()

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        layers = []
        width_in = X.shape[1]
        for _ in range(params["layers"]):
            layers.extend([nn.Linear(width_in, params["width"]), nn.ReLU(), nn.Dropout(params["dropout"])])
            width_in = params["width"]
        layers.append(nn.Linear(width_in, Y.shape[1]))
        model = nn.Sequential(*layers).to("cpu")
        optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"],
                                      weight_decay=params["weight_decay"])
        best_loss, best_epoch, bad_epochs, best_state = math.inf, cap, 0, None
        trace = []
        for epoch in range(1, cap + 1):
            model.train()
            order = rng.permutation(len(X))
            for start in range(0, len(X), params["batch_size"]):
                batch = torch.from_numpy(order[start:start + params["batch_size"]])
                optimizer.zero_grad(set_to_none=True)
                loss = masked_loss(model(xt[batch]), yt[batch], mt[batch])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite MLP training loss")
                loss.backward()
                optimizer.step()
            if early:
                model.eval()
                with torch.no_grad():
                    val_loss = float(masked_loss(model(vt), yvt, mvt).item())
                if not math.isfinite(val_loss):
                    raise FloatingPointError("Nonfinite MLP validation loss")
                trace.append(val_loss)
                if val_loss < best_loss:
                    best_loss, best_epoch, bad_epochs = val_loss, epoch, 0
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    bad_epochs += 1
                if bad_epochs >= patience:
                    break
        if early:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            prediction = model(vt).numpy().astype(np.float64) * scales + means
    if not multitask:
        prediction = prediction[:, 0]
    return {"prediction": prediction, "best_iteration": best_epoch if early else cap,
            "metadata": {"library_version": torch.__version__, "device": "cpu",
                         "activation": "ReLU", "optimizer": "AdamW",
                         "fitted_iterations": epoch, "evaluation_labels_used": bool(early),
                         "target_means_train_only": means.tolist(), "target_scales_train_only": scales.tolist(),
                         "training_observation_counts": mask.sum(axis=0).tolist(),
                         "loss": "sum of per-target standardized MSE with NaN mask",
                         "validation_loss_by_epoch": trace,
                         "best_inner_loss": best_loss if early else None,
                         "torch_num_threads": torch.get_num_threads(),
                         "torch_num_interop_threads": torch.get_num_interop_threads()}}


def _fit_predict_impl(family, params, X_train, y_train, X_eval, y_eval=None, seed=0,
                      refit_iterations=None, *, _policy=None):
    # Check mode before coercing arrays: refit must never read supplied evaluation labels.
    if y_eval is not None and refit_iterations is not None:
        raise ValueError("Outer refit prohibits y_eval; pass only median inner best iteration")
    family = str(family).split()[0].upper()
    if family not in _FAMILY_BACKENDS:
        raise ValueError(f"Unsupported family {family}")
    backend = _FAMILY_BACKENDS[family]
    iterative = backend in {"lightgbm", "xgboost", "mlp", "multitask_mlp"}
    if iterative and y_eval is None and refit_iterations is None:
        raise ValueError("Outer refit requires refit_iterations; inner tuning requires y_eval")
    if not iterative and refit_iterations is not None and _integer(refit_iterations, "refit_iterations") != 500:
        raise ValueError("RF/ET use exactly 500 trees")
    seed = _integer(seed, "seed", 0, 2**32 - 1)
    effective_params = _parameters(backend, params)
    mlp = backend in {"mlp", "multitask_mlp"}
    multitask = backend == "multitask_mlp"
    X, y, V, ve, missing_rows = _arrays(X_train, y_train, X_eval, y_eval, multitask, mlp)
    # Tree models support only one target and require finite training labels.
    if not mlp and not np.isfinite(y).all():
        raise ValueError("Nonfinite tree training labels remained after masking")
    policy = _policy if _policy is not None else (_MLP_POLICY if mlp else _TREE_POLICY)
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        if backend in {"random_forest", "extra_trees"}:
            result = _fit_forest(backend, effective_params, X, y, V, seed)
        elif mlp:
            result = _iteration_runs(
                lambda cap, early: _fit_mlp(effective_params, X, y, V, ve, seed, cap, early, policy.patience, multitask),
                policy, refit_iterations)
        else:
            result = _iteration_runs(
                lambda cap, early: _fit_boost(backend, effective_params, X, y, V, ve, seed, cap, early, policy.patience),
                policy, refit_iterations)
    expected_shape = (len(V), y.shape[1]) if multitask else (len(V),)
    if result["prediction"].shape != expected_shape or not np.isfinite(result["prediction"]).all():
        raise FloatingPointError("Estimator produced nonfinite predictions or an invalid shape")
    result["metadata"].update({
        "family": family, "backend": backend, "seed": seed, "effective_params": effective_params,
        "mode": "inner_validation" if y_eval is not None else "outer_refit",
        "n_training_rows_used": len(X), "n_training_rows_dropped_all_labels_missing": missing_rows,
        "n_evaluation_rows": len(V), "n_features": X.shape[1],
        "n_jobs": 1, "seconds": time.perf_counter() - started,
        "initial_search_ranges_and_extensions_enforced_by_caller": True,
        "production_iteration_policy": _policy is None,
        "outer_test_labels_received": False if y_eval is None else "caller declares supplied labels are inner validation only",
    })
    return result


def fit_predict(family, params, X_train, y_train, X_eval, y_eval=None, seed=0, refit_iterations=None):
    """Fit one locked model family; return predictions in original target units.

    T6/G6: LightGBM; T7/G7: XGBoost hist; T8/G8: random forest;
    T9/G9: extra trees; T10/G10: single-target MLP; T11: multi-target MLP.
    y_eval is exclusively for inner validation. Outer refit requires a positive
    integer refit_iterations for boosting/MLP and forbids evaluation labels.
    RF/ET always use 500 trees, and do not consume y_eval during fitting.
    """
    return _fit_predict_impl(family, params, X_train, y_train, X_eval, y_eval,
                             seed, refit_iterations)


def versions():
    result = {}
    for name in ("numpy", "scipy", "scikit-learn", "lightgbm", "xgboost", "torch"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            if name != "xgboost":
                raise
            result[name] = importlib.metadata.version("xgboost-cpu")
            result["xgboost_distribution"] = "xgboost-cpu"
    return result

