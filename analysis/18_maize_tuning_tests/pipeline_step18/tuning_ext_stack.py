"""Locked stacking rules; fitting criteria stay in memory (erratum E2).

Run calls into step12 exclusively in E-R12 on compute-host. Public fitting
outputs contain predictions, weights, configurations and guard events only.
``MetaFit.loss`` is a transient fitting criterion: never serialize or log it.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

GUARD_RATIO = 1e-4
KKT_TOL = 1e-8


def _frozen(rt):
    from tuning_combine import _frozen as frozen
    return frozen(rt)


def _arrays(Z, outer, y):
    Z, outer, y = np.asarray(Z, float), np.asarray(outer, float), np.asarray(y, float)
    if Z.ndim != 2 or outer.ndim != 2 or y.ndim != 1:
        raise ValueError("Use one-target matrices and a one-dimensional label vector")
    if len(Z) != len(y) or Z.shape[1] != outer.shape[1] or Z.shape[1] == 0:
        raise ValueError("Inconsistent or empty component matrices")
    if np.isinf(Z).any() or np.isinf(y).any() or not np.isfinite(outer).all():
        raise ValueError("Infinite fitting values or nonfinite outer predictions")
    mask = np.isfinite(y) & np.isfinite(Z).all(axis=1)
    if mask.sum() < 2:
        raise ValueError("At least two complete fitting rows are required")
    return Z, outer, y, mask


def simplex_kkt(Z, y, weights):
    """Absolute KKT residuals for centred simplex least squares (no SSE output)."""
    Z, y, w = np.asarray(Z, float), np.asarray(y, float), np.asarray(weights, float)
    X, yc = Z-Z.mean(axis=0), y-y.mean()
    gradient = X.T@(X@w-yc)
    support = w > 1e-12
    if not support.any():
        raise ValueError("Simplex weights have empty support")
    lagrange = -float(np.mean(gradient[support]))
    reduced = gradient+lagrange
    return {
        "primal": max(abs(float(w.sum())-1.), max(0., -float(w.min()))),
        "stationarity": float(np.max(np.abs(reduced[support]))),
        "dual": max(0., -float(reduced[~support].min())) if (~support).any() else 0.,
        "complementarity": float(np.max(np.abs(w*reduced))),
    }


def _simplex_weights(Z, y):
    """Primal active-set QP with exact equality solves and checked KKT stop."""
    X, yc = Z-Z.mean(axis=0), y-y.mean()
    Q, c = X.T@X, X.T@yc
    n = Z.shape[1]
    # The best vertex provides a deterministic feasible start.
    first = int(np.argmin(np.diag(Q)-2*c))
    w = np.zeros(n)
    w[first] = 1.
    active = [first]
    for _ in range(max(100, 20*n*n)):
        A = np.asarray(sorted(active), int)
        K = np.empty((len(A)+1, len(A)+1))
        K[:-1, :-1] = Q[np.ix_(A, A)]
        K[:-1, -1] = 1.
        K[-1, :-1] = 1.
        K[-1, -1] = 0.
        rhs = np.r_[c[A], 1.]
        try:
            answer = np.linalg.solve(K, rhs)
        except np.linalg.LinAlgError:
            answer = np.linalg.lstsq(K, rhs, rcond=None)[0]
        candidate = np.zeros(n)
        candidate[A] = answer[:-1]
        negative = A[candidate[A] < -1e-12]
        if len(negative):
            direction = candidate-w
            alpha = min(float(-w[j]/direction[j]) for j in negative if direction[j] < 0)
            w = w+alpha*direction
            leaving = [j for j in A if w[j] <= 1e-12]
            for j in leaving:
                w[j] = 0.
                active.remove(int(j))
            if not active:
                raise ArithmeticError("Active-set simplex lost all feasible weights")
            continue
        w = candidate
        w[np.abs(w) <= 1e-14] = 0.
        if np.any(w < 0):
            w = np.maximum(w, 0.)
        w /= w.sum()
        active = list(np.flatnonzero(w > 1e-12))
        gradient = Q@w-c
        lagrange = -float(np.mean(gradient[active]))
        inactive = [j for j in range(n) if j not in active]
        violating = [j for j in inactive if gradient[j]+lagrange < -KKT_TOL]
        if violating:
            active.append(min(violating, key=lambda j: (gradient[j]+lagrange, j)))
            continue
        if max(simplex_kkt(Z, y, w).values()) > KKT_TOL:
            raise ArithmeticError("Simplex active-set result fails fixed 1e-8 KKT tolerance")
        return w
    raise ArithmeticError("Simplex active-set solver did not converge")


def fit_stack(rt, Z, outer, y, *, method="nnls", component_names=None,
              guard_events=None, context=None):
    """Fit guarded NNLS/convex stack; never accepts outer evaluation labels.

    Guard scope is exactly the complete fitting rows, independently at each
    meta fit. The event list is returned and optionally appended to a caller
    collection; callers persist it with ``write_guard_events``.
    """
    if method not in ("nnls", "convex"):
        raise ValueError("The step18 stacker is nnls or convex")
    Z, outer, y, mask = _arrays(Z, outer, y)
    names = list(component_names or [str(j) for j in range(Z.shape[1])])
    if len(names) != Z.shape[1] or len(set(names)) != len(names):
        raise ValueError("Component names must be unique and match matrix columns")
    train, truth = Z[mask], y[mask]
    threshold = GUARD_RATIO*float(np.std(truth))
    excluded = np.std(train, axis=0) <= threshold
    kept = np.flatnonzero(~excluded)
    events = []
    for index in np.flatnonzero(excluded):
        # Do not include fitting losses, SDs or target summaries in this log.
        event = {"context": str(context or ""), "method": method,
                 "component": names[index], "n_fit": int(mask.sum()),
                 "reason": "component_sd_le_1e-4_label_sd",
                 "all_degenerate": bool(excluded.all())}
        events.append(event)
    if guard_events is not None:
        guard_events.extend(events)
    w = np.zeros(Z.shape[1])
    if not len(kept):
        intercept = float(truth.mean())
        pred = np.full(len(outer), intercept)
    elif method == "nnls":
        # This is the fixed implementation, including its centring/order.
        # Do not use advanced column indexing when every component survives:
        # it changes the outer matrix's layout and can change GEMV rounding.
        # The unguarded path must preserve the exact fixed call's strides.
        if len(kept) == Z.shape[1]:
            fit_matrix, outer_matrix = train, outer
        else:
            fit_matrix = np.ascontiguousarray(train[:, kept])
            outer_matrix = np.ascontiguousarray(outer[:, kept])
        pred2, weights2, intercepts = _frozen(rt).km.nnls_stack(
            fit_matrix[:, None, :], outer_matrix[:, None, :], truth[:, None])
        pred = pred2[:, 0]
        w[kept], intercept = weights2[0], float(intercepts[0])
    else:
        w[kept] = _simplex_weights(train[:, kept], truth)
        intercept = float(truth.mean()-train[:, kept].mean(axis=0)@w[kept])
        pred = intercept+outer[:, kept]@w[kept]
    return {"outer_pred": pred, "weights": w, "intercept": intercept,
            "component_names": names, "method": method,
            "excluded_components": [names[j] for j in np.flatnonzero(excluded)],
            "guard_events": events, "n_nonzero": int(np.count_nonzero(w)),
            "max_weight": float(w.max()), "large_weight": bool(w.max() > 3.)}


@dataclass(repr=False)
class MetaFit:
    """Ephemeral fitting object. Never serialize its loss or fold_losses."""
    inner_oof: np.ndarray
    loss: float = field(repr=False)
    fold_losses: tuple = field(repr=False)
    guard_events: list = field(default_factory=list)
    method: str = "nnls"

    def __repr__(self):
        return f"MetaFit(method={self.method!r}, criteria='in-memory only')"

    def predictions_only(self):
        return {"inner_oof": self.inner_oof, "method": self.method,
                "guard_events": self.guard_events}


def meta_crossfit(rt, Z, y, inner_folds, *, method="nnls", component_names=None,
                  guard_events=None, context=None):
    """Fixed six-fold arithmetic with the per-fit degeneracy guard."""
    from tuning_combine import _folds
    Z, y = np.asarray(Z, float), np.asarray(y, float)
    if Z.ndim != 2 or y.ndim != 1 or len(Z) != len(y):
        raise ValueError("Invalid meta matrices")
    if not np.isfinite(Z[np.isfinite(y)]).all():
        raise ValueError("All observed core labels require complete component predictions")
    folds, _ = _folds(inner_folds, len(y), y)
    pred, losses, events = np.full(len(y), np.nan), [], []
    for index, (tr, va, fit, score, scale) in enumerate(folds):
        if np.intersect1d(fit, va).size or not np.isin(fit, tr).all():
            raise AssertionError("Meta fitting rows overlap validation rows")
        fitted = fit_stack(rt, Z[fit], np.zeros((1, Z.shape[1])), y[fit],
                           method=method, component_names=component_names,
                           guard_events=events, context=f"{context or ''}:meta{index}")
        available = va[np.isfinite(Z[va]).all(axis=1)]
        # Keep the fixed _crossfit evaluation arithmetic exactly.
        pred[available] = fitted["intercept"]+Z[available]@fitted["weights"]
        if not np.isfinite(pred[score]).all():
            raise ValueError("Missing meta-validation predictions")
        losses.append(float(np.mean(((pred[score]-y[score])/scale)**2)))
    if guard_events is not None:
        guard_events.extend(events)
    return MetaFit(pred, float(np.mean(losses)), tuple(losses), events, method)


def select_modules(start_modules, candidates, resolve_components: Callable,
                   evaluate: Callable, *, direction="forward", fixed_modules=(),
                   minimum_improvement=.005):
    """Select modules using transient meta criteria; return no loss summaries.

    ``resolve_components(tuple(modules))`` must apply the registry's L2 switch
    to ALL G-type components. ``evaluate(tuple(components))`` returns MetaFit or
    a scalar fitting criterion. It must use only core-row OOF labels.
    """
    if direction not in ("forward", "backward") or minimum_improvement != .005:
        raise ValueError("Use the fixed forward/backward 0.5% rule")
    selected, candidates, fixed = set(start_modules), set(candidates), set(fixed_modules)
    if "M_L3" in candidates or candidates & fixed:
        raise ValueError("M_L3 and fixed baseline modules cannot be selection candidates")
    if not fixed <= selected:
        raise ValueError("All fixed modules must be present initially")
    cache = {}

    def criterion(modules):
        components = tuple(sorted(resolve_components(tuple(sorted(modules)))))
        if len(set(components)) != len(components) or not components:
            raise ValueError("Resolved components must be nonempty and unique")
        if components not in cache:
            result = evaluate(components)
            value = result.loss if isinstance(result, MetaFit) else float(result)
            if not np.isfinite(value) or value < 0:
                raise ValueError("Invalid in-memory fitting criterion")
            cache[components] = value
        return cache[components], components

    current, components = criterion(selected)
    steps = []
    while True:
        choices = sorted(candidates-selected if direction == "forward" else candidates & selected)
        if not choices:
            break
        proposals = []
        for module in choices:
            proposed = selected | {module} if direction == "forward" else selected-{module}
            value, resolved = criterion(proposed)
            proposals.append((value, len(resolved), module, proposed, resolved))
        value, _, module, proposed, resolved = min(proposals, key=lambda item: item[:3])
        denominator = max(abs(current), np.finfo(float).tiny)
        accept = ((current-value)/denominator >= minimum_improvement if direction == "forward"
                  else (value-current)/denominator < minimum_improvement)
        steps.append({"step": len(steps)+1, "direction": direction, "module": module,
                      "accepted": bool(accept), "components": list(resolved),
                      "modules": sorted(proposed)})
        if not accept:
            break
        selected, components, current = proposed, resolved, value
    return {"modules": sorted(selected), "components": list(components), "steps": steps,
            "direction": direction, "criterion_persistence": "forbidden_by_E2"}


def c2_predictions(rt, components, y_core, inner_folds, **kwargs):
    """Direct fixed C2 call, allowlisting fitting outputs and discarding losses."""
    from tuning_combine import combine_predictions
    raw = combine_predictions(rt, components, y_core, inner_folds, **kwargs)
    names = ("selected_components", "candidate_pool", "forward_selection_order", "method",
             "penalty", "outer_pred", "inner_oof", "pred_by_method", "inner_oof_by_method",
             "excluded_components")
    clean = {name: raw[name] for name in names}
    clean["fitted_meta_models"] = {
        method: {name: details[name] for name in ("penalty", "weights", "intercept", "refit_rows")}
        for method, details in raw["fitted_meta_models"].items()}
    clean["metadata"] = {name: raw["metadata"][name] for name in (
        "family", "include_amp", "selected_amp_components", "minimum_relative_improvement",
        "all_meta_fit_rows_exclude_current_validation", "shared_core_id_order_verified",
        "outer_predictions_used_only_after_selection", "outer_evaluation_labels_received", "n_jobs")}
    del raw
    return clean


def write_guard_events(path, events):
    """Append every trigger; contains no label or performance summaries."""
    from tuning_ext_common import safe_path
    path = safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.exists() or path.stat().st_size == 0
    fields = ("context", "method", "component", "n_fit", "reason", "all_degenerate")
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if header:
            writer.writeheader()
        writer.writerows(events)
