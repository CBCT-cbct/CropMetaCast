"""Interval calibration on residuals of the outer relatedness-based cross-validation, with coverage on the left-out folds."""
from __future__ import annotations
import math
import numpy as np


def finite_sample_quantile(residuals, level=0.9):
    values = np.asarray(residuals, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values) or not 0 < level < 1:
        raise ValueError("Calibration residuals are empty or the interval level is invalid.")
    rank = min(len(values), math.ceil((len(values) + 1) * level))
    return float(np.partition(values, rank - 1)[rank - 1])


def calibrate(frame, source, level=0.9):
    """Only outer-test rows enter calibration; each tested fold is excluded."""
    rows = frame.loc[frame.role.eq("test")].copy()
    rows = rows[np.isfinite(rows.pred) & np.isfinite(rows.y_eval)]
    if rows.empty or rows.line.duplicated().any():
        raise ValueError("Calibration must contain unique outer-fold test predictions for each line.")
    residual = np.abs(rows.y_eval.to_numpy() - rows.pred.to_numpy())
    labels = rows.outer_fold.to_numpy()
    if len(np.unique(labels)) < 2:
        raise ValueError("Cross-calibration requires at least two outer folds.")
    folds, covered = [], np.zeros(len(rows), bool)
    for fold in sorted(np.unique(labels)):
        testing = labels == fold
        radius = finite_sample_quantile(residual[~testing], level)
        covered[testing] = residual[testing] <= radius
        folds.append(dict(fold=int(fold), n_test=int(testing.sum()),
                          n_calibration=int((~testing).sum()), q90=radius,
                          coverage=float(covered[testing].mean())))
    q = finite_sample_quantile(residual, level)
    return dict(level=level, q90=q, n=int(len(rows)), source=source,
                coverage=float(covered.mean()), folds=folds,
                calibration_coverage=float((residual <= q).mean()),
                method="genetic_outer_OOF_absolute_residual_order_statistic",
                coverage_method="leave_one_outer_fold_out_residual_calibration",
                limitation="Calibrated on residuals of the outer relatedness-based cross-validation; because the training sets of the folds overlap, the coverage of a split-conformal interval is not guaranteed for a finite sample.")


def get_calibration(card_or_id):
    from .registry import get_card
    card = get_card(card_or_id) if isinstance(card_or_id, str) else card_or_id
    return card["conformal"]


def intervals(predictions, card_or_id):
    q = get_calibration(card_or_id)["q90"]
    p = np.asarray(predictions, dtype=float)
    return p - q, p + q
