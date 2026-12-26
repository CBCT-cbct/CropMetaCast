"""Training-fitted centering, trace scaling, and masked scalar kernel Ridge.

No sample splitting, label selection, or evaluation-label access lives here.
The centered product is the Gram matrix of centered cross-omics products.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh


@dataclass
class CenterScale:
    train_column_mean: np.ndarray
    train_grand_mean: float
    trace_scale: float

    def cross(self, cross: np.ndarray) -> np.ndarray:
        cross = np.asarray(cross, dtype=np.float64)
        if cross.ndim != 2 or cross.shape[1] != len(self.train_column_mean):
            raise ValueError("Cross-kernel does not match the training columns")
        if not np.isfinite(cross).all():
            raise ValueError("Nonfinite cross-kernel")
        # A row mean against training samples is not a mean over held-out rows.
        return (cross - cross.mean(axis=1, keepdims=True)
                - self.train_column_mean[None, :] + self.train_grand_mean) / self.trace_scale


def center_trace(train: np.ndarray, cross: np.ndarray):
    train = np.asarray(train, dtype=np.float64)
    if train.ndim != 2 or train.shape[0] != train.shape[1] or len(train) < 2:
        raise ValueError("A square training Gram matrix is required")
    if not np.isfinite(train).all() or not np.allclose(train, train.T, rtol=1e-10, atol=1e-10):
        raise ValueError("Training Gram matrix must be finite and symmetric")
    mean = train.mean(axis=0)
    grand = float(train.mean())
    centered = train - mean[None, :] - mean[:, None] + grand
    scale = float(np.trace(centered) / len(train))
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("Degenerate centered training kernel")
    state = CenterScale(mean, grand, scale)
    return centered / scale, state.cross(cross), state


def product_kernel(first, second):
    """Both inputs are (training Gram, evaluation-by-training Gram)."""
    return center_trace(first[0] * second[0], first[1] * second[1])


def masked_ridge(train, cross, y, alpha_fractions):
    """Ridge with an unpenalized intercept and the existing alpha/n convention.

    n is the number of covariate training rows, including rows with missing y,
    matching pca4_models.ridge_grid. Only finite labels enter the solve.
    """
    train = np.asarray(train, dtype=np.float64)
    cross = np.asarray(cross, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    fractions = np.asarray(alpha_fractions, dtype=np.float64)
    if y.ndim != 1 or train.shape != (len(y), len(y)) or cross.shape[1] != len(y):
        raise ValueError("Kernel rows and scalar labels disagree")
    if not np.isfinite(train).all() or not np.isfinite(cross).all() or np.isinf(y).any():
        raise ValueError("Nonfinite input, other than missing labels")
    if fractions.ndim != 1 or not np.isfinite(fractions).all() or (fractions <= 0).any():
        raise ValueError("Regularization fractions must be finite and positive")
    mask = np.isfinite(y)
    if mask.sum() < 2:
        raise ValueError("At least two finite training labels are required")
    k = train[np.ix_(mask, mask)]
    mean = k.mean(axis=0)
    grand = float(k.mean())
    centered = k - mean[None, :] - mean[:, None] + grand
    evaluation = cross[:, mask]
    evaluation = evaluation - evaluation.mean(axis=1, keepdims=True) - mean[None, :] + grand
    values, vectors = eigh(centered, check_finite=False)
    tolerance = 1e-9 * max(1., float(np.max(np.abs(values))))
    if values.min() < -tolerance:
        raise ValueError("Materially indefinite training kernel")
    values = np.maximum(values, 0.)
    y_mean = float(y[mask].mean())
    projected = vectors.T @ (y[mask] - y_mean)
    duals = vectors @ (projected[:, None] / (values[:, None] + len(y) * fractions[None, :]))
    predictions = (y_mean + evaluation @ duals).T
    state = {"mask": mask, "training_label_mean": y_mean,
             "train_column_mean": mean, "train_grand_mean": grand,
             "alpha_fractions": fractions, "duals": duals,
             "penalty_n_covariate_rows": len(y),
             "effective_df": 1. + np.sum(values[:, None] / (values[:, None] + len(y) * fractions[None, :]), axis=0)}
    return predictions, state


def predict_ridge(cross, state, alpha_index=0):
    k = np.asarray(cross, dtype=np.float64)[:, state["mask"]]
    k = (k - k.mean(axis=1, keepdims=True) - state["train_column_mean"][None, :]
         + state["train_grand_mean"])
    return state["training_label_mean"] + k @ state["duals"][:, alpha_index]


def kernel_diagnostics(k, cross):
    k = np.asarray(k, dtype=np.float64)
    values = np.maximum(np.linalg.eigvalsh(k), 0.)
    off = k[~np.eye(len(k), dtype=bool)]
    total = float(values.sum())
    probabilities = values[values > 0] / total
    return {"n_train": len(k), "mean_diagonal": float(np.diag(k).mean()),
        "off_diagonal_rms": float(np.sqrt(np.mean(off ** 2))),
        "cross_rms": float(np.sqrt(np.mean(np.asarray(cross) ** 2))),
        "largest_eigenvalue_fraction": float(values.max() / total),
        "participation_rank": float(total ** 2 / np.sum(values ** 2)),
        "entropy_effective_rank": float(np.exp(-np.sum(probabilities * np.log(probabilities))))}
