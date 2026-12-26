"""Self-contained leaf-model Ratio_GT prediction. No original CUBIC files are needed.
Usage: MAIZE_PY predict_leaf_ratio.py bundle_dir T_new.npy G_new.npy out.csv [line_ids.txt]
T: log1p(TPM), gene_names order; G: 0/1/2 or NaN, marker_names order in shared_G_params.npz.
Output: CUBIC L1 residual log2-ratio scale. Absolute cohort-specific ratio offsets are not restored.
"""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from .leaf_kernel_ops import center_trace

def block_kernel(x_train, x_eval):
    energy = float(np.mean(np.sum(x_train*x_train, axis=1)))
    k, c, _ = center_trace((x_train @ x_train.T)/energy, (x_eval @ x_train.T)/energy)
    return k, c

def geno_cross(params, Z_train, G_new):
    Zn = G_new[:, params["keep"]].astype(np.float64)
    Zn = np.where(np.isfinite(Zn), Zn, params["mu"])
    Zn = (Zn - params["mu"]) / params["sd"]
    Kx = Zn @ Z_train.T / params["m"] / params["gower"]
    knn = np.sum(Zn * Zn, 1) / params["m"] / params["gower"]
    return Kx, knn


def rkhs(Ktr, Kev, kdiag_tr, kdiag_ev, h, med=None):
    dtr = np.maximum(kdiag_tr[:, None] + kdiag_tr[None, :] - 2 * Ktr, 0.0)
    dtr = (dtr + dtr.T) / 2
    np.fill_diagonal(dtr, 0.0)
    dev = np.maximum(kdiag_ev[:, None] + kdiag_tr[None, :] - 2 * Kev, 0.0)
    if med is None:
        med = float(np.median(dtr[np.triu_indices(len(dtr), 1)]))
    return np.exp(-h * dtr / med), np.exp(-h * dev / med), med


def ridge_multi(train, cross, Ymat, fractions=None, per_col=None):
    """cc.masked_ridge for every column of Ymat (one eigendecomposition per finite-label mask)."""
    train = np.asarray(train, dtype=np.float64)
    cross = np.asarray(cross, dtype=np.float64)
    Ymat = np.asarray(Ymat, dtype=np.float64).reshape(len(train), -1)
    masks = np.isfinite(Ymat)
    groups = {}
    for j in range(Ymat.shape[1]):
        groups.setdefault(masks[:, j].tobytes(), []).append(j)
    out = [None] * Ymat.shape[1]
    for cols in groups.values():
        mask = masks[:, cols[0]]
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
        for j in cols:
            y = Ymat[:, j]
            fr = np.asarray(per_col[j] if per_col is not None else fractions, dtype=np.float64)
            y_mean = float(y[mask].mean())
            projected = vectors.T @ (y[mask] - y_mean)
            duals = vectors @ (projected[:, None] / (values[:, None] + len(y) * fr[None, :]))
            out[j] = (y_mean + evaluation @ duals).T
    return out

def load_bundle(directory):
    d = Path(directory)
    index = json.loads((d / "bundle_index.json").read_text(encoding="utf-8"))
    names = index["metabolites"]
    models = {name: dict(np.load(d / name / "model.npz", allow_pickle=True)) for name in names}
    tp = dict(np.load(d / "shared_T_training.npz", allow_pickle=True))
    gp = {k: (v.item() if np.ndim(v) == 0 else v) for k, v in
          dict(np.load(d / "shared_G_params.npz", allow_pickle=True)).items()}
    raw = np.load(d / "shared_G_training.npz")["G"][:, gp["keep"]].astype(np.float64)
    z = (np.where(np.isfinite(raw), raw, gp["mu"]) - gp["mu"]) / gp["sd"]
    K = z @ z.T / gp["m"] / gp["gower"]
    return dict(names=names, models=models, Tp=tp, Gp=gp, Ztr=z, Ktr=K)


def predict_bundle(bundle, T_new=None, G_new=None):
    names, models = bundle["names"], bundle["models"]
    pT, p4, p5 = None, None, None
    if T_new is not None:
        tp = bundle["Tp"]
        if np.ndim(T_new) != 2 or T_new.shape[1] != len(tp["gene_names"]):
            raise ValueError("T must use the full stored gene_names order")
        keep, mean, scale = tp["keep"], tp["mean"], tp["scale"]
        z = np.asarray(T_new, dtype=np.float64)[:, keep]
        z = (np.where(np.isfinite(z), z, mean[keep]) - mean[keep]) / scale[keep]
        k, c = block_kernel(tp["X"].astype(np.float64), z)
        pT = ridge_multi(k, c, np.column_stack([models[n]["yT"] for n in names]),
                        per_col=[[float(models[n]["alpha_T"])] for n in names])
    if G_new is not None:
        gp = bundle["Gp"]
        if np.ndim(G_new) != 2 or G_new.shape[1] != len(gp["marker_names"]):
            raise ValueError("G must use the full stored marker_names order")
        K = bundle["Ktr"]
        Kx, knn = geno_cross(gp, bundle["Ztr"], np.asarray(G_new, dtype=np.float64))
        YG = np.column_stack([models[n]["yG"] for n in names])
        k, c, _ = center_trace(K, Kx)
        p4 = ridge_multi(k, c, YG, per_col=[[float(models[n]["alpha_G4"])] for n in names])
        p5 = [None]*len(names)
        for h in sorted({float(models[n]["h_G5"]) for n in names}):
            cols = [j for j,n in enumerate(names) if float(models[n]["h_G5"]) == h]
            kt, ke, _ = rkhs(K, Kx, np.diag(K), knn, h)
            k, c, _ = center_trace(kt, ke)
            pp = ridge_multi(k, c, YG[:, cols], per_col=[[float(models[names[j]]["alpha_G5"])] for j in cols])
            for j, p in zip(cols, pp):
                p5[j] = p
    if pT is None and p4 is None:
        raise ValueError("Supply T_new and/or G_new")
    nrows = len(T_new) if T_new is not None else len(G_new)
    if T_new is not None and G_new is not None and len(T_new) != len(G_new):
        raise ValueError("T and G row counts disagree")
    outputs, comps = {}, {}
    for j, name in enumerate(names):
        m = models[name]
        w = np.asarray(m["weights"], float)
        arr = np.full((nrows, 3), np.nan)
        if pT is not None:
            arr[:,0] = pT[j][0]
        if p4 is not None:
            arr[:,1], arr[:,2] = p4[j][0], p5[j][0]
        if pT is not None and p4 is not None:
            outputs[name] = float(m["intercept"]) + arr @ w
        elif pT is not None:
            outputs[name] = arr[:,0]
        else:
            outputs[name] = arr[:,1:] @ w[1:]
        comps[name] = arr
    return pd.DataFrame(outputs), comps


def main():
    import argparse
    from threadpoolctl import threadpool_limits
    limit = threadpool_limits(6)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle_dir")
    ap.add_argument("T_new")
    ap.add_argument("G_new")
    ap.add_argument("out_csv")
    ap.add_argument("line_ids", nargs="?")
    args = ap.parse_args()
    T, G = np.load(args.T_new), np.load(args.G_new)
    frame, _ = predict_bundle(load_bundle(args.bundle_dir), T, G)
    ids = Path(args.line_ids).read_text(encoding="utf-8").splitlines() if args.line_ids else [f"line_{i}" for i in range(len(T))]
    if len(ids) != len(frame):
        raise ValueError("Line ID count disagrees with predictions")
    frame.insert(0, "line", ids)
    frame.to_csv(args.out_csv, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
