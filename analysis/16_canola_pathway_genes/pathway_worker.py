"""Track B, B3: pathway vs random (J-H3 design), self-contained for the remote node lane.

Numerical primitives are verbatim restatements of this project's locked cv_core.py / atlas_models.py /
pipeline_core.py / rice_bio_jh3.py functions (read and verified locally; re-typed here with no local
file-path dependency so the script runs standalone on the cluster). Pure numpy/scipy, no pandas needed.

Usage: python pathway_worker.py <bundle.npz> <meta.json> <out.json> <n_panels> [--targets T1,T2,...]
"""
import json
import sys
import numpy as np
from scipy.linalg import eigh

LOG1P_01 = float(np.log1p(0.1))
SEED = 20261132  # protocol_pathway_refined_v1.md "New seed: 20261132"
N_PANELS_DEFAULT = 200


# ----------------------------------------------------------------------------- cv_core.feature_fit (verbatim formula)
def feature_fit(Xtr, kind):
    x = np.asarray(Xtr, dtype=np.float64)
    mean = np.nanmean(x, axis=0)
    mean[~np.isfinite(mean)] = 0
    z = np.where(np.isfinite(x), x, mean)
    scale = z.std(axis=0)
    keep = scale > 1e-6
    if kind == "tpm":
        keep &= (z > LOG1P_01).mean(axis=0) >= .5
    elif kind != "array":
        raise ValueError(kind)
    scale = scale.copy()
    scale[scale < 1e-6] = 1
    return dict(mean=mean, scale=scale, keep=keep)


def feature_matrix(X, rows, st, cols):
    x = np.asarray(X[np.ix_(rows, cols)], float)
    mu, sd = st["mean"][cols], st["scale"][cols]
    return (np.where(np.isfinite(x), x, mu) - mu) / sd


# ----------------------------------------------------------------------------- pipeline_core.order_residual_labels
def order_basis(x_train, x_eval):
    x_train = np.asarray(x_train, dtype=np.float64); x_eval = np.asarray(x_eval, dtype=np.float64)
    lo, hi = float(x_train.min()), float(x_train.max())
    span = hi - lo if hi > lo else 1.0
    knots = (np.quantile(x_train, [0.2, 0.4, 0.6, 0.8]) - lo) / span

    def basis(x):
        u = (np.clip(x, lo, hi) - lo) / span
        return np.column_stack([u, u ** 2, u ** 3] + [np.clip(u - k, 0, None) ** 3 for k in knots])
    return basis(x_train), basis(x_eval)


def order_residual_labels(y, order):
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


# ----------------------------------------------------------------------------- cv_core.tune_fraction / atlas_models.FastRidge
def _argmin_tie_large(loss, grid):
    m = np.nanmin(loss)
    cand = np.flatnonzero(loss <= m + 1e-12 * max(1.0, abs(m)))
    return int(cand[np.argmax(grid[cand])])


def tune_fraction(inner_fn, fracs):
    grid = np.array(fracs, float)
    sse, cnt = inner_fn(grid)
    n_ext = 0
    while n_ext < 2:
        j = _argmin_tie_large(sse / cnt, grid)
        if 0 < j < len(grid) - 1:
            break
        lg = np.log10(grid)
        new = 10.0 ** (lg[0] - 0.25 * np.arange(8, 0, -1)) if j == 0 else 10.0 ** (lg[-1] + 0.25 * np.arange(1, 9))
        s2, c2 = inner_fn(new)
        grid = np.r_[new, grid] if j == 0 else np.r_[grid, new]
        sse = np.r_[s2, sse] if j == 0 else np.r_[sse, s2]
        n_ext += 1
    j = _argmin_tie_large(sse / cnt, grid)
    return float(grid[j]), dict(fraction=float(grid[j]), inner_mse=float(sse[j] / cnt), grid_size=len(grid), n_extensions=n_ext, at_edge=bool(j in (0, len(grid) - 1)))


class FastRidge:
    """atlas_models.FastRidge: centered/trace-normalized KRR, primal when fewer columns than rows."""
    def __init__(self, Xa, Xb, mask):
        self.N = len(Xa)
        mean = Xa.mean(0)
        a, b = Xa - mean, Xb - mean
        energy = np.mean(np.sum(a * a, axis=1))
        if not energy > 1e-12:
            raise ValueError("Degenerate feature energy")
        a, b = a / np.sqrt(energy), b / np.sqrt(energy)
        a = a[mask]
        m = a.mean(0)
        a, b = a - m, b - m
        if a.shape[1] < a.shape[0]:
            v, U = eigh(a.T @ a, check_finite=False)
            self.project = U.T @ a.T
            self.cross = b @ U
        else:
            v, U = eigh(a @ a.T, check_finite=False)
            self.project = U.T
            self.cross = (b @ a.T) @ U
        self.v = np.maximum(v, 0)

    def path(self, y, fracs):
        mean = float(np.mean(y))
        proj = self.project @ (y - mean)
        return (mean + self.cross @ (proj[:, None] / (self.v[:, None] + self.N * np.asarray(fracs)[None, :]))).T


FRACS_CUBIC = np.asarray([float(a) for a in 10.0 ** np.linspace(-7, 3, 41)])   # leaf_tuning_common.FINE_ALPHAS
WIDE = 10.0 ** np.round(np.arange(-11, 7.0001, 0.25), 2)                       # cv_linear.WIDE


def tune_predict(is_cubic, levels, lf, factory):
    """atlas_models.tune_predict, restated: CUBIC uses a fixed 41-pt grid + plain argmin (no edge extension);
    other datasets use the WIDE grid with tune_fraction's edge-extension."""
    grid = FRACS_CUBIC if is_cubic else WIDE
    items, loss, count = [], np.zeros(len(grid)), 0
    for li, (a, b) in enumerate(levels[:-1]):
        ya, yb = lf(a, b)
        ma, mb = np.isfinite(ya), np.isfinite(yb)
        if ma.sum() < 3 or not mb.any():
            raise ValueError("Insufficient observed labels in locked inner split")
        krr = factory(li, ma)
        P = krr.path(ya[ma], grid)
        scale = float(np.std(ya[ma])) if is_cubic else 1.
        loss += np.sum(((P[:, mb] - yb[mb]) / scale) ** 2, axis=1)
        count += int(mb.sum())
        items.append((P, b))
    if is_cubic:
        j = int(np.argmin(loss))
        f = float(grid[j])
    else:
        def inner(fr):
            jj = [int(np.argmin(np.abs(np.log10(grid) - np.log10(v)))) for v in fr]
            return loss[jj], count
        f, info = tune_fraction(inner, grid)
    a, b = levels[-1]
    ya, yb = lf(a, b)
    ma = np.isfinite(ya)
    pred = factory(len(levels) - 1, ma).path(ya[ma], [f])[0]
    return dict(pred=pred, yev=yb)


# ----------------------------------------------------------------------------- rice_bio_jh3.joint_statistic (verbatim)
def joint_statistic(real, panels):
    real, panels = np.asarray(real, float), np.asarray(panels, float)
    baseline = np.median(panels, axis=0)
    effects = real - baseline
    delta = float(np.median(effects))
    q95 = np.quantile(panels, .95, axis=0)
    wins = int(np.sum(real > q95))
    null_delta, null_wins = [], []
    for r in range(len(panels)):
        other = np.delete(panels, r, axis=0)
        null_delta.append(float(np.median(panels[r] - np.median(other, axis=0))))
        null_wins.append(int(np.sum(panels[r] > np.quantile(other, .95, axis=0))))
    null_delta, null_wins = np.asarray(null_delta), np.asarray(null_wins)
    return dict(delta=delta, p=float((1 + np.sum(null_delta >= delta)) / (1 + len(panels))),
                per_compound_delta=effects.tolist(), wins=wins,
                wins_p=float((1 + np.sum(null_wins >= wins)) / (1 + len(panels))),
                null_delta=null_delta.tolist(), null_wins=null_wins.tolist())


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


# ----------------------------------------------------------------------------- driver
def run_one_target(X, Y, x_kind, order, parts_random, target_idx, pathcols, n_genes_total, ds_idx, is_cubic, n_panels):
    rng = np.random.default_rng([SEED, ds_idx, int(target_idx)])
    priorities = np.array([rng.permutation(n_genes_total) for _ in range(n_panels)], dtype=np.int32)
    n = X.shape[0]
    pred = np.full((1 + n_panels, n), np.nan)
    truth = np.full(n, np.nan)
    y_raw = Y[:, target_idx].astype(np.float64)

    if is_cubic:
        resid = order_residual_labels(y_raw, order)

        def lf(a, b):
            """Length-matched labels for THIS level's (a, b): fit order spline on a, evaluate on b
            (atlas_properties.labels' `call` wrapper around order_residual_labels)."""
            ya_full, yb_full = resid(a, b)
            return ya_full[a], yb_full[b]
    else:
        def lf(a, b):
            return y_raw[a], y_raw[b]

    sizes_log = []
    for fold in parts_random:
        tr, te, inner = np.asarray(fold["train"]), np.asarray(fold["test"]), fold["inner"]
        levels = [(np.asarray(a), np.asarray(b)) for a, b in inner] + [(tr, te)]
        states = [feature_fit(X[a], x_kind) for a, b in levels]
        sizes = [int(st["keep"][pathcols].sum()) for st in states]
        sizes_log.append(sizes)
        for r in range(1 + n_panels):
            def factory(li, mask, r=r):
                st = states[li]
                if r == 0:
                    cols = pathcols[st["keep"][pathcols]]
                else:
                    cand = priorities[r - 1]
                    cols = cand[st["keep"][cand]][:sizes[li]]
                a, b = levels[li]
                return FastRidge(feature_matrix(X, a, st, cols), feature_matrix(X, b, st, cols), mask)
            result = tune_predict(is_cubic, levels, lf, factory)
            pred[r, te] = result["pred"]
        _, yb_final = lf(tr, te)
        truth[te] = yb_final
    ok = np.isfinite(truth) & np.isfinite(pred).all(axis=0)
    r2s = [r2(truth[ok], pred[r, ok]) for r in range(1 + n_panels)]
    return dict(real_r2=r2s[0], panel_r2=r2s[1:], n_observed=int(ok.sum()), fold_pathway_sizes=sizes_log)


_G = {}  # per-worker-process globals, set once by _pool_init (avoids re-pickling X/Y for every task)


def _pool_init(bundle_path, meta_path, n_panels):
    data = np.load(bundle_path)
    meta = json.load(open(meta_path, encoding="utf-8"))
    _G["X"] = data["X"].astype(np.float64)
    _G["Y"] = data["Y"]
    _G["order"] = data["order"] if "order" in data.files else None
    _G["x_kind"] = meta["x_kind"]
    _G["is_cubic"] = meta["name"] == "CUBIC_leaf"
    _G["ds_idx"] = 0 if _G["is_cubic"] else 1
    _G["targets"] = meta["targets"]
    _G["pathway_sets"] = meta["pathway_sets"]
    _G["parts_random"] = meta["parts"]["random"]
    _G["n_panels"] = n_panels


def _pool_task(t):
    target_idx = _G["targets"].index(t)
    pathcols = np.asarray(_G["pathway_sets"][t], dtype=int)
    res = run_one_target(_G["X"], _G["Y"], _G["x_kind"], _G["order"], _G["parts_random"], target_idx,
                          pathcols, _G["X"].shape[1], _G["ds_idx"], _G["is_cubic"], _G["n_panels"])
    return t, res


def main():
    bundle_path, meta_path, out_path, n_panels = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    want_targets, workers = None, 1
    for arg in sys.argv[5:]:
        if arg.startswith("--targets="):
            want_targets = set(arg.split("=", 1)[1].split(","))
        elif arg.startswith("--workers="):
            workers = int(arg.split("=", 1)[1])
    meta = json.load(open(meta_path, encoding="utf-8"))
    name, pathway_sets = meta["name"], meta["pathway_sets"]
    todo = [t for t in pathway_sets if (want_targets is None or t in want_targets)]
    results = {}
    if workers <= 1:
        _pool_init(bundle_path, meta_path, n_panels)
        for i, t in enumerate(todo):
            t, res = _pool_task(t)
            results[t] = res
            print(f"[{name}] {i+1}/{len(todo)} {t} real_r2={res['real_r2']:.4f} done", flush=True)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers, initializer=_pool_init, initargs=(bundle_path, meta_path, n_panels)) as pool:
            for i, (t, res) in enumerate(pool.imap_unordered(_pool_task, todo)):
                results[t] = res
                print(f"[{name}] {i+1}/{len(todo)} {t} real_r2={res['real_r2']:.4f} done", flush=True)
    json.dump(results, open(out_path, "w"))
    print("WROTE", out_path, flush=True)


if __name__ == "__main__":
    main()
