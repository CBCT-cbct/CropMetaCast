"""step32 Track B: shared numerical primitives for B3 (pathway vs random, J-H3 design) and
B4 (weighted two-kernel T model), reusing locked project algebra byte-for-byte via AST extraction
of the unchanged source files (same technique step24/26 use for their own code reuse):
  cv_core.py   (work/segment_ext/out/ref/segment/cv_core.py)   -> feature_fit, feature_apply, features,
                                                                 center_trace, block_kernel, KRR,
                                                                 tune_fraction, _argmin_tie_large, r2, pboot
  cv_linear.py (same folder)                                -> TrainingSet, ridge_cv, a5_fit
  atlas_models.py (atlas/out/scripts/atlas_models.py)         -> FastRidge, tune_predict
No module-level side effects from those files are executed (AST extraction copies only the named
function/class definitions), so this is safe to import directly in an interactive kernel.
"""
import ast
import os
from pathlib import Path

import numpy as np

R17_DIR = r"work/segment_ext/out/ref/segment"
R24_MODELS = r"work/atlas/out/scripts/atlas_models.py"


def extract(path, names, namespace):
    tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    assert {node.name for node in selected} == set(names), (set(names) - {n.name for n in selected}, path)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


# ----------------------------------------------------------------------------- rc: cv_core pieces
rc_ns = dict(np=np)
from scipy.linalg import eigh  # noqa: E402
from scipy.optimize import nnls, minimize  # noqa: E402
rc_ns.update(eigh=eigh, nnls=nnls, minimize=minimize)
# constants copied verbatim from cv_core.py / cv_linear.py (module-level literals; extract() only
# copies def/class nodes, so these three are transcribed by hand from the source text read during
# step32 Track B development) -- defined BEFORE extract() because tune_fraction's default
# argument (fracs=FRACS) is evaluated when its `def` executes.
rc_ns["FRACS"] = 10.0 ** np.round(np.arange(-7, 3.0001, 0.25), 2)      # cv_core.FRACS (41 values)
rc_ns["A5_W"] = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)                   # cv_core.A5_W
rc_ns["A5_MIN_GENES"] = 20                                               # cv_core.A5_MIN_GENES
rc_ns["LOG1P_01"] = float(np.log1p(.1))                                  # cv_core.LOG1P_01 (feature_fit 'tpm' branch)
extract(os.path.join(R17_DIR, "cv_core.py"),
        {"feature_fit", "feature_apply", "features", "center_trace", "block_kernel", "KRR",
         "tune_fraction", "_argmin_tie_large", "r2", "pboot"}, rc_ns)


class RC:
    """Thin attribute-access wrapper so extracted cv_linear functions can call rc.<name> unchanged."""
    pass


rc = RC()
for k, v in rc_ns.items():
    setattr(rc, k, v)

WIDE = 10.0 ** np.round(np.arange(-11, 7.0001, 0.25), 2)               # cv_linear.WIDE

# ----------------------------------------------------------------------------- rl: cv_linear pieces
rl_ns = dict(np=np, rc=rc, WIDE=WIDE)
extract(os.path.join(R17_DIR, "cv_linear.py"), {"TrainingSet", "ridge_cv", "a5_fit"}, rl_ns)
TrainingSet = rl_ns["TrainingSet"]
ridge_cv = rl_ns["ridge_cv"]
a5_fit = rl_ns["a5_fit"]

# ----------------------------------------------------------------------------- atlas_models pieces (FastRidge, tune_predict)
# tune_predict (unchanged atlas_models.py body) references two module-level names from atlas_common's own
# `from leaf_tuning_common import r4` / `import cv_linear as rl` -- r4.FINE_ALPHAS (leaf_tuning_common.py,
# maize_project/reports/step4_20261009) and rl.WIDE (cv_linear.py, this folder).
# Both are plain numeric grids; stub namespaces carrying just the needed attribute avoid importing the
# full (path-coupled) leaf_tuning_common module.
class _Stub:
    pass


_r4 = _Stub(); _r4.FINE_ALPHAS = [float(a) for a in 10.0 ** np.linspace(-7, 3, 41)]   # leaf_tuning_common.FINE_ALPHAS
_rl = _Stub(); _rl.WIDE = WIDE

atlas_ns = dict(np=np, eigh=eigh, r4=_r4, rl=_rl, rc=rc)
extract(R24_MODELS, {"FastRidge", "tune_predict"}, atlas_ns)
FastRidge = atlas_ns["FastRidge"]
tune_predict = atlas_ns["tune_predict"]

feature_fit = rc.feature_fit
feature_apply = rc.feature_apply
features = rc.features
block_kernel = rc.block_kernel
r2 = rc.r2
pboot = rc.pboot


def feature_matrix(D, rows, st, cols):
    """atlas_models.feature_matrix, restated: standardise the requested columns using fold statistics st."""
    x = np.asarray(D["X"][np.ix_(rows, cols)], float)
    mu, sd = st["mean"][cols], st["scale"][cols]
    return (np.where(np.isfinite(x), x, mu) - mu) / sd


def order_basis(x_train, x_eval):
    """pipeline_core.order_basis: truncated-power cubic spline, knots at training quantiles .2/.4/.6/.8."""
    x_train = np.asarray(x_train, dtype=np.float64)
    x_eval = np.asarray(x_eval, dtype=np.float64)
    lo, hi = float(x_train.min()), float(x_train.max())
    span = hi - lo if hi > lo else 1.0
    knots = (np.quantile(x_train, [0.2, 0.4, 0.6, 0.8]) - lo) / span

    def basis(x):
        u = (np.clip(x, lo, hi) - lo) / span
        return np.column_stack([u, u ** 2, u ** 3] + [np.clip(u - k, 0, None) ** 3 for k in knots])
    return basis(x_train), basis(x_eval)


def order_residual_labels(y, order):
    """pipeline_core.order_residual_labels: residualise y on intercept + order spline, training rows only."""
    y = np.asarray(y, dtype=np.float64)
    order = np.asarray(order, dtype=np.float64)

    def fn(tr, ev):
        btr, bev = order_basis(order[tr], order[ev])
        xtr = np.column_stack([np.ones(len(tr)), btr])
        xev = np.column_stack([np.ones(len(ev)), bev])
        m = np.isfinite(y[tr])
        coef, *_ = np.linalg.lstsq(xtr[m], y[tr][m], rcond=None)
        out_tr = np.full(len(y), np.nan)
        out_ev = np.full(len(y), np.nan)
        out_tr[tr] = y[tr] - xtr @ coef
        out_ev[ev] = y[ev] - xev @ coef
        return out_tr, out_ev
    return fn


class FoldContext:
    """Builds the label-independent T kernel ONCE per fold (shared across every compound), keeping the
    standardised feature matrices Xa/Xb so each compound's pathway kernel K_pathway can be added cheaply
    afterwards -- TrainingSet(a5=True) recomputes the (expensive, target-independent) T block kernel from
    scratch for every target, which is wasteful when scoring dozens of compounds against the same fold."""

    def __init__(self, D, tr, inner, ev):
        self.levels = [(np.asarray(a), np.asarray(b)) for a, b in inner] + [(np.asarray(tr), np.asarray(ev))]
        self.kT, self._Xa, self._Xb, self._colmap = [], [], [], []
        self._krr = {}
        for a, b in self.levels:
            Xa, Xb, keep = features(D, a, b)
            self.kT.append(block_kernel(Xa, Xb))
            colmap = -np.ones(len(keep), int)
            colmap[keep] = np.arange(int(keep.sum()))
            self._Xa.append(Xa); self._Xb.append(Xb); self._colmap.append(colmap)

    def kP_for(self, target, full_cols):
        """(kernel, n_genes_used, source) per level for one compound's pathway gene set (full-X-space indices)."""
        out = []
        for li in range(len(self.levels)):
            cols = self._colmap[li][full_cols]
            cols = cols[cols >= 0]
            out.append((block_kernel(self._Xa[li][:, cols], self._Xb[li][:, cols]), int(len(cols)), "b1_pathway_set"))
        return out

    def krr(self, tag, li, k, c, mask):
        key = (tag, li, mask.tobytes())
        if key not in self._krr:
            self._krr[key] = rc.KRR(k, c, mask)
        return self._krr[key]


class TargetView:
    """Adapts one FoldContext + one compound's pathway gene set to the (ts.levels, ts.kT, ts.kP, ts.krr)
    surface that the unchanged ridge_cv()/a5_fit() expect, without rebuilding the shared T kernel."""

    def __init__(self, ctx, target, full_cols):
        self.levels = ctx.levels
        self.kT = ctx.kT
        kp_per_level = ctx.kP_for(target, full_cols)
        self.kP = [{target: kp_per_level[li]} for li in range(len(ctx.levels))]
        self._ctx = ctx

    def krr(self, tag, li, k, c, mask):
        return self._ctx.krr(tag, li, k, c, mask)


def labels_fn(D, j):
    """atlas_properties.labels, restated: order-adjusted for CUBIC datasets, raw otherwise (Rice210)."""
    y = np.asarray(D["Y"][:, j], float)
    if D["name"].startswith("CUBIC"):
        f = order_residual_labels(y, D["order"])
        def call(a, b):
            ya, yb = f(a, b)
            return ya[a], yb[b]
        return call
    return lambda a, b: (y[a], y[b])
