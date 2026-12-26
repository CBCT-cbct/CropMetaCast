"""Shared helpers: model optimisation for heritable CUBIC leaf metabolites (T, G, G+T).

Locked together with protocol_step4.json (its SHA-256 is recorded there). Do NOT edit in place; copy a function
into your own script and declare the deviation if you need different behaviour.

Conventions
- Index space "a390": the 390 CUBIC analysis lines in step3_common.load_cubic() order (rows of the T matrix).
- Index space "all": a390 lines first (same order), then the 989 extra GC-MS lines that have genotypes but no
  RNA-seq (order of extended_lines_989.csv). grm_1379.npy uses this order.
- Labels: L1 (primary) = residual of the cubic spline of GC-MS sample number fitted on the OUTER-TRAINING rows of
  each outer fold; the same fit gives the outer-test evaluation labels. All inner splits of that outer fold use the
  outer-training L1 labels. L0 = raw log2 labels.
- Every family must save, for its selected configuration in each outer fold: outer-test predictions and inner
  out-of-fold predictions for the outer-training rows (fit the selected configuration on each inner-training split,
  predict its inner-validation split). save_preds() writes the standard file.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

R3DIR = "data/cubic/meta/step3"
R4DIR = "data/cubic/meta/step4"
if R3DIR not in sys.path:
    sys.path.insert(0, R3DIR)
import step3_common as r3c  # noqa: E402

pcm, cc = r3c.pcm, r3c.cc
OUT4 = os.path.join(r3c.ROOT, "reports", "step4_20261009")
TARGETS = ["D-glucose", "Fructose", "D-malic acid", "Trans-Aconitic acid", "Sucrose"]
PRIMARY = TARGETS[:3]
SECONDARY = TARGETS[3:]
CUBIC_NAME = {"D-glucose": "Glucose", "Fructose": "Fructose", "D-malic acid": "Malic acid",
              "Trans-Aconitic acid": "Aconitic acid", "Sucrose": "Sucrose"}
ZH = {"D-glucose": "D-glucose", "Fructose": "Fructose", "D-malic acid": "D-malic acid", "Trans-Aconitic acid": "Trans-Aconitic acid", "Sucrose": "Sucrose"}
SCHEMES = ("random", "genetic")
SEED = 20261010
FINE_ALPHAS = [float(a) for a in 10.0 ** np.linspace(-7, 3, 41)]
_cache = {}


def limit_threads(n=4):
    return r3c.limit_threads(n)


def out_dir(track):
    d = os.path.join(OUT4, track)
    os.makedirs(os.path.join(d, "preds"), exist_ok=True)
    return d


# ----------------------------------------------------------------------------- data
def cubic():
    if "cu" not in _cache:
        _cache["cu"] = r3c.load_cubic()
    return _cache["cu"]


def labels(target, scale="L0"):
    """Raw log2 label vector (a390) for a target; L1 is fold-specific (see fold_data)."""
    return cubic()["Y"][target].to_numpy(dtype=np.float64)


def all_metabolites():
    """390 x 20 matched metabolites (WiDiv names), raw log2 (for multi-task models)."""
    return cubic()["Y"].copy()


def fold_data(target, scheme, k, scale="L1"):
    """Outer fold k: a390 indices, training/evaluation labels and inner splits (positions within train)."""
    cu = cubic()
    y = labels(target)
    part = cu["parts"][scheme][k]
    tr, te = np.asarray(part["train"]), np.asarray(part["test"])
    if scale == "L1":
        a, b = cc.order_residual_labels(y, cu["order"])(tr, te)
        ytr, yte = a[tr], b[te]
    elif scale == "L0":
        ytr, yte = y[tr], y[te]
    else:
        raise ValueError(scale)
    pos = {v: i for i, v in enumerate(tr)}
    inner = [(np.array([pos[a] for a in itr]), np.array([pos[b] for b in iva])) for itr, iva in part["inner"]]
    return dict(train=tr, test=te, y_train=ytr, y_test=yte, inner=inner)


def multi_fold_labels(scheme, k, scale="L1", targets=None):
    """Matrix version of fold_data labels for all 20 matched metabolites (columns = names)."""
    Y = all_metabolites()
    names = list(Y.columns) if targets is None else list(targets)
    out_tr, out_te = [], []
    for nm in names:
        f = fold_data(nm, scheme, k, scale)
        out_tr.append(f["y_train"]); out_te.append(f["y_test"])
    return names, np.column_stack(out_tr), np.column_stack(out_te)


def prep_T(train_idx, eval_idx, universe="full"):
    """Fixed T preprocessing (identical to the kernel pipeline): genes with TPM > 0.1 in >= 50% of TRAINING rows and
    non-zero training SD, standardised with training mean/SD. universe 'full' or 'enzyme'. Returns (Xtr, Xev, names)."""
    co = cubic()["co"]
    ts = cc.FeatureTransform("T").fit(co.T[train_idx])
    xtr, xev = ts.transform(co.T[train_idx]), ts.transform(co.T[eval_idx])
    names = np.asarray(co.gene_names)[ts.keep]
    if universe == "full":
        return xtr, xev, names
    unis, _ = cc.build_universes(co.gene_names, ts.keep, ts.mean, ts.scale, co.enzyme, seeds=(20260915,), bins=cc.BINS)
    cols = unis[universe]
    return xtr[:, cols], xev[:, cols], names[cols]


def extended():
    """989 extra lines (genotype + GC-MS, no RNA-seq): table with targets (CUBIC names), sample_no, relatedness."""
    if "ext" not in _cache:
        _cache["ext"] = pd.read_csv(os.path.join(R4DIR, "extended_lines_989.csv"))
    return _cache["ext"]


def grm_all():
    """Label-free VanRaden GRM over the 1,379 lines in 'all' order (a390 first, then the 989 extras)."""
    if "grm" not in _cache:
        K = np.load(os.path.join(R4DIR, "grm_1379.npy")).astype(np.float64)
        ids = pd.read_csv(os.path.join(R4DIR, "grm_1379_ids.txt"), header=None)[0].astype(str).to_numpy()
        assert np.array_equal(ids[:390], cubic()["ids"]) and np.array_equal(ids[390:], extended().line.astype(str).to_numpy())
        _cache["grm"] = (ids, K)
    return _cache["grm"]


def genotypes_all():
    """Marker matrix (1,379 x 90,256, float32) in 'all' order, for marker-based models."""
    if "G" not in _cache:
        gz = np.load("data/cubic/geno/cubic_grid20kb.npz", allow_pickle=True)
        gidx = {g: i for i, g in enumerate(gz["ids"].astype(str))}
        ids, _ = grm_all()
        _cache["G"] = gz["G"][[gidx[i] for i in ids]]
    return _cache["G"]


TAU = json.load(open(os.path.join(R4DIR, "relatedness_threshold.json")))["tau_genetic_exclusion"]


def extended_fold(target, scheme, k, scale="L1"):
    """Training on a390-train + allowed extras, evaluation on the a390 outer-test rows ('all' indices).

    random scheme: all 989 extras allowed. genetic scheme: an extra line is excluded when its maximum GRM relationship
    to any outer-test line (outer level) or inner-validation line (inner level) exceeds TAU (the 95th percentile of
    test-to-train maximum relationships tolerated by the genetic partition itself).
    Training labels: L1 spline fitted on all training rows (a390-train + allowed extras); evaluation labels are the
    standard fold_data() labels so that every model is scored against identical targets."""
    base = fold_data(target, scheme, k, scale)
    ext = extended()
    _, K = grm_all()
    n0 = len(cubic()["ids"])
    ext_idx = np.arange(n0, n0 + len(ext))
    Kx = K[n0:, :n0]

    def allowed(block_rows):
        if scheme == "random":
            return ext_idx
        return ext_idx[Kx[:, block_rows].max(1) <= TAU]

    tr_all_out = np.concatenate([base["train"], allowed(base["test"])])
    y390 = labels(target)
    y_ext = ext[CUBIC_NAME[target]].to_numpy(dtype=np.float64)
    yall = np.concatenate([y390, y_ext])
    order_all = np.concatenate([cubic()["order"], ext.sample_no.to_numpy(dtype=np.float64)])
    if scale == "L1":
        a, _ = cc.order_residual_labels(yall, order_all)(tr_all_out, base["test"])
        ytr = a[tr_all_out]
    else:
        ytr = yall[tr_all_out]
    pos = {v: i for i, v in enumerate(tr_all_out)}
    inner = []
    for itr, iva in fold_data(target, scheme, k, scale)["inner"]:
        a390_tr, a390_va = base["train"][itr], base["train"][iva]
        ok_ext = np.intersect1d(allowed(base["test"]), allowed(a390_va))
        inner.append((np.array([pos[v] for v in np.concatenate([a390_tr, ok_ext])]), np.array([pos[v] for v in a390_va])))
    return dict(train=tr_all_out, test=base["test"], y_train=ytr, y_test=base["y_test"], inner=inner,
                n_extra=int(len(tr_all_out) - len(base["train"])))


# ----------------------------------------------------------------------------- standard outputs
def save_preds(track, family, target, scheme, scale, outer_pred, inner_oof, selections, note=""):
    """outer_pred: length-390 vector (a390 order) with each line's outer-test prediction.
    inner_oof: list over outer folds k of vectors aligned with fold_data(...)['train'] (inner out-of-fold predictions).
    selections: list over outer folds of dicts (chosen hyperparameters, inner loss, etc.)."""
    cu = cubic()
    rows = []
    for k in range(5):
        f = fold_data(target, scheme, k, scale)
        rows.append(pd.DataFrame({"line": cu["ids"][f["test"]], "outer_fold": k, "role": "test",
                                  "pred": np.asarray(outer_pred, float)[f["test"]], "y_eval": f["y_test"]}))
        rows.append(pd.DataFrame({"line": cu["ids"][f["train"]], "outer_fold": k, "role": "inner_oof",
                                  "pred": np.asarray(inner_oof[k], float), "y_eval": f["y_train"]}))
    df = pd.concat(rows, ignore_index=True).assign(family=family, target=target, scheme=scheme, scale=scale, note=note)
    d = out_dir(track)
    fn = os.path.join(d, "preds", f"{family}__{CUBIC_NAME[target].replace(' ', '_')}__{scheme}__{scale}.csv")
    df.to_csv(fn, index=False)
    pd.DataFrame([dict(outer_fold=k, **{kk: (json.dumps(v) if isinstance(v, (dict, list)) else v) for kk, v in s.items()})
                  for k, s in enumerate(selections)]).assign(family=family, target=target, scheme=scheme, scale=scale).to_csv(
        fn.replace(".csv", "__selections.csv"), index=False)
    return fn


def load_preds(path):
    return pd.read_csv(path)


def outer_vectors(df):
    """(y_eval, pred) over the 390 lines in a390 order from a standard prediction file."""
    cu = cubic()
    t = df[df.role == "test"].set_index("line").loc[cu["ids"]]
    return t.y_eval.to_numpy(float), t.pred.to_numpy(float)


def evaluate(df):
    y, p = outer_vectors(df)
    m = np.isfinite(y) & np.isfinite(p)
    W = r3c.weights(cubic(), m)
    return r3c.boot_table(y, {"pred": p}, W, m).iloc[0].to_dict()


def contrast(df_a, df_b):
    ya, pa = outer_vectors(df_a)
    yb, pb = outer_vectors(df_b)
    assert np.allclose(ya, yb, equal_nan=True), "evaluation labels differ between arms"
    m = np.isfinite(ya) & np.isfinite(pa) & np.isfinite(pb)
    return r3c.paired_contrast(ya, pa, pb, r3c.weights(cubic(), m), m)


def baseline_path(target, scheme, scale="L1", family="ridge_full_T"):
    return os.path.join(OUT4, "baseline", "preds", f"{family}__{CUBIC_NAME[target].replace(' ', '_')}__{scheme}__{scale}.csv")
