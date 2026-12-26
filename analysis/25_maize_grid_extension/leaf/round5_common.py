"""Round-5 shared helpers (frozen 2026-10-10 together with protocol_round5.json; its SHA-256 is recorded there).

Builds on round4_common (r4: frozen folds, L1 labels, T preprocessing, extended lines, GRM) and reproduces the frozen
round-4 NNLS stacker (r4_stack.stack) for any metabolite. Do NOT edit in place; copy a function into your own script
and declare the deviation if you need different behaviour.

User requirement for round 5 ("后面训练都保留基因型的参数"): every CUBIC model keeps the genotype components.
The reference for every new G+T model is the round-4 reduced stack
    Reduced_T_Gext = NNLS(ridge_full_T, GE4_gblup_ext, GE5_rkhs_ext) fitted on inner out-of-fold predictions,
whose nested-CV predictions are frozen in reports/round4_20261009/final/sensitivity. T-only results are reference only.

Conventions (unchanged from round 4)
- Index space "a390": the 390 CUBIC analysis lines (rows of the T matrix). Index space "all": a390 first, then the 989
  extra GC-MS lines with genotypes but no RNA-seq (order of extended_lines_989.csv; grm_1379.npy uses this order).
- L1 labels: residual of the cubic spline of GC-MS sample number fitted on the OUTER-TRAINING rows of each outer fold.
- Standard prediction file: outer-test rows ('test') + inner out-of-fold rows ('inner_oof') for the outer-training
  rows of every outer fold, with y_eval equal to fold_data_any(...) labels. Stacking needs the inner_oof rows.
- Targets may be given by WiDiv-style names (the 20 matched metabolites, e.g. 'D-glucose') or by CUBIC names
  (any of the 85 CUBIC metabolites, e.g. 'Glucose', 'Citric acid'); file names use the CUBIC name.
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import nnls

R3DIR = r"/work/maize/leaf/inputs/round3"
R4DIR = r"/work/maize/leaf/inputs/round4"
R5DIR = r"/work/maize/leaf/code"
for _d in (R3DIR, R4DIR, R5DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import round3_common as r3c  # noqa: E402
import round4_common as r4  # noqa: E402

cc, pcm = r3c.cc, r3c.pcm
OUT4 = r4.OUT4
OUT5 = os.path.join(r3c.ROOT, "reports", "round5_20261010")
SEED = 20261011
TARGETS, PRIMARY, SECONDARY, SCHEMES = r4.TARGETS, r4.PRIMARY, r4.SECONDARY, r4.SCHEMES
ZH = r4.ZH
FINE_ALPHAS = r4.FINE_ALPHAS
REF_T = "ridge_full_T"
REF_GT = "Reduced_T_Gext"
G_FAMILIES = ("GE4_gblup_ext", "GE5_rkhs_ext")
MIN_GAIN = 0.01
THREADS = {"pretrain": 6, "relatedness": 4, "sucrose": 2, "panel": 6, "external": 2}
METABOLOME_1379 = os.path.join(R3DIR, "cubic_leaf_metabolome85_log2.csv")
_cache = {}


def limit_threads(n):
    return r4.limit_threads(n)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def out_dir(track):
    d = os.path.join(OUT5, track)
    os.makedirs(os.path.join(d, "preds"), exist_ok=True)
    return d


# ---------------------------------------------------------------- names and labels
def cubic_name(target):
    """CUBIC metabolite name for a WiDiv-style matched name or a CUBIC name."""
    if target in r4.CUBIC_NAME:
        return r4.CUBIC_NAME[target]
    mp = r4.cubic()["mapping"]
    hit = mp.loc[mp.widiv_metabolite == target, "cubic_metabolite"]
    if len(hit) == 1 and isinstance(hit.iloc[0], str):
        return hit.iloc[0]
    if target in r4.cubic()["Y85"].columns:
        return target
    raise KeyError(target)


def file_name(target):
    return cubic_name(target).replace(" ", "_")


def metabolome1379():
    """1,379 x 85 CUBIC leaf GC-MS table (raw log2), indexed by line id; includes sample_no."""
    if "m85" not in _cache:
        _cache["m85"] = pd.read_csv(METABOLOME_1379).set_index("genotype")
    return _cache["m85"]


def labels_any(target):
    """Raw log2 label vector in a390 order (WiDiv-style matched names via cubic()['Y'], else CUBIC names via Y85)."""
    cu = r4.cubic()
    if target in cu["Y"].columns:
        return cu["Y"][target].to_numpy(dtype=np.float64)
    return cu["Y85"][cubic_name(target)].to_numpy(dtype=np.float64)


def fold_data_any(target, scheme, k, scale="L1"):
    """r4.fold_data generalised to any CUBIC metabolite (identical output for the round-4 targets)."""
    cu = r4.cubic()
    y = labels_any(target)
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


def extended_fold_any(target, scheme, k, scale="L1", tau=None, extras_subset=None):
    """r4.extended_fold generalised: any metabolite, a custom relatedness threshold and an optional subset of extras.

    tau: None -> frozen round-4 threshold r4.TAU; a float -> custom threshold; np.inf -> no relatedness filter.
         As in round 4 the threshold applies to the genetic scheme only (random scheme: all allowed extras enter).
    extras_subset: optional integer positions (0..988) of extended_lines_989.csv rows that may enter training at all
         (learning curves); the relatedness filter is applied on top of it.
    Identical to r4.extended_fold when tau is None and extras_subset is None (checked at freeze time)."""
    base = fold_data_any(target, scheme, k, scale)
    ext = r4.extended()
    _, K = r4.grm_all()
    n0 = len(r4.cubic()["ids"])
    ext_pos = np.arange(len(ext)) if extras_subset is None else np.sort(np.asarray(extras_subset, int))
    ext_idx = n0 + ext_pos
    Kx = K[ext_idx, :n0]
    thr = r4.TAU if tau is None else float(tau)

    def allowed(block_rows):
        if scheme == "random" or not np.isfinite(thr):
            return ext_idx
        return ext_idx[Kx[:, block_rows].max(1) <= thr]

    tr_all_out = np.concatenate([base["train"], allowed(base["test"])])
    y390 = labels_any(target)
    y_ext = metabolome1379().loc[ext.line, cubic_name(target)].to_numpy(dtype=np.float64)
    yall = np.concatenate([y390, y_ext])
    order_all = np.concatenate([r4.cubic()["order"], ext.sample_no.to_numpy(dtype=np.float64)])
    if scale == "L1":
        a, _ = cc.order_residual_labels(yall, order_all)(tr_all_out, base["test"])
        ytr = a[tr_all_out]
    else:
        ytr = yall[tr_all_out]
    pos = {v: i for i, v in enumerate(tr_all_out)}
    inner = []
    for itr, iva in base["inner"]:
        a390_tr, a390_va = base["train"][itr], base["train"][iva]
        ok_ext = np.intersect1d(allowed(base["test"]), allowed(a390_va))
        inner.append((np.array([pos[v] for v in np.concatenate([a390_tr, ok_ext])]), np.array([pos[v] for v in a390_va])))
    return dict(train=tr_all_out, test=base["test"], y_train=ytr, y_test=base["y_test"], inner=inner,
                n_extra=int(len(tr_all_out) - len(base["train"])))


def test_to_train_maxrel(scheme="genetic"):
    """Per a390 line: maximum GRM relationship of the line (as an outer-test row) to the a390 training rows of its own
    outer fold. Label-free."""
    _, K = r4.grm_all()
    out = np.full(len(r4.cubic()["ids"]), np.nan)
    for part in r4.cubic()["parts"][scheme]:
        tr, te = np.asarray(part["train"]), np.asarray(part["test"])
        out[te] = K[np.ix_(te, tr)].max(1)
    return out


def tau_strict():
    """Round-4 post hoc strict threshold: median over the 390 lines of test_to_train_maxrel('genetic') (0.370)."""
    return float(np.median(test_to_train_maxrel("genetic")))


def t5_hook():
    """Technical-axis removal used in the round-4 T5 sensitivity: flowcell means + cubic spline of sample order,
    both fitted on training rows only (round3 batch_hook + order_hook). Signature hook(t_train, t_eval, tr, ev)."""
    cu = r4.cubic()
    return r3c.compose(r3c.batch_hook(cu["flowcell"]), r3c.order_hook(cu["order"]))


# ---------------------------------------------------------------- prediction files
def save_preds(track, family, target, scheme, outer_pred, inner_oof, selections, note="", scale="L1"):
    """Standard file (same layout as round 4) under OUT5/<track>/preds/<family>__<CUBIC name>__<scheme>__<scale>.csv.
    outer_pred: length-390 vector (a390 order); inner_oof: list over outer folds of vectors aligned with
    fold_data_any(...)['train'] (None for stacks); selections: list over outer folds of dicts (or None)."""
    cu = r4.cubic()
    rows = []
    for k in range(5):
        f = fold_data_any(target, scheme, k, scale)
        rows.append(pd.DataFrame({"line": cu["ids"][f["test"]], "outer_fold": k, "role": "test",
                                  "pred": np.asarray(outer_pred, float)[f["test"]], "y_eval": f["y_test"]}))
        if inner_oof is not None:
            rows.append(pd.DataFrame({"line": cu["ids"][f["train"]], "outer_fold": k, "role": "inner_oof",
                                      "pred": np.asarray(inner_oof[k], float), "y_eval": f["y_train"]}))
    df = pd.concat(rows, ignore_index=True).assign(family=family, target=target, scheme=scheme, scale=scale, note=note)
    fn = os.path.join(out_dir(track), "preds", f"{family}__{file_name(target)}__{scheme}__{scale}.csv")
    df.to_csv(fn, index=False)
    if selections is not None:
        pd.DataFrame([dict(outer_fold=k, **{kk: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                                            for kk, v in s.items()}) for k, s in enumerate(selections)]).assign(
            family=family, target=target, scheme=scheme, scale=scale).to_csv(fn.replace(".csv", "__selections.csv"),
                                                                             index=False)
    return fn


def r4_family_path(family, target, scheme, scale="L1"):
    """Standard prediction file of a round-4 family (any round-4 track folder, final/preds or final/sensitivity)."""
    fn = f"{family}__{file_name(target)}__{scheme}__{scale}.csv"
    pats = [os.path.join(OUT4, "*", "preds", fn), os.path.join(OUT4, "final", "sensitivity", fn)]
    hits = sorted({p for pat in pats for p in glob.glob(pat)})
    if len(hits) != 1:
        raise FileNotFoundError(f"{fn}: {hits}")
    return hits[0]


def ref_preds(kind, target, scheme):
    """kind 'GT' -> round-4 reduced stack Reduced_T_Gext (primary reference); 'T' -> frozen ridge_full_T baseline."""
    return pd.read_csv(r4_family_path(REF_GT if kind == "GT" else REF_T, target, scheme))


def outer_vectors(df):
    """(y_eval, pred) over the 390 lines in a390 order from the test rows of a standard file."""
    d = df[df.role == "test"].set_index("line").reindex(r4.cubic()["ids"])
    return d.y_eval.to_numpy(float), d.pred.to_numpy(float)


def evaluate(df):
    """Point estimates + Ward-50 cluster-bootstrap 95% CIs of R2 and r (frozen weights, B = 10,000)."""
    y, p = outer_vectors(df)
    m = np.isfinite(y) & np.isfinite(p)
    return r3c.boot_table(y, {"pred": p}, r3c.weights(r4.cubic(), m), m).iloc[0].to_dict()


def contrast(df_a, df_b):
    """A - B (R2 and r) on identical rows with the frozen cluster-bootstrap weights; two-sided bootstrap p-values."""
    ya, pa = outer_vectors(df_a)
    yb, pb = outer_vectors(df_b)
    assert np.allclose(ya, yb, equal_nan=True), "evaluation labels differ between arms"
    m = np.isfinite(ya) & np.isfinite(pa) & np.isfinite(pb)
    return r3c.paired_contrast(ya, pa, pb, r3c.weights(r4.cubic(), m), m)


def contrast_table(rows, p_col="p_R2", family_col="family_test"):
    """rows: dicts with dR2, dR2_lo, dR2_hi, p_R2 and a Holm-family label. Adds p_holm (Holm within each family)
    and verdict (improvement = Holm p < 0.05 AND dR2 >= 0.01 AND CI lower > 0; worse = CI upper < 0)."""
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    for _, idx in df.groupby(family_col).groups.items():
        df.loc[idx, "p_holm"] = r3c.holm(df.loc[idx, p_col].to_numpy(float))
    df["verdict"] = [r3c.verdict(d, lo, hi, ph, MIN_GAIN) for d, lo, hi, ph in
                     zip(df.dR2, df.dR2_lo, df.dR2_hi, df.p_holm)]
    return df


# ---------------------------------------------------------------- stacking (same algorithm as r4_stack.stack)
def _nnls_intercept(Z, y):
    zm, ym = Z.mean(0), y.mean()
    w, _ = nnls(Z - zm, y - ym)
    return ym - zm @ w, w


def stack_any(paths, target, scheme, label, scale="L1"):
    """NNLS stack over component files {family: path} (each with inner_oof rows aligned with fold_data_any).

    Per outer fold: NNLS with intercept on the inner OOF predictions of the outer-training rows; components with
    non-finite predictions in that fold are dropped. Returns (test-row standard DataFrame, per-fold weight table)."""
    ids = r4.cubic()["ids"]
    dfs = {fam: pd.read_csv(p) for fam, p in paths.items()}
    outer = np.full(len(ids), np.nan)
    rows_w, recs = [], []
    for k in range(5):
        f = fold_data_any(target, scheme, k, scale)
        tr_ids, te_ids = ids[f["train"]], ids[f["test"]]
        Ztr, Zte = [], []
        for fam, df in dfs.items():
            d = df[df.outer_fold == k]
            io = d[d.role == "inner_oof"].set_index("line").loc[tr_ids]
            te = d[d.role == "test"].set_index("line").loc[te_ids]
            assert np.allclose(io.y_eval.to_numpy(), f["y_train"]) and np.allclose(te.y_eval.to_numpy(), f["y_test"]), (fam, k)
            Ztr.append(io.pred.to_numpy(float))
            Zte.append(te.pred.to_numpy(float))
        Ztr, Zte = np.column_stack(Ztr), np.column_stack(Zte)
        ok = np.isfinite(Ztr).all(0) & np.isfinite(Zte).all(0)
        fams_k = [fm for fm, o in zip(dfs, ok) if o]
        b0, w = _nnls_intercept(Ztr[:, ok], f["y_train"])
        outer[f["test"]] = b0 + Zte[:, ok] @ w
        rows_w.append(dict(outer_fold=k, intercept=b0, **{fm: float(x) for fm, x in zip(fams_k, w)}))
        recs.append(pd.DataFrame({"line": te_ids, "outer_fold": k, "role": "test",
                                  "pred": outer[f["test"]], "y_eval": f["y_test"]}))
    df_out = pd.concat(recs, ignore_index=True).assign(family=label, target=target, scheme=scheme, scale=scale)
    return df_out, pd.DataFrame(rows_w)


def stack_with_round4_G(t_path, t_family, target, scheme, label):
    """New T component + the frozen round-4 G components (GE4_gblup_ext, GE5_rkhs_ext) -> NNLS stack.
    Only for the five round-4 targets (their G files exist); for other metabolites fit G components first."""
    paths = {t_family: t_path}
    for fam in G_FAMILIES:
        paths[fam] = r4_family_path(fam, target, scheme)
    return stack_any(paths, target, scheme, label)
