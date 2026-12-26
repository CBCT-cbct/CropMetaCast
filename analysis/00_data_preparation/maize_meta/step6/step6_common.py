"""step6 shared helpers (locked 2026-10-18 together with protocol_step6.json; its SHA-256 is recorded there).

Builds on step5_common (r5) without modifying it. Do NOT edit in place; copy a function into your own script and
declare the deviation if you need different behaviour.

New in step6
- Ratio targets (track R): log2(Glc/Suc), log2(Fru/Suc), log2(Hex/Suc) computed from the raw log2 GC-MS values
  (relative peak areas, 13C-ribitol normalised) for the 390 analysis lines (cubic()['Y85']) and the 989 extra lines
  (metabolome1379()). All other targets fall back to r5.labels_any (identical to step5).
- fold_data6 / extended_fold6 / save_preds6 / stack_any6: step5 functions generalised to ratio targets.
  For non-ratio targets they reproduce r5.fold_data_any / r5.extended_fold_any exactly (checked at freeze time).
- contrast_vs_repeats: A minus the mean of R repeated arms (e.g. random selections), fixed bootstrap weights.
- Training-set selection (track S): random, max-relationship, mean-relationship and greedy CDmean (simplified CD
  without the mean contrast; GBLUP with lambda = sigma_e^2 / sigma_g^2, label-free default lambda = 1, i.e. h2 = 0.5).

Conventions are unchanged from rounds 4-5 (a390 / 'all' index spaces, L1 labels, standard prediction files with
outer-test rows and inner out-of-fold rows). Every CUBIC model keeps the genotype components (user requirement).
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import nnls

R5DIR = r"data/cubic/meta/step5"
R6DIR = r"data/cubic/meta/step6"
for _d in (R5DIR, R6DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import step5_common as r5  # noqa: E402

r4, r3c, cc, pcm = r5.r4, r5.r3c, r5.cc, r5.pcm
OUT4, OUT5 = r5.OUT4, r5.OUT5
OUT6 = os.path.join(r3c.ROOT, "reports", "step6_20261018")
SEED = 20261018
SCHEMES = r5.SCHEMES
PRIMARY = r5.PRIMARY
FINE_ALPHAS = r5.FINE_ALPHAS
MIN_GAIN = r5.MIN_GAIN
THREADS = {"second_cohort": 4, "targeted": 6, "ratio": 6}
# Both download locations resolve to the same relative directory in this distribution.
DOWNLOAD_FALLBACK = r"data/cubic/external/step6"
DOWNLOAD_PREFERRED = r"data/cubic/external/step6"

RATIOS = {
    "log2(Glc/Suc)": {"num": ["Glucose"], "den": "Sucrose", "file": "ratio_Glc_Suc", "zh": "Glucose/Sucrose"},
    "log2(Fru/Suc)": {"num": ["Fructose"], "den": "Sucrose", "file": "ratio_Fru_Suc", "zh": "Fructose/Sucrose"},
    "log2(Hex/Suc)": {"num": ["Glucose", "Fructose"], "den": "Sucrose", "file": "ratio_Hex_Suc", "zh": "(Glucose+Fructose)/Sucrose"},
}
PRIMARY_RATIOS = ["log2(Glc/Suc)", "log2(Fru/Suc)"]
_cache = {}


def limit_threads(n):
    return r4.limit_threads(n)


def sha256(path):
    return r5.sha256(path)


def out_dir(track):
    d = os.path.join(OUT6, track)
    os.makedirs(os.path.join(d, "preds"), exist_ok=True)
    return d


def download_dir(track):
    """Writable download folder for a track: the external data drive when writable, else the fallback folder (report which)."""
    for root in (DOWNLOAD_PREFERRED, DOWNLOAD_FALLBACK):
        d = os.path.join(root, track)
        try:
            os.makedirs(d, exist_ok=True)
            probe = os.path.join(d, ".write_probe")
            with open(probe, "w") as f:
                f.write("ok")
            os.remove(probe)
            return d
        except OSError:
            continue
    raise OSError("no writable download folder")


# ---------------------------------------------------------------- targets and labels
def is_ratio(target):
    return target in RATIOS


def ratio_from_table(df, target):
    """Ratio target from a table with CUBIC-named raw log2 columns (rows = lines)."""
    spec = RATIOS[target]
    num = df[spec["num"]].to_numpy(dtype=np.float64)
    lnum = num[:, 0] if num.shape[1] == 1 else np.log2(np.power(2.0, num).sum(1))
    return lnum - df[spec["den"]].to_numpy(dtype=np.float64)


def file_name6(target):
    return RATIOS[target]["file"] if is_ratio(target) else r5.file_name(target)


def labels6(target):
    """Raw label vector in a390 order (ratio targets computed; others as r5.labels_any)."""
    if is_ratio(target):
        return ratio_from_table(r4.cubic()["Y85"], target)
    return r5.labels_any(target)


def ext_labels6(target):
    """Raw label vector for the 989 extra lines in extended_lines_989.csv order."""
    m85 = r5.metabolome1379().loc[r4.extended().line]
    if is_ratio(target):
        return ratio_from_table(m85, target)
    return m85[r5.cubic_name(target)].to_numpy(dtype=np.float64)


def fold_data6(target, scheme, k, scale="L1"):
    cu = r4.cubic()
    y = labels6(target)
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


def extended_fold6(target, scheme, k, scale="L1", tau=None, extras_subset=None):
    """r5.extended_fold_any generalised to ratio targets (same rules: tau=None -> fixed r4.TAU on the genetic
    scheme; np.inf -> no relatedness filter; extras_subset = positions 0..988 allowed to enter training)."""
    base = fold_data6(target, scheme, k, scale)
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
    yall = np.concatenate([labels6(target), ext_labels6(target)])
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


# ---------------------------------------------------------------- prediction files and stacking
def save_preds6(track, family, target, scheme, outer_pred, inner_oof, selections, note="", scale="L1"):
    """Standard file under OUT6/<track>/preds/<family>__<file_name6>__<scheme>__<scale>.csv (step5 layout)."""
    cu = r4.cubic()
    rows = []
    for k in range(5):
        f = fold_data6(target, scheme, k, scale)
        rows.append(pd.DataFrame({"line": cu["ids"][f["test"]], "outer_fold": k, "role": "test",
                                  "pred": np.asarray(outer_pred, float)[f["test"]], "y_eval": f["y_test"]}))
        if inner_oof is not None:
            rows.append(pd.DataFrame({"line": cu["ids"][f["train"]], "outer_fold": k, "role": "inner_oof",
                                      "pred": np.asarray(inner_oof[k], float), "y_eval": f["y_train"]}))
    df = pd.concat(rows, ignore_index=True).assign(family=family, target=target, scheme=scheme, scale=scale, note=note)
    fn = os.path.join(out_dir(track), "preds", f"{family}__{file_name6(target)}__{scheme}__{scale}.csv")
    df.to_csv(fn, index=False)
    if selections is not None:
        pd.DataFrame([dict(outer_fold=k, **{kk: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                                            for kk, v in s.items()}) for k, s in enumerate(selections)]).assign(
            family=family, target=target, scheme=scheme, scale=scale).to_csv(fn.replace(".csv", "__selections.csv"),
                                                                             index=False)
    return fn


def _nnls_intercept(Z, y):
    zm, ym = Z.mean(0), y.mean()
    w, _ = nnls(Z - zm, y - ym)
    return ym - zm @ w, w


def stack_any6(paths, target, scheme, label, scale="L1"):
    """Same algorithm as r5.stack_any (NNLS with intercept on inner OOF predictions, per outer fold), with labels
    from fold_data6. Returns (test-row standard DataFrame, per-fold weight table)."""
    ids = r4.cubic()["ids"]
    dfs = {fam: pd.read_csv(p) for fam, p in paths.items()}
    outer = np.full(len(ids), np.nan)
    rows_w, recs = [], []
    for k in range(5):
        f = fold_data6(target, scheme, k, scale)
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


evaluate = r5.evaluate
contrast = r5.contrast
outer_vectors = r5.outer_vectors
contrast_table = r5.contrast_table


def contrast_vs_repeats(df_a, dfs_b):
    """dR2 = R2(A) - mean_r R2(B_r) on identical rows; bootstrap distribution of the same statistic with the locked
    Ward-50 cluster weights (B = 10,000); two-sided bootstrap p (floor 1/B). Also returns dr (Pearson)."""
    ya, pa = outer_vectors(df_a)
    pbs = []
    for d in dfs_b:
        yb, pb = outer_vectors(d)
        assert np.allclose(ya, yb, equal_nan=True), "evaluation labels differ between arms"
        pbs.append(pb)
    Pb = np.column_stack(pbs)
    m = np.isfinite(ya) & np.isfinite(pa) & np.isfinite(Pb).all(1)
    W = r3c.weights(r4.cubic(), m)
    yy = ya[m]
    P = np.column_stack([pa[m], Pb[m]])
    out = {}
    for nm, bfun, pfun in (("R2", cc.weighted_r2, pcm.r2), ("r", cc.weighted_corr, r3c.pearson)):
        b = bfun(W, yy, P)
        d = b[:, 0] - b[:, 1:].mean(1)
        est = pfun(yy, P[:, 0]) - np.mean([pfun(yy, P[:, j]) for j in range(1, P.shape[1])])
        p = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))
        out.update({f"d{nm}": float(est), f"d{nm}_lo": float(np.percentile(d, 2.5)),
                    f"d{nm}_hi": float(np.percentile(d, 97.5)), f"p_{nm}": max(p, 1.0 / len(d))})
    out["n_repeats"] = P.shape[1] - 1
    return out


# ---------------------------------------------------------------- training-set selection (track S)
def grm():
    """(ids in 'all' order, 1,379 x 1,379 label-free VanRaden GRM)."""
    return r4.grm_all()


def maxrel_scores(K, target_idx, cand_idx):
    return K[np.ix_(np.asarray(cand_idx), np.asarray(target_idx))].max(1)


def meanrel_scores(K, target_idx, cand_idx):
    return K[np.ix_(np.asarray(cand_idx), np.asarray(target_idx))].mean(1)


def select_top(scores, cand_idx, m):
    """Top-m candidates by score (descending; ties broken by candidate index)."""
    cand_idx = np.asarray(cand_idx)
    order = np.lexsort((cand_idx, -np.asarray(scores)))
    return np.sort(cand_idx[order[:m]])


def select_random(cand_idx, m, seed):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(np.asarray(cand_idx), size=m, replace=False))


def cd_values(K, target_idx, train_idx, lam=1.0):
    """Per-target CD = 1 - PEV / K_tt with PEV = K_tt - K_tT (K_TT + lam I)^-1 K_Tt (simplified CD, no contrast)."""
    t, T = np.asarray(target_idx), np.asarray(train_idx)
    KtT = K[np.ix_(t, T)]
    A = K[np.ix_(T, T)] + lam * np.eye(len(T))
    pev = np.diag(K)[t] - np.einsum("ij,ji->i", KtT, np.linalg.solve(A, KtT.T))
    return 1.0 - pev / np.diag(K)[t]


def select_cdmean(K, target_idx, train_idx, cand_idx, m, lam=1.0):
    """Greedy forward selection maximising mean CD of the target lines given (train_idx + selected candidates).

    Exact rank-one updates of the joint posterior covariance of targets and candidates: adding candidate c reduces
    PEV_t by C_tc^2 / (C_cc + lam). Returns the selected candidate indices in selection order."""
    t, T, c = np.asarray(target_idx), np.asarray(train_idx), np.asarray(cand_idx)
    U = np.concatenate([t, c])
    KUT = K[np.ix_(U, T)]
    A = K[np.ix_(T, T)] + lam * np.eye(len(T))
    C = K[np.ix_(U, U)] - KUT @ np.linalg.solve(A, KUT.T)
    nt = len(t)
    kt = np.diag(K)[t]
    avail = np.ones(len(c), bool)
    chosen = []
    for _ in range(int(m)):
        Ctc = C[:nt, nt:]
        gain = (Ctc ** 2 / kt[:, None]).sum(0) / (np.diag(C)[nt:] + lam)
        gain[~avail] = -np.inf
        j = int(np.argmax(gain))
        chosen.append(j)
        avail[j] = False
        cj = C[:, nt + j].copy()
        C -= np.outer(cj, cj) / (cj[nt + j] + lam)
    return c[np.asarray(chosen, int)]
