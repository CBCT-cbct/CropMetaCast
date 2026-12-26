"""Round-5 panel track (protocol_round5.json -> tracks.D_panel), D1 panel models.

Models per metabolite x scheme (CUBIC 390 analysis lines, frozen random / genetic Ward-25 partitions, L1 labels):
  panel_T_ridge   ridge_full_T pipeline of run_baseline_round4.py (kernel ridge on the standard full_T block, frozen
                  cc.nested_cv selection; inner OOF = selected alpha refitted on each inner-training split with the
                  outer-training L1 labels). Deployment variant (no technical hook).
  panel_T5_ridge  identical, with t_hook = r5.t5_hook() (flowcell means + sample-order spline removed from the
                  standardised T, training rows only) in every kernel build (inner and outer).
  panel_GE4       GE4_gblup_ext of run_genotype_round4.run_ext with r5.fold_data_any / r5.extended_fold_any (frozen tau),
                  extra-line labels from r5.metabolome1379().
  panel_GE5       GE5_rkhs_ext, same.
  panel_T5_GT     r5.stack_any(panel_T5_ridge, panel_GE4, panel_GE5)   (primary G+T model of the panel)
  panel_GT        r5.stack_any(panel_T_ridge, panel_GE4, panel_GE5)    (deployment G+T model)

Implementation notes (computation only; the estimators and selection rules are the frozen ones):
  * cc.build_blocks is label-free and deterministic: the T blocks of every split are built once (per hook) and reused
    for all metabolites; ridge_nested() re-implements the cc.nested_cv loop for the single full_T policy on these
    cached blocks (same label_fn, loss, tie rule, masked_ridge calls).
  * GE4/GE5: fit_select() of run_genotype_round4 vectorised over metabolites; masked_ridge_multi() performs exactly
    the operations of cc.masked_ridge per label column, sharing one eigendecomposition among columns with the same
    finite-label mask.  Both are checked against the round-4 files of the five round-4 targets (gates()).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.linalg import eigh

R5DIR = r"/work/maize/leaf/code"
if R5DIR not in sys.path:
    sys.path.insert(0, R5DIR)
import round5_common as r5  # noqa: E402

r4, r3c, cc = r5.r4, r5.r3c, r5.cc
TRACK = "panel"
OUT = r5.out_dir(TRACK)
CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)
ALPHAS_T = list(cc.ALPHAS)
ALPHAS_G = list(r4.FINE_ALPHAS)
H_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]
SCHEMES = r4.SCHEMES
LOGF = os.path.join(OUT, "run_log.txt")
FAM_T = {"std": "panel_T_ridge", "t5": "panel_T5_ridge"}


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# ----------------------------------------------------------------------------- metabolite sets
def panel20():
    """The 20 matched metabolites (WiDiv-style names, order of cubic()['Y'])."""
    return list(r4.cubic()["Y"].columns)


def ext66():
    """All CUBIC metabolites with < 20% missing labels among the 390 analysis lines (the same 66 also have < 20%
    missing among the 1,379 GC-MS lines). Matched metabolites keep their WiDiv-style names."""
    cu = r4.cubic()
    miss = cu["Y85"].isna().mean()
    keep = [m for m in cu["Y85"].columns if miss[m] < 0.2]
    widiv_of = {r5.cubic_name(t): t for t in panel20()}
    return [widiv_of.get(m, m) for m in keep]


def pred_path(family, target, scheme, scale="L1"):
    return os.path.join(OUT, "preds", f"{family}__{r5.file_name(target)}__{scheme}__{scale}.csv")


# ----------------------------------------------------------------------------- T blocks (label-free)
def t_hook(name):
    return None if name == "std" else r5.t5_hook()


def build_t_blocks(hook_name):
    """{(scheme, k, j)} -> (K_train, K_eval) of the T:full block; j = 0, 1, 2 inner splits, 'outer' = outer split."""
    fn = os.path.join(CACHE, f"tblocks_{hook_name}.npz")
    if os.path.exists(fn):
        z = np.load(fn)
        out = {}
        for key in z.files:
            s, k, j, which = key.split("__")
            jj = j if j == "outer" else int(j)
            out.setdefault((s, int(k), jj), [None, None])[0 if which == "K" else 1] = z[key]
        return {kk: tuple(v) for kk, v in out.items()}
    cu = r4.cubic()
    co = cu["co"]
    req = cc.KernelRequest(t_universes=("full",), need_G=False, t_hook=t_hook(hook_name))
    out = {}
    for s in SCHEMES:
        for part in cu["parts"][s]:
            k = int(part["outer"])
            for j, (tr, va) in enumerate(part["inner"]):
                out[(s, k, j)] = cc.build_blocks(co, tr, va, req)["T:full"]
            out[(s, k, "outer")] = cc.build_blocks(co, part["train"], part["test"], req)["T:full"]
    tmp = fn[:-4] + "_tmp.npz"
    np.savez(tmp, **{f"{s}__{k}__{j}__{w}": v[i] for (s, k, j), v in out.items() for i, w in enumerate(("K", "C"))})
    os.replace(tmp, fn)
    return out


def ridge_nested(target, scheme, blocks):
    """cc.nested_cv for the single policy full_T (alphas cc.ALPHAS, label_fn = L1 order residuals) on cached blocks,
    plus round-4 inner OOF. Returns outer preds (a390), eval labels, inner OOF list, selections."""
    cu = r4.cubic()
    y = r5.labels_any(target)
    lab = cc.order_residual_labels(y, cu["order"])
    all_alphas = sorted(set(ALPHAS_T))
    preds = np.full(len(y), np.nan)
    eval_labels = np.full(len(y), np.nan)
    inner_oof, sels = [], []
    for part in cu["parts"][scheme]:
        k = int(part["outer"])
        loss, count = np.zeros(len(all_alphas)), 0
        for j, (tr, va) in enumerate(part["inner"]):
            K, C = blocks[(scheme, k, j)]
            ytr_full, yva_full = lab(tr, va)
            ytr = np.asarray(ytr_full, dtype=np.float64)[tr]
            scale = cc._nanstd_scale(ytr)
            truth = np.asarray(yva_full, dtype=np.float64)[va]
            m = np.isfinite(truth)
            p, _ = cc.masked_ridge(K, C, ytr, all_alphas)
            loss += np.sum(((p[:, m] - truth[m]) / scale) ** 2, axis=1)
            count += int(m.sum())
        cands = [(loss[all_alphas.index(a)] / count, 0.0, 0.0, i, a) for i, a in enumerate(ALPHAS_T)]
        best = min(cands, key=lambda t: t[:4])
        a = best[4]
        K, C = blocks[(scheme, k, "outer")]
        ytr_full, yte_full = lab(part["train"], part["test"])
        ytr = np.asarray(ytr_full, dtype=np.float64)[part["train"]]
        eval_labels[part["test"]] = np.asarray(yte_full, dtype=np.float64)[part["test"]]
        P = cc.masked_ridge(K, C, ytr, all_alphas)[0]
        preds[part["test"]] = P[all_alphas.index(a)]
        f = r5.fold_data_any(target, scheme, k, "L1")
        oof = np.full(len(f["train"]), np.nan)
        for j, (itr, iva) in enumerate(f["inner"]):
            Ki, Ci = blocks[(scheme, k, j)]
            oof[iva] = cc.masked_ridge(Ki, Ci, f["y_train"][itr], [a])[0][0]
        inner_oof.append(oof)
        ai = ALPHAS_T.index(a)
        sels.append(dict(alpha=float(a), alpha_index=int(ai), kernel="T:full", inner_loss_std=float(best[0]),
                         inner_n=int(count), alpha_at_grid_edge=bool(ai in (0, len(ALPHAS_T) - 1)),
                         inner_oof_mse_outerL1=float(np.nanmean((oof - f["y_train"]) ** 2))))
    return preds, eval_labels, inner_oof, sels


def run_ridge(targets, hook_name, blocks=None, overwrite=False):
    blocks = blocks if blocks is not None else build_t_blocks(hook_name)
    fam = FAM_T[hook_name]
    note = ("ridge_full_T pipeline (run_baseline_round4.py) on cached cc.build_blocks"
            + ("; T5 hook: flowcell + sample order removed from T (r5.t5_hook)" if hook_name == "t5" else ""))
    done = []
    for t in targets:
        for s in SCHEMES:
            if not overwrite and os.path.exists(pred_path(fam, t, s)):
                continue
            p, ev, oof, sels = ridge_nested(t, s, blocks)
            fn = r5.save_preds(TRACK, fam, t, s, p, oof, sels, note=note)
            yv, _ = r5.outer_vectors(pd.read_csv(fn))
            assert np.allclose(yv, ev, equal_nan=True), "standard eval labels differ from nested-CV eval labels"
            done.append(fn)
    return done


# ----------------------------------------------------------------------------- GE4 / GE5 (vectorised fit_select)
def masked_ridge_multi(train, cross, Ymat, fractions=None, per_col=None):
    """cc.masked_ridge (sucrose_kernel_core_v1) for every column of Ymat, one eigendecomposition per finite-label mask.

    fractions: shared alpha fractions; per_col: optional list (one per column) of alpha-fraction lists.
    Returns (list of prediction arrays (n_alpha x n_eval) per column, list of effective_df arrays)."""
    train = np.asarray(train, dtype=np.float64)
    cross = np.asarray(cross, dtype=np.float64)
    Ymat = np.asarray(Ymat, dtype=np.float64)
    if not np.isfinite(train).all() or not np.isfinite(cross).all() or np.isinf(Ymat).any():
        raise ValueError("Nonfinite input, other than missing labels")
    masks = np.isfinite(Ymat)
    groups = {}
    for j in range(Ymat.shape[1]):
        groups.setdefault(masks[:, j].tobytes(), []).append(j)
    preds, edfs = [None] * Ymat.shape[1], [None] * Ymat.shape[1]
    for cols in groups.values():
        mask = masks[:, cols[0]]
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
        for j in cols:
            y = Ymat[:, j]
            fr = np.asarray(per_col[j] if per_col is not None else fractions, dtype=np.float64)
            y_mean = float(y[mask].mean())
            projected = vectors.T @ (y[mask] - y_mean)
            duals = vectors @ (projected[:, None] / (values[:, None] + len(y) * fr[None, :]))
            preds[j] = (y_mean + evaluation @ duals).T
            edfs[j] = 1. + np.sum(values[:, None] / (values[:, None] + len(y) * fr[None, :]), axis=0)
    return preds, edfs


def grm_d2(K, train, evaluation):
    """run_genotype_round4.grm_d2 (unchanged)."""
    d = np.diag(K)
    dtr = np.maximum(d[train][:, None] + d[train][None, :] - 2.0 * K[np.ix_(train, train)], 0.0)
    dtr = (dtr + dtr.T) / 2.0
    np.fill_diagonal(dtr, 0.0)
    dev = np.maximum(d[evaluation][:, None] + d[train][None, :] - 2.0 * K[np.ix_(evaluation, train)], 0.0)
    med = float(np.median(dtr[np.triu_indices(len(dtr), 1)]))
    return dtr, dev, med


def ext_kernels(which, K, a, b):
    """Uncentred (K_train, K_eval) for every config of GE4 (config 0.0) or GE5 (h grid)."""
    if which == "GE4":
        return {0.0: (K[np.ix_(a, a)], K[np.ix_(b, a)])}
    dtr, dev, med = grm_d2(K, a, b)
    return {h: (np.exp(-h * dtr / med), np.exp(-h * dev / med)) for h in H_GRID}


def run_ext_multi(targets, scheme, which, overwrite=False, log_every=True):
    """run_genotype_round4.run_ext for many metabolites at once (r5.extended_fold_any, frozen tau)."""
    fam = {"GE4": "panel_GE4", "GE5": "panel_GE5"}[which]
    targets = [t for t in targets if overwrite or not os.path.exists(pred_path(fam, t, scheme))]
    if not targets:
        return []
    t0 = time.time()
    _, K = r4.grm_all()
    configs = [0.0] if which == "GE4" else list(H_GRID)
    rank = (lambda c: 0.0) if which == "GE4" else (lambda h: h)
    na = len(ALPHAS_G)
    nt_ = len(targets)
    outer = {t: np.full(390, np.nan) for t in targets}
    inner_oof = {t: [] for t in targets}
    sels = {t: [] for t in targets}
    for k in range(5):
        es = [r5.extended_fold_any(t, scheme, k, "L1") for t in targets]
        fs = [r5.fold_data_any(t, scheme, k, "L1") for t in targets]
        e0, f0 = es[0], fs[0]
        n0 = len(f0["train"])
        for e, f in zip(es, fs):
            assert np.array_equal(e["train"], e0["train"]) and np.array_equal(e["test"], e0["test"])
            assert all(np.array_equal(a, a0) and np.array_equal(b, b0) for (a, b), (a0, b0) in zip(e["inner"], e0["inner"]))
            assert np.array_equal(e["train"][:n0], f["train"]) and np.array_equal(e["test"], f["test"])
            assert np.array_equal(e["y_test"], f["y_test"], equal_nan=True)
            for (a, b), (fa, fb) in zip(e["inner"], f["inner"]):
                assert np.array_equal(b, fb) and np.array_equal(a[:len(fa)], fa) and (a[len(fa):] >= n0).all()
        train, test = e0["train"], e0["test"]
        Ytr = np.column_stack([e["y_train"] for e in es])
        sse = {c: np.zeros((nt_, na)) for c in configs}
        oof = {c: np.full((nt_, na, len(train)), np.nan) for c in configs}
        count = np.zeros(nt_, dtype=int)
        for itr, iva in e0["inner"]:
            kern = ext_kernels(which, K, train[itr], train[iva])
            Yv = Ytr[iva]
            mv = np.isfinite(Yv)
            for c in configs:
                kk, cr, _ = cc.center_trace(*kern[c])
                P, _ = masked_ridge_multi(kk, cr, Ytr[itr], fractions=ALPHAS_G)
                for j in range(nt_):
                    m = mv[:, j]
                    sse[c][j] += np.sum((P[j][:, m] - Yv[m, j]) ** 2, axis=1)
                    oof[c][j][:, iva] = P[j]
            count += mv.sum(0)
            del kern
        best = []
        for j in range(nt_):
            cands = [(sse[c][j][jj] / count[j], -ALPHAS_G[jj], rank(c), i, jj) for i, c in enumerate(configs)
                     for jj in range(na)]
            loss, _, _, ib, jb = min(cands, key=lambda t: t[:3])
            best.append((float(loss), configs[ib], int(jb)))
        kern = ext_kernels(which, K, train, test)
        for c in configs:
            cols = [j for j in range(nt_) if best[j][1] == c]
            if not cols:
                continue
            kk, cr, _ = cc.center_trace(*kern[c])
            P, E = masked_ridge_multi(kk, cr, Ytr[:, cols], per_col=[[ALPHAS_G[best[j][2]]] for j in cols])
            for jj, j in enumerate(cols):
                t = targets[j]
                loss, cbest, jb = best[j]
                pred = P[jj][0]
                o = oof[cbest][j][jb]
                o390 = o[:n0]
                assert np.isfinite(o390).all() and np.isnan(o[n0:]).all() and np.isfinite(pred).all()
                outer[t][test] = pred
                inner_oof[t].append(o390)
                grid = {str(cc_): [float(v) for v in sse[cc_][j] / count[j]] for cc_ in configs}
                extra = dict(h=float(cbest)) if which == "GE5" else {}
                e = es[j]
                n_extra_inner = [int(len(a) - len(fa)) for (a, _), (fa, _) in zip(e["inner"], fs[j]["inner"])]
                sels[t].append(dict(**extra, alpha=float(ALPHAS_G[jb]), alpha_index=int(jb), inner_mse=float(loss),
                                    inner_n=int(count[j]), effective_df=float(E[jj][0]),
                                    alpha_at_grid_edge=bool(jb in (0, na - 1)), n_extra=int(e["n_extra"]),
                                    n_extra_finite_label=int(np.isfinite(e["y_train"][n0:]).sum()),
                                    n_extra_inner=n_extra_inner, n_train_outer=int(len(e["train"])),
                                    n_train_a390=int(n0), n_test=int(len(e["test"])), inner_mse_grid=grid))
        del kern, oof
        if log_every:
            log(f"{which} {scheme} fold {k} done for {nt_} metabolites ({time.time() - t0:.0f}s)")
    note = (("GBLUP on grm_1379" if which == "GE4" else "Gaussian kernel on grm_1379 distances")
            + "; extended training (a390 outer-training + allowed extras, r5.extended_fold_any, frozen tau); "
              "inner OOF = a390 rows; vectorised over metabolites")
    out = []
    for t in targets:
        out.append(r5.save_preds(TRACK, fam, t, scheme, outer[t], inner_oof[t], sels[t], note=note))
    return out


# ----------------------------------------------------------------------------- stacks and metrics
def stack_any_nan(paths, target, scheme, label, scale="L1"):
    """Copy of r5.stack_any with missing-label handling (declared deviation; identical output when labels are complete):
    the label-alignment checks use equal_nan=True and the NNLS weights are fitted on the outer-training rows with
    finite labels only. Test-row predictions are produced for every line."""
    ids = r4.cubic()["ids"]
    dfs = {fam: pd.read_csv(p) for fam, p in paths.items()}
    outer = np.full(len(ids), np.nan)
    rows_w, recs = [], []
    for k in range(5):
        f = r5.fold_data_any(target, scheme, k, scale)
        tr_ids, te_ids = ids[f["train"]], ids[f["test"]]
        Ztr, Zte = [], []
        for fam, df in dfs.items():
            d = df[df.outer_fold == k]
            io = d[d.role == "inner_oof"].set_index("line").loc[tr_ids]
            te = d[d.role == "test"].set_index("line").loc[te_ids]
            assert np.allclose(io.y_eval.to_numpy(), f["y_train"], equal_nan=True) and \
                np.allclose(te.y_eval.to_numpy(), f["y_test"], equal_nan=True), (fam, k)
            Ztr.append(io.pred.to_numpy(float))
            Zte.append(te.pred.to_numpy(float))
        Ztr, Zte = np.column_stack(Ztr), np.column_stack(Zte)
        ok = np.isfinite(Ztr).all(0) & np.isfinite(Zte).all(0)
        fams_k = [fm for fm, o in zip(dfs, ok) if o]
        fin = np.isfinite(f["y_train"])
        b0, w = r5._nnls_intercept(Ztr[fin][:, ok], f["y_train"][fin])
        outer[f["test"]] = b0 + Zte[:, ok] @ w
        rows_w.append(dict(outer_fold=k, intercept=b0, n_fit_rows=int(fin.sum()),
                           **{fm: float(x) for fm, x in zip(fams_k, w)}))
        recs.append(pd.DataFrame({"line": te_ids, "outer_fold": k, "role": "test",
                                  "pred": outer[f["test"]], "y_eval": f["y_test"]}))
    df_out = pd.concat(recs, ignore_index=True).assign(family=label, target=target, scheme=scheme, scale=scale)
    return df_out, pd.DataFrame(rows_w)


def run_stacks(targets, overwrite=False):
    """panel_T5_GT and panel_GT (r5.stack_any; stack_any_nan for metabolites with missing a390 labels);
    test rows only (stacks carry no inner OOF), weights per fold."""
    wrows = []
    for t in targets:
        has_nan = bool(np.isnan(r5.labels_any(t)).any())
        stacker = stack_any_nan if has_nan else r5.stack_any
        for s in SCHEMES:
            for label, tfam in (("panel_T5_GT", "panel_T5_ridge"), ("panel_GT", "panel_T_ridge")):
                fn = pred_path(label, t, s)
                paths = {tfam: pred_path(tfam, t, s), "panel_GE4": pred_path("panel_GE4", t, s),
                         "panel_GE5": pred_path("panel_GE5", t, s)}
                df, w = stacker(paths, t, s, label)
                if overwrite or not os.path.exists(fn):
                    df.assign(note=f"NNLS({tfam}, panel_GE4, panel_GE5) on inner OOF ("
                                   + ("stack_any_nan: finite-label rows" if has_nan else "r5.stack_any") + ")").to_csv(fn, index=False)
                wrows.append(w.assign(model=label, target=t, scheme=s, stacker=stacker.__name__))
    W = pd.concat(wrows, ignore_index=True)
    return W


def gates(log_fn=log):
    """Reproduction checks against round-4 files for the five round-4 targets."""
    out = {}
    for t in r4.TARGETS:
        for s in SCHEMES:
            for fam_new, fam_old in (("panel_T_ridge", "ridge_full_T"), ("panel_T5_ridge", "ridge_full_T_T5"),
                                     ("panel_GE4", "GE4_gblup_ext"), ("panel_GE5", "GE5_rkhs_ext")):
                a = pd.read_csv(pred_path(fam_new, t, s))
                b = pd.read_csv(r5.r4_family_path(fam_old, t, s))
                key = ["line", "outer_fold", "role"]
                m = a.merge(b, on=key, suffixes=("", "_r4"))
                assert len(m) == len(a) == len(b), (fam_new, t, s, len(a), len(b), len(m))
                out[f"{fam_new}|{t}|{s}"] = dict(max_abs_pred=float(np.max(np.abs(m.pred - m.pred_r4))),
                                                 max_abs_y=float(np.max(np.abs(m.y_eval - m.y_eval_r4))))
            g = r5.stack_any({"panel_T_ridge": pred_path("panel_T_ridge", t, s), "panel_GE4": pred_path("panel_GE4", t, s),
                              "panel_GE5": pred_path("panel_GE5", t, s)}, t, s, "x")[0]
            ref = r5.ref_preds("GT", t, s)
            mm = g.merge(ref[ref.role == "test"], on=["line", "outer_fold"], suffixes=("", "_r4"))
            out[f"panel_GT|{t}|{s}"] = dict(max_abs_pred=float(np.max(np.abs(mm.pred - mm.pred_r4))),
                                            max_abs_y=float(np.max(np.abs(mm.y_eval - mm.y_eval_r4))))
    return out
