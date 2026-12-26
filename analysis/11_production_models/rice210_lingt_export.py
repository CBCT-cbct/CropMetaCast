"""rice210_lingt_export.py -- re-export of the Rice210 LIN-GT production models.

The production run stored only the stack weights (wT, wG, b0) of each LIN-GT model. This script
replays the `final` scheme of rice_production_run.py for the LIN-GT targets with the UNMODIFIED production
library (rice_production_lib.py: same data, same inner-fold seeds [BASE_SEED, 3, 4, target_index, 0], same
functions gblup_fit / ridge_fit / stack_fit), checks the replay against the production record
(stored wT/wG/b0, stored inner-CV MSE of LIN-G / LIN-T / LIN-GT, stored training-line predictions
of the final model) and writes, per model, everything needed to predict new lines:
  component_G : GBLUP dual weights alpha, intercept beta0, REML delta, training rows
  component_T : ridge dual weights, training mean of y, ridge fraction, training rows
  stack       : wT, wG, b0 (the STORED production values)
  interval    : level, q90 (0.9 quantile of pooled |y - OOF| over the two random 5-fold repeats)
                of the final production out-of-fold predictions; the pre-KRR value is kept alongside
and one shared reference (feature identifiers and order, centring / scaling statistics).
No candidate is re-selected and no accuracy is recomputed for reporting; accuracy and q90 are
recomputed from the stored production out-of-fold predictions only to check the model cards.

--grid selects the hyperparameter grids of the replay: "v1.0" (default) is the released code path and
reproduces the v1.0 bundles; "v1.1" uses the named grid configuration of rice_production_lib
(GRID_CONFIGS, the corrected grids) and must be paired with the production record of a v1.1 run.
--fallback_json additionally refits the genotype-only fallback (LIN-G, REML GBLUP on all lines, same
inner levels) of every target with the same grids and writes its parameters in the format read by
rice_production_cards.py --fallback_json.

Resumable: one record file per finished target under <out>/records; finished targets are skipped.
"""
from __future__ import annotations
import os
import sys
import json
import time
import hashlib
import argparse

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.linalg import eigh
from joblib import Parallel, delayed

BASE_SEED = 20261133
SCHEME_CODE_FINAL = 4
EXPORT_FORMAT = "production_rice210_lingt_reexport_v2"
DATASET = "Rice210"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def t_shared_state(rl, T_raw):
    """Training-side T algebra of rice_production_lib.ridge_fit / DualRidgePath for the final scheme
    (all rows train, no missing label): standardise, centre, energy-scale, centre again."""
    n = T_raw.shape[0]
    rows = np.arange(n)
    st = rl.feature_state(T_raw[rows])
    Xa, cols = rl.feature_matrix(T_raw, rows, st)
    c1 = Xa.mean(axis=0)
    a = Xa - c1
    energy = float(np.mean(np.sum(a * a, axis=1)))
    a = a / np.sqrt(energy)
    c2 = a.mean(axis=0)
    a = a - c2
    v, U = eigh(a @ a.T)
    return dict(cols=cols, mean=st["mean"][cols], scale=st["scale"][cols], c1=c1, energy=energy, c2=c2,
                a=a, Xa=Xa, v=np.maximum(v, 0), U=U, n=n)


def g_shared_state(rl, G_raw):
    """Standardised-linear, Gower-normalised genomic kernel as stored in Rice210.npz (K_G)."""
    n = G_raw.shape[0]
    rows = np.arange(n)
    st = rl.feature_state(G_raw[rows])
    Z, cols = rl.feature_matrix(G_raw, rows, st)
    K = (Z @ Z.T) / Z.shape[1]
    P = np.eye(n) - 1.0 / n
    scale = float(np.trace(P @ K @ P) / (n - 1))
    return dict(cols=cols, mean=st["mean"][cols], scale=st["scale"][cols], Z=Z, gower_scale=scale, K=K / scale)


def fit_components(rl, K_G, T_raw, y, levels, grid):
    """LIN-G and LIN-T fits of one target: the released single-grid functions for "v1.0", the
    named grid configuration of the production library otherwise."""
    if grid == "v1.0":
        return rl.gblup_fit(K_G, y, levels), (rl.ridge_fit(T_raw, y, levels) if T_raw is not None else None)
    plan = rl.GridPlan((grid,))
    rG = rl.gblup_fit_multi(K_G, y, levels, plan)[grid]
    rT = rl.ridge_fit_multi(T_raw, y, levels, plan)[grid] if T_raw is not None else None
    return rG, rT


def refit_g_only(ti, name, y, K_G, scripts_dir, grid="v1.0"):
    """Genotype-only fallback (LIN-G) of one target, refitted on all lines exactly as the final scheme
    fits LIN-G; parameters in the format of rice_production_cards.py --fallback_json."""
    sys.path.insert(0, scripts_dir)
    import rice_production_lib as rl
    all_idx = np.arange(len(y))
    levels = rl.build_levels(all_idx, all_idx, inner_seed=[BASE_SEED, 3, SCHEME_CODE_FINAL, int(ti), 0])
    rG, _ = fit_components(rl, K_G, None, y, levels, grid)
    f = rG["final_fit"]
    return int(ti), name, dict(family="LIN-G", delta=float(f["delta"]), beta0=float(f["beta0"]),
                               alpha=[float(v) for v in np.asarray(f["alpha"], float)], h2=float(f["h2"]),
                               final_train_rows=[int(v) for v in np.asarray(rG["final_train_rows"])])


def refit_target(ti, name, y, K_G, T_raw, scripts_dir, grid="v1.0"):
    sys.path.insert(0, scripts_dir)
    import rice_production_lib as rl
    n = len(y)
    all_idx = np.arange(n)
    levels = rl.build_levels(all_idx, all_idx, inner_seed=[BASE_SEED, 3, SCHEME_CODE_FINAL, int(ti), 0])
    rG, rT = fit_components(rl, K_G, T_raw, y, levels, grid)
    s = rl.stack_fit(rG, rT, y, all_idx)
    return dict(ti=int(ti), name=name,
                pred=np.asarray(s["pred"], float), pred_G=np.asarray(rG["pred"], float),
                pred_T=np.asarray(rT["pred"], float),
                wT=float(s["wT"]), wG=float(s["wG"]), b0=float(s["b0"]),
                inner_mse={"LIN-G": float(rG["inner_mse"]), "LIN-T": float(rT["inner_mse"]),
                           "LIN-GT": float(s["inner_mse"])},
                frac=float(rT["frac"]), delta=float(rG["final_fit"]["delta"]), h2=float(rG["final_fit"]["h2"]),
                beta0=float(rG["final_fit"]["beta0"]), alpha=np.asarray(rG["final_fit"]["alpha"], float),
                g_rows=np.asarray(rG["final_train_rows"], np.int64),
                t_rows=np.asarray(rT["final_train_rows"], np.int64),
                t_mask_all=bool(np.all(rT["final_train_mask"])))


def predict_from_files(bundle_path, ref, G_new, T_new, G_train, T_train):
    """Independent of rice_production_lib: prediction of new rows from the saved bundle + shared reference +
    the raw training matrices (dual form), and from primal coefficients derived from them."""
    with np.load(bundle_path, allow_pickle=False) as z:
        b = {k: z[k] for k in z.files}
    # ---- G component (GBLUP, standardised-linear Gower kernel)
    gc, gm, gs = ref["G_cols"], ref["G_mean"], ref["G_scale"]
    Ztr = (np.where(np.isfinite(G_train[:, gc]), G_train[:, gc], gm) - gm) / gs
    Znew = (np.where(np.isfinite(G_new[:, gc]), G_new[:, gc], gm) - gm) / gs
    g_rows = b["component_G__final_train_rows"]
    p = len(gc)
    scale = float(ref["G_gower_scale"])
    Kc = (Znew @ Ztr[g_rows].T) / p / scale
    pg_dual = float(b["component_G__beta0"]) + Kc @ b["component_G__alpha"]
    g_coef = (Ztr[g_rows].T @ b["component_G__alpha"]) / p / scale
    pg_primal = float(b["component_G__beta0"]) + Znew @ g_coef
    # ---- T component (dual ridge)
    tc, tm, ts = ref["T_cols"], ref["T_mean"], ref["T_scale"]
    c1, c2, sq = ref["T_center"], ref["T_center2"], np.sqrt(float(ref["T_energy"]))
    t_rows = b["component_T__final_train_rows"]

    def proj(X):
        x = X[:, tc]
        return ((np.where(np.isfinite(x), x, tm) - tm) / ts - c1) / sq - c2
    a = proj(T_train)[t_rows]
    bn = proj(T_new)
    dual = b["component_T__dual"]
    pt_dual = float(b["component_T__y_mean"]) + (bn @ a.T) @ dual
    beta = a.T @ dual
    pt_primal = float(b["component_T__y_mean"]) + bn @ beta
    wT, wG, b0 = float(b["wT"]), float(b["wG"]), float(b["b0"])
    return dict(dual=b0 + wT * pt_dual + wG * pg_dual, primal=b0 + wT * pt_primal + wG * pg_primal,
                G=pg_dual, T=pt_dual)


def r2_score(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    yt = y[m]
    return float(1.0 - np.sum((yt - p[m]) ** 2) / np.sum((yt - yt.mean()) ** 2))


def pearson(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    return float(np.corrcoef(y[m], p[m])[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rice_dir", required=True, help="production tree (data/, scripts/, out_krr/)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--feature_ids", required=True)
    ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=-1, help="smoke test: only the first N LIN-GT targets")
    ap.add_argument("--pre_subdir", default="out", help="worker outputs before the KRR candidate was added")
    ap.add_argument("--prod_subdir", default="out_krr", help="production worker outputs (out_krr = final, KRR-patched)")
    ap.add_argument("--grid", default="v1.0",
                    help="hyperparameter grids of the replay (v1.0 = released code path); must match the production record")
    ap.add_argument("--fallback_json", default=None,
                    help="also refit the genotype-only (LIN-G) fallback of every target and write its parameters here")
    ap.add_argument("--targets_file", default=None,
                    help="export only the LIN-G+T targets listed in this file (one name per line)")
    args = ap.parse_args()
    t0 = time.time()
    scripts_dir = os.path.join(args.rice_dir, "scripts")
    sys.path.insert(0, scripts_dir)
    import rice_production_lib as rl
    if args.grid != "v1.0" and args.grid not in getattr(rl, "GRID_CONFIGS", {}):
        raise SystemExit(f"rice_production_lib in {scripts_dir} has no grid configuration {args.grid!r}")
    frac_grid = (np.asarray(rl.RIDGE_FRAC_GRID, float) if args.grid == "v1.0"
                 else np.asarray(rl.GRID_CONFIGS[args.grid]["ridge_frac"], float))

    models_dir = os.path.join(args.out_dir, "models")
    ref_dir = os.path.join(models_dir, "references")
    rec_dir = os.path.join(args.out_dir, "records")
    tab_dir = os.path.join(args.out_dir, "tables")
    for d in (models_dir, ref_dir, rec_dir, tab_dir):
        os.makedirs(d, exist_ok=True)

    data_path = os.path.join(args.rice_dir, "data", f"{DATASET}.npz")
    z = np.load(data_path, allow_pickle=True)
    Y = np.asarray(z["Y"], float)
    K_G = np.asarray(z["K_G"], float)
    T_raw = np.asarray(z["T_raw"], np.float32)      # same dtypes as rice_production_run.py
    G_raw = np.asarray(z["G_raw"], np.float32)
    targets = [str(x) for x in z["targets"]]
    line_ids = [str(x) for x in z["ids"]]
    n = Y.shape[0]
    assert np.isfinite(Y).all() and np.isfinite(T_raw).all() and np.isfinite(G_raw).all()

    prod_dir = os.path.join(args.rice_dir, args.prod_subdir)
    with open(os.path.join(prod_dir, f"{DATASET}_final.json"), encoding="utf-8") as f:
        final = json.load(f)
    selections, diagnostics = final["selections"], final["diagnostics"]
    fz = np.load(os.path.join(prod_dir, f"{DATASET}_final.npz"), allow_pickle=True)
    final_pred = {str(nm): fz["oof"][i] for i, nm in enumerate(fz["target_names"])}
    oof = {}
    for scheme in ("random0", "random1", "genetic"):
        sz = np.load(os.path.join(prod_dir, f"{DATASET}_{scheme}.npz"), allow_pickle=True)
        oof[scheme] = {str(nm): sz["oof"][i] for i, nm in enumerate(sz["target_names"])}
    # Out-of-fold predictions written BEFORE the KRR candidate was added (out/). The model
    # cards of the non-KRR models still carry accuracy and q90 computed from these.
    oof_pre = {}
    for scheme in ("random0", "random1", "genetic"):
        sz = np.load(os.path.join(args.rice_dir, args.pre_subdir, f"{DATASET}_{scheme}.npz"), allow_pickle=True)
        oof_pre[scheme] = {str(nm): sz["oof"][i] for i, nm in enumerate(sz["target_names"])}

    lingt = [(ti, nm) for ti, nm in enumerate(targets) if selections[nm]["selected"] == "LIN-GT"]
    print(f"LIN-GT targets in the production final selection: {len(lingt)} of {len(targets)}", flush=True)
    if args.targets_file:
        keep = set(open(args.targets_file, encoding="utf-8").read().split())
        missing = sorted(keep - {nm for _, nm in lingt})
        if missing:
            raise SystemExit(f"not LIN-GT in the production record: {missing[:5]}")
        lingt = [(ti, nm) for ti, nm in lingt if nm in keep]
        print(f"restricted to {len(lingt)} targets listed in {args.targets_file}", flush=True)
    if args.limit > 0:
        lingt = lingt[:args.limit]

    # ---------------- shared state and reference
    ts = t_shared_state(rl, T_raw)
    gs = g_shared_state(rl, G_raw)
    k_diff = float(np.abs(gs["K"] - K_G).max())
    print(f"rebuilt K_G vs stored K_G max abs diff {k_diff:.3e}; T kept {len(ts['cols'])}/{T_raw.shape[1]}, "
          f"G kept {len(gs['cols'])}/{G_raw.shape[1]}", flush=True)
    ids = np.load(args.feature_ids, allow_pickle=False)
    assert ids["G_ids"].shape == (G_raw.shape[1],) and ids["T_ids"].shape == (T_raw.shape[1],)
    assert [str(x) for x in ids["line_ids"]] == line_ids
    ref_path = os.path.join(ref_dir, f"{DATASET}_LINGT_reference.npz")
    if not os.path.exists(ref_path):
        tmp = ref_path + ".tmp.npz"
        np.savez_compressed(
            tmp, export_format=np.asarray(EXPORT_FORMAT),
            G_ids=ids["G_ids"], T_ids=ids["T_ids"], train_line_ids=np.asarray(line_ids),
            feature_id_source=ids["source"], feature_id_source_sha256=ids["source_sha256"],
            G_cols=gs["cols"].astype(np.int64), G_mean=gs["mean"], G_scale=gs["scale"],
            G_gower_scale=np.asarray(gs["gower_scale"]), G_n_kept=np.asarray(len(gs["cols"]), np.int64),
            T_cols=ts["cols"].astype(np.int64), T_mean=ts["mean"], T_scale=ts["scale"],
            T_center=ts["c1"], T_energy=np.asarray(ts["energy"]), T_center2=ts["c2"],
            training_data_sha256=np.asarray(sha256_file(data_path)))
        os.replace(tmp, ref_path)
    with np.load(ref_path, allow_pickle=False) as rz:
        ref = {k: rz[k] for k in rz.files}

    # ---------------- refit (replay of the production final scheme), resumable
    todo = [(ti, nm) for ti, nm in lingt if not os.path.exists(os.path.join(rec_dir, f"{nm}.json"))]
    print(f"to refit: {len(todo)} (already done: {len(lingt) - len(todo)})", flush=True)
    G64, T64 = np.asarray(G_raw, float), np.asarray(T_raw, float)
    for start in range(0, len(todo), 48):
        chunk = todo[start:start + 48]
        res = Parallel(n_jobs=args.n_jobs, backend="loky", batch_size=1)(
            delayed(refit_target)(ti, nm, Y[:, ti], K_G, T_raw, scripts_dir, args.grid) for ti, nm in chunk)
        for r in res:
            ti, nm, y = r["ti"], r["name"], Y[:, r["ti"]]
            stored = selections[nm]["params"]
            diag = diagnostics[nm][0]
            assert diag["selected"] == "LIN-GT" and r["t_mask_all"]
            assert np.array_equal(r["g_rows"], np.arange(n)) and np.array_equal(r["t_rows"], np.arange(n))
            # dual ridge weights from the shared eigendecomposition (same algebra as DualRidgePath.path)
            ybar = float(np.mean(y))
            dual = ts["U"] @ ((ts["U"].T @ (y - ybar)) / (ts["v"] + n * r["frac"]))
            # interval and accuracy from the STORED production out-of-fold predictions
            pooled = np.concatenate([np.abs(y - oof[k][nm]) for k in ("random0", "random1")])
            q90 = float(np.quantile(pooled, 0.9))
            pooled_pre = np.concatenate([np.abs(y - oof_pre[k][nm]) for k in ("random0", "random1")])
            q90_pre = float(np.quantile(pooled_pre, 0.9))
            bundle_path = os.path.join(models_dir, f"{DATASET}__{nm}.npz")
            tmp = bundle_path + ".tmp.npz"
            np.savez_compressed(
                tmp, family=np.asarray("LIN-GT"), export_format=np.asarray(EXPORT_FORMAT),
                target=np.asarray(nm), target_index=np.asarray(ti, np.int64),
                wT=np.asarray(float(stored["wT"])), wG=np.asarray(float(stored["wG"])), b0=np.asarray(float(stored["b0"])),
                component_G__beta0=np.asarray(r["beta0"]), component_G__alpha=r["alpha"],
                component_G__delta=np.asarray(r["delta"]), component_G__h2=np.asarray(r["h2"]),
                component_G__final_train_rows=r["g_rows"],
                component_T__y_mean=np.asarray(ybar), component_T__dual=dual,
                component_T__frac=np.asarray(r["frac"]), component_T__final_train_rows=r["t_rows"],
                # interval__q90 is the final production value (out-of-fold residuals of the candidate set
                # that includes KRR; equals tables/Rice210_conformal.csv and the model card).
                # interval__q90_superseded_pre_krr is the value the cards carried before 2026-11-19.
                interval__level=np.asarray(0.9), interval__q90=np.asarray(q90),
                interval__q90_superseded_pre_krr=np.asarray(q90_pre),
                interval__n=np.asarray(len(pooled), np.int64))
            os.replace(tmp, bundle_path)
            # ---- verification from the files just written (independent code path)
            ex = predict_from_files(bundle_path, ref, G64, T64, G64, T64)
            prod = np.asarray(final_pred[nm], float)
            rec = dict(
                target=nm, target_index=ti, bundle_file=os.path.basename(bundle_path),
                bundle_sha256=sha256_file(bundle_path),
                stored_wT=float(stored["wT"]), stored_wG=float(stored["wG"]), stored_b0=float(stored["b0"]),
                replay_wT=r["wT"], replay_wG=r["wG"], replay_b0=r["b0"],
                max_abs_diff_stack_weights=float(max(abs(r["wT"] - stored["wT"]), abs(r["wG"] - stored["wG"]),
                                                     abs(r["b0"] - stored["b0"]))),
                ridge_frac=r["frac"], ridge_frac_grid_index=int(np.argmin(np.abs(frac_grid - r["frac"]))),
                ridge_frac_at_grid_edge=bool(r["frac"] in (frac_grid[0], frac_grid[-1])),
                reml_delta=r["delta"], h2=r["h2"],
                inner_mse_replay=r["inner_mse"],
                inner_mse_stored={k: diag["inner_mse"].get(k) for k in ("LIN-G", "LIN-T", "LIN-GT")},
                max_rel_diff_inner_mse=float(max((abs(r["inner_mse"][k] - diag["inner_mse"][k]) / abs(diag["inner_mse"][k]))
                                                 if diag["inner_mse"].get(k) else float("inf")
                                                 for k in ("LIN-G", "LIN-T", "LIN-GT"))),
                max_abs_diff_refit_vs_production_final_pred=float(np.abs(r["pred"] - prod).max()),
                max_abs_diff_export_dual_vs_refit=float(np.abs(ex["dual"] - r["pred"]).max()),
                max_abs_diff_export_primal_vs_refit=float(np.abs(ex["primal"] - r["pred"]).max()),
                max_abs_diff_export_dual_vs_production_final_pred=float(np.abs(ex["dual"] - prod).max()),
                max_abs_diff_component_G=float(np.abs(ex["G"] - r["pred_G"]).max()),
                max_abs_diff_component_T=float(np.abs(ex["T"] - r["pred_T"]).max()),
                prediction_scale=float(np.abs(r["pred"]).max()), y_sd=float(np.std(y)),
                train_fit_r2=r2_score(y, r["pred"]),
                prod_r2_random0=r2_score(y, oof["random0"][nm]), prod_r2_random1=r2_score(y, oof["random1"][nm]),
                prod_r_random0=pearson(y, oof["random0"][nm]), prod_r_random1=pearson(y, oof["random1"][nm]),
                prod_r2_genetic=r2_score(y, oof["genetic"][nm]), prod_r_genetic=pearson(y, oof["genetic"][nm]),
                q90_from_stored_oof=q90, q90_n=int(len(pooled)),
                q90_from_pre_krr_oof=q90_pre, q90_pre_n=int(len(pooled_pre)),
                pre_r2_random0=r2_score(y, oof_pre["random0"][nm]), pre_r2_random1=r2_score(y, oof_pre["random1"][nm]),
                pre_r_random0=pearson(y, oof_pre["random0"][nm]), pre_r_random1=pearson(y, oof_pre["random1"][nm]),
                pre_r2_genetic=r2_score(y, oof_pre["genetic"][nm]), pre_r_genetic=pearson(y, oof_pre["genetic"][nm]))
            rec["pre_r2_random_mean"] = float(np.mean([rec["pre_r2_random0"], rec["pre_r2_random1"]]))
            rec["pre_r_random_mean"] = float(np.mean([rec["pre_r_random0"], rec["pre_r_random1"]]))
            rec["prod_r2_random_mean"] = float(np.mean([rec["prod_r2_random0"], rec["prod_r2_random1"]]))
            rec["prod_r_random_mean"] = float(np.mean([rec["prod_r_random0"], rec["prod_r_random1"]]))
            np.savez_compressed(os.path.join(rec_dir, f"{nm}.pred.tmp.npz"), refit_pred=r["pred"],
                                refit_pred_G=r["pred_G"], refit_pred_T=r["pred_T"], production_final_pred=prod)
            os.replace(os.path.join(rec_dir, f"{nm}.pred.tmp.npz"), os.path.join(rec_dir, f"{nm}.pred.npz"))
            tmpj = os.path.join(rec_dir, f"{nm}.json.tmp")
            with open(tmpj, "w", encoding="utf-8") as f:
                json.dump(rec, f)
            os.replace(tmpj, os.path.join(rec_dir, f"{nm}.json"))
        print(f"  refit {min(start + 48, len(todo))}/{len(todo)}  elapsed {time.time() - t0:.0f}s", flush=True)

    # ---------------- collect
    import csv
    recs, preds = [], {k: [] for k in ("refit_pred", "refit_pred_G", "refit_pred_T", "production_final_pred")}
    for ti, nm in lingt:
        with open(os.path.join(rec_dir, f"{nm}.json"), encoding="utf-8") as f:
            recs.append(json.load(f))
        with np.load(os.path.join(rec_dir, f"{nm}.pred.npz")) as pz:
            for k in preds:
                preds[k].append(pz[k])
    flat = []
    for r in recs:
        row = {k: v for k, v in r.items() if not isinstance(v, dict)}
        for k in ("LIN-G", "LIN-T", "LIN-GT"):
            row[f"inner_mse_replay_{k}"] = r["inner_mse_replay"][k]
            row[f"inner_mse_stored_{k}"] = r["inner_mse_stored"][k]
        flat.append(row)
    with open(os.path.join(tab_dir, "reexport_server_check.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)
    np.savez_compressed(os.path.join(tab_dir, "refit_predictions.npz"),
                        targets=np.asarray([nm for _, nm in lingt]), line_ids=np.asarray(line_ids),
                        **{k: np.vstack(v) for k, v in preds.items()})
    fallback = None
    if args.fallback_json:
        res = Parallel(n_jobs=args.n_jobs, backend="loky", batch_size=4)(
            delayed(refit_g_only)(ti, nm, Y[:, ti], K_G, scripts_dir, args.grid) for ti, nm in enumerate(targets))
        params = {nm: p for _, nm, p in sorted(res, key=lambda t: t[0])}
        tmp = args.fallback_json + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(params, f)
        os.replace(tmp, args.fallback_json)
        # for the LIN-G+T models the fallback is the genomic component of the exported bundle
        comp_diff = 0.0
        for r in recs:
            with np.load(os.path.join(models_dir, r["bundle_file"]), allow_pickle=False) as bz:
                p = params[r["target"]]
                comp_diff = max(comp_diff, float(np.max(np.abs(bz["component_G__alpha"] - np.asarray(p["alpha"])))),
                                abs(float(bz["component_G__beta0"]) - p["beta0"]), abs(float(bz["component_G__delta"]) - p["delta"]))
        fallback = dict(file=os.path.basename(args.fallback_json), sha256=sha256_file(args.fallback_json),
                        n_targets=len(params), max_abs_diff_vs_exported_component_G=comp_diff)
    summary = dict(
        grid=args.grid, fallback=fallback,
        n_models=len(recs), export_format=EXPORT_FORMAT, base_seed=BASE_SEED,
        rebuilt_K_G_vs_stored_max_abs_diff=k_diff,
        reference_file=os.path.basename(ref_path), reference_sha256=sha256_file(ref_path),
        production_inputs={p: sha256_file(os.path.join(args.rice_dir, p)) for p in (
            f"data/{DATASET}.npz", "scripts/rice_production_lib.py", f"{args.prod_subdir}/{DATASET}_final.json", f"{args.prod_subdir}/{DATASET}_final.npz",
            f"{args.prod_subdir}/{DATASET}_random0.npz", f"{args.prod_subdir}/{DATASET}_random1.npz", f"{args.prod_subdir}/{DATASET}_genetic.npz",
            f"{args.pre_subdir}/{DATASET}_random0.npz", f"{args.pre_subdir}/{DATASET}_random1.npz", f"{args.pre_subdir}/{DATASET}_genetic.npz")},
        feature_ids_sha256=sha256_file(args.feature_ids),
        max_over_models={k: float(max(r[k] for r in recs)) for k in recs[0] if k.startswith("max_")},
        n_export_dual_within_1e6=int(sum(r["max_abs_diff_export_dual_vs_refit"] <= 1e-6 for r in recs)),
        n_export_primal_within_1e6=int(sum(r["max_abs_diff_export_primal_vs_refit"] <= 1e-6 for r in recs)),
        n_replay_matches_production_pred_1e8=int(sum(r["max_abs_diff_refit_vs_production_final_pred"] <= 1e-8 for r in recs)),
        n_ridge_frac_at_grid_edge=int(sum(r["ridge_frac_at_grid_edge"] for r in recs)),
        versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                      scipy=__import__("scipy").__version__, sklearn=__import__("sklearn").__version__),
        wall_s=time.time() - t0)
    with open(os.path.join(tab_dir, "reexport_server_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(tab_dir, "sha256_manifest.csv"), "w", encoding="utf-8") as f:
        f.write("file,sha256,bytes\n")
        for r in recs:
            p = os.path.join(models_dir, r["bundle_file"])
            f.write(f"models/{r['bundle_file']},{r['bundle_sha256']},{os.path.getsize(p)}\n")
        f.write(f"models/references/{os.path.basename(ref_path)},{summary['reference_sha256']},{os.path.getsize(ref_path)}\n")
    print(json.dumps(summary, indent=1), flush=True)
    print("REEXPORT_DONE", flush=True)


if __name__ == "__main__":
    main()
