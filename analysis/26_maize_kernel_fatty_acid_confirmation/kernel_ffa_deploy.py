"""kernel_ffa_deploy.py -- release-format bundles and cards for the maize kernel fatty-acid configurations
adopted on new outer folds (adoption.json of kernel_ffa_confirmation.py):
  log2(Oleic/Linoleic)  arm A3: G_stack_FE (GBLUP + RKHS + GBLUP with in-fold GWAS leads as fixed effects),
                        trained on L2 labels
  Linoleic acid         arm A4: G_stack (GBLUP + RKHS), trained on L2 labels
Grids, selection rules and label construction are those of the confirmed configuration (v1.0 grids).

Deployment follows the released kernel models: hyperparameters are chosen on the five stored random
folds over all lines (pooled MSE; ties: larger alpha, then smaller h), the NNLS stack is fitted on these
out-of-fold predictions, and every component is refitted on all lines. As in the tested nested procedure,
the L2 labels are fitted once on the full training set (here all lines) and reused within the selection
folds; the GWAS of the fixed-effect component is run on every fit set (each selection fold and the final
fit). Card accuracy and the 90% radius come from the adopted arm's out-of-fold predictions on the stored
release partitions, computed exactly as for the released cards (Ward-50 cluster bootstrap; genetic
outer-OOF residual calibration).

The bundles keep every field of the released bundle (applicability references are unchanged) and replace
the model fields; the fixed-effect component adds fe_* fields (lead marker columns and names, their
training mean and standard deviation, fixed-effect coefficients, kernel duals). Every bundle is reloaded
from disk and its in-sample prediction recomputed from the stored fields.

Usage (inside the analysis container; data options as kernel_ffa_confirmation.py):
  python kernel_ffa_deploy.py --setup ... --geno ... --kernel-code ... --fe-source ... --gwas-source ...
      --l2-source ... --stats-source ... --core-source ... --out CONFIRMATION_OUT
      --release-bundles MODELS_DIR --release-cards CARDS_DIR --conformal-source CONFORMAL_PY --dest STAGING_DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kernel_ffa_confirmation as kfc  # noqa: E402
from frozen_import import extract  # noqa: E402

ARMS = {"A3": dict(target="log2(Oleic/Linoleic)", fe=True, family="G_stack_FE"),
        "A4": dict(target="Linoleic acid", fe=False, family="G_stack")}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def discover(rt, K, G, rows, yy):
    """In-fold GWAS and clumping exactly as the tested fixed-effect component (MAF >= 0.05 on the fit rows)."""
    finite = np.isfinite(yy)
    effective, truth = rows[finite], yy[finite]
    raw = np.asarray(G[effective], dtype=np.float32)
    freq = np.nanmean(raw, axis=0) / 2
    keep = np.flatnonzero(np.minimum(freq, 1 - freq) >= .05)
    subK = K[np.ix_(effective, effective)]
    X = np.ones((len(effective), 1))
    null = rt.gw.lmm_null(truth, subK, X)
    partial = rt.gw.gls_scan(truth, raw[:, keep], subK, X, null=null)
    scan = {name: np.full(G.shape[1], np.nan) for name in partial}
    for name in partial:
        scan[name][keep] = partial[name]
    leads = rt.fe.clump(scan, G, effective, rt._chrom, rt._pos, kfc.FE_THRESHOLD)
    return [int(m) for m in leads], dict(n_fit=int(len(effective)), n_maf_pass=int(len(keep)), h2=float(null["h2"]),
                                         leads=[int(m) for m in leads], p=[float(scan["p"][m]) for m in leads])


def fe_final(rt, K, G, y, leads, alpha):
    """GBLUP with unpenalised lead effects fitted on all lines: the operations of the frozen fe_grid with
    evaluation = training lines, returning the parameters needed to predict new genotypes."""
    km = rt.km
    a = np.arange(len(K))
    kt, cv, state = km.cc.center_trace(np.asarray(K, float), np.asarray(K, float))
    mask = np.isfinite(y)
    k = kt[np.ix_(mask, mask)]
    mean, grand = k.mean(0), float(k.mean())
    k = k - mean[None, :] - mean[:, None] + grand
    cross = cv[:, mask]
    cross = cross - cross.mean(1, keepdims=True) - mean[None, :] + grand
    val, U = eigh(k, check_finite=False)
    val = np.maximum(val, 0)
    yy = y[mask]
    raw = np.asarray(G[np.ix_(a[mask], leads)], float)
    ext = np.asarray(G[np.ix_(a, leads)], float)
    mu = np.nanmean(raw, 0)
    raw = np.where(np.isfinite(raw), raw, mu)
    ext = np.where(np.isfinite(ext), ext, mu)
    sd = raw.std(0)
    X = np.column_stack([np.ones(len(yy)), (raw - mu) / sd])
    Xe = np.column_stack([np.ones(len(a)), (ext - mu) / sd])
    uy, ux, cu = U.T @ yy, U.T @ X, cross @ U
    w = 1 / (val + len(y) * float(alpha))
    beta = np.linalg.lstsq(ux.T @ (ux * w[:, None]), ux.T @ (w * uy), rcond=None)[0]
    resid = (uy - ux @ beta) * w
    pred = Xe @ beta + cu @ resid
    dual = U @ resid
    assert np.max(np.abs(Xe @ beta + cross @ dual - pred)) < 1e-8
    return pred, dict(fe_center_mean=state.train_column_mean, fe_center_grand=state.train_grand_mean,
                      fe_trace_scale=state.trace_scale, fe_label_mask=mask, fe_ridge_mean=mean, fe_ridge_grand=grand,
                      fe_dual=dual, fe_beta=beta, fe_alpha=float(alpha), fe_lead_columns=np.asarray(leads, int),
                      fe_lead_mu=mu, fe_lead_sd=sd)


def component_predict(cross, diagonal, model, prefix):
    """The released loader's component prediction (kernel_model.component_predict)."""
    raw = cross
    if prefix == "rkhs":
        dist = np.maximum(diagonal[:, None] + model["train_diagonal"][None, :] - 2 * cross, 0)
        raw = np.exp(-float(model["rkhs_h"]) * dist / float(model["rkhs_median_distance"]))
    centered = (raw - raw.mean(1, keepdims=True) - model[prefix + "_center_mean"][None, :]
                + float(model[prefix + "_center_grand"])) / float(model[prefix + "_trace_scale"])
    c = centered[:, model[prefix + "_label_mask"]]
    c = c - c.mean(1, keepdims=True) - model[prefix + "_ridge_mean"][None, :] + float(model[prefix + "_ridge_grand"])
    label_mean = float(model[prefix + "_label_mean"]) if prefix + "_label_mean" in model else 0.0
    return label_mean + c @ model[prefix + "_dual"]


def fe_predict(cross, G_rows, model):
    base = component_predict(cross, None, model, "fe")
    raw = np.asarray(G_rows[:, model["fe_lead_columns"]], float)
    raw = np.where(np.isfinite(raw), raw, model["fe_lead_mu"])
    Xe = np.column_stack([np.ones(len(raw)), (raw - model["fe_lead_mu"]) / model["fe_lead_sd"]])
    return base + Xe @ model["fe_beta"]


def deploy_arm(rt, arm, spec, Y2, G, release_dir, dest, log):
    km, K = rt.km, rt.K
    n = len(K)
    a = np.arange(n)
    j = kfc.TARGETS.index(spec["target"])
    y = Y2[:, j]
    plan = rt.plan
    alphas = plan.g_alphas
    nc, na = len(plan.configs), len(alphas)
    allp = np.full((nc, na, n), np.nan)
    fe_oof = np.full((na, n), np.nan) if spec["fe"] else None
    scans = []
    for k, part in enumerate(rt.partitions("release", "random")):
        tr, te = np.asarray(part["train"], int), np.asarray(part["test"], int)
        for ci, (_, _, (kt, cv)) in enumerate(km.g_kernels(K, tr, te, plan.h_grid)):
            allp[ci, :, te] = km.ridge_multi(kt, cv, y[tr][:, None], alphas)[:, :, 0].T
        if spec["fe"]:
            leads, info = discover(rt, K, G, tr, y[tr])
            scans.append(dict(scope=f"selection_fold{k}", **info))
            adapter = type("km", (), {"g_kernels": staticmethod(lambda K_, a_, b_: km.g_kernels(K_, a_, b_, km.H_GRID_V10))})
            fe_oof[:, te] = rt.fe.fe_grid(adapter, K, tr, te, y[tr], G, leads, alphas)
        log(f"{arm}: selection fold {k} done")
    valid = np.isfinite(y)
    mse = np.mean((allp[:, :, valid] - y[valid][None, None, :]) ** 2, axis=2)[:, :, None]
    best_g = km.select_best(mse, plan, "v1.0", 0, [0])
    best_r = km.select_best(mse, plan, "v1.0", 0, list(range(1, nc)))
    comps = [allp[best_g[3], best_g[4]], allp[best_r[3], best_r[4]]]
    sel = dict(alpha_gblup=float(alphas[best_g[4]]), alpha_rkhs=float(alphas[best_r[4]]),
               rkhs_h=float(plan.configs[best_r[3]][1]))
    if spec["fe"]:
        fe_loss = np.mean((fe_oof[:, valid] - y[valid][None, :]) ** 2, axis=1)
        ai = min(range(na), key=lambda i: (fe_loss[i], -alphas[i]))
        sel["alpha_fe"] = float(alphas[ai])
        comps.append(fe_oof[ai])
    Z = np.column_stack(comps)[:, None, :]
    _, w, b = km.nnls_stack(Z, Z, y[:, None])
    weights, intercept = w[0], float(b[0])
    # ---- final fits on all lines
    rel = dict(np.load(Path(release_dir) / km.slug(spec["target"]) / "model.npz", allow_pickle=False))
    arrays = dict(rel)
    diags = np.diag(K)
    distances = np.maximum(diags[:, None] + diags[None, :] - 2 * K, 0)
    np.fill_diagonal(distances, 0)
    med = float(np.median(distances[np.triu_indices(n, 1)]))
    assert abs(med - float(rel["rkhs_median_distance"])) <= 1e-12 * med
    preds = []
    for i, prefix in enumerate(("gblup", "rkhs")):
        raw = K if i == 0 else np.exp(-sel["rkhs_h"] * distances / med)
        kk, cc_, state = km.cc.center_trace(raw, raw)
        p, fit = km.cc.masked_ridge(kk, cc_, y, [sel["alpha_gblup"] if i == 0 else sel["alpha_rkhs"]])
        preds.append(p[0])
        arrays.update({prefix + "_center_mean": state.train_column_mean, prefix + "_center_grand": state.train_grand_mean,
                       prefix + "_trace_scale": state.trace_scale, prefix + "_label_mask": fit["mask"],
                       prefix + "_ridge_mean": fit["train_column_mean"], prefix + "_ridge_grand": fit["train_grand_mean"],
                       prefix + "_label_mean": fit["training_label_mean"], prefix + "_dual": fit["duals"][:, 0]})
    if spec["fe"]:
        leads, info = discover(rt, K, G, a, y)
        scans.append(dict(scope="final_all_lines", **info))
        p_fe, fe_fields = fe_final(rt, K, G, y, leads, sel["alpha_fe"])
        adapter = type("km", (), {"g_kernels": staticmethod(lambda K_, a_, b_: km.g_kernels(K_, a_, b_, km.H_GRID_V10))})
        ref = rt.fe.fe_grid(adapter, K, a, a, y, G, leads, [sel["alpha_fe"]])[0]
        assert np.max(np.abs(ref - p_fe)) <= 1e-10, "final fixed-effect fit differs from the frozen fe_grid"
        preds.append(p_fe)
        arrays.update(fe_fields)
        with np.load(rt.a.geno, allow_pickle=False) as z:
            if "marker_names" in z.files:
                arrays["fe_lead_names"] = np.asarray(z["marker_names"][leads]).astype(str)
    arrays.update(y_train=y, alpha=np.asarray([sel["alpha_gblup"], sel["alpha_rkhs"]], float), rkhs_h=np.float64(sel["rkhs_h"]),
                  stack_weights=np.asarray(weights, float), stack_intercept=np.float64(intercept),
                  stack_components=np.asarray(["gblup", "rkhs", "fe"][:len(weights)]),
                  training_labels=np.asarray("L2"), pred_in_sample=np.column_stack(preds) @ weights + intercept)
    # out-of-fold residuals of the adopted arm on the stored relatedness partition (release convention)
    oof = pd.read_csv(Path(rt.out) / "preds_release" / f"{arm}__{km.slug(spec['target'])}__genetic.csv",
                      float_precision="round_trip").set_index("line").loc[rt.ids]
    resid = (oof.y_eval - oof.pred).to_numpy(float)
    resid = resid[np.isfinite(resid)]
    q = min(1, np.ceil((len(resid) + 1) * .9) / len(resid))
    arrays.update(oof_genetic_residuals=resid, conformal_radius90=np.float64(np.quantile(np.abs(resid), q, method="higher")))
    out_dir = Path(dest) / "models" / "maize" / "kernel" / km.slug(spec["target"])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "model.npz", **arrays)
    # ---- reload from disk and recompute the in-sample prediction from the stored fields
    with np.load(out_dir / "model.npz", allow_pickle=False) as zz:
        m = {kk: zz[kk] for kk in zz.files}
    cross = np.asarray(K, float)[:, m["train_rows"]]
    parts = [component_predict(cross, diags, m, "gblup"), component_predict(cross, diags, m, "rkhs")]
    if spec["fe"]:
        parts.append(fe_predict(cross, G, m))
    recomputed = np.column_stack(parts) @ m["stack_weights"] + float(m["stack_intercept"])
    check = float(np.max(np.abs(recomputed - m["pred_in_sample"])))
    log(f"{arm}: bundle written; in-sample prediction recomputed from disk, max |diff| {check:.2e}")
    assert check <= 1e-8
    return dict(arm=arm, target=spec["target"], family=spec["family"], selection=sel, stack_weights=weights.tolist(),
                stack_intercept=intercept, gwas=scans, reload_max_abs_diff=check,
                bundle=str(out_dir / "model.npz"), bundle_sha256=sha256_file(out_dir / "model.npz"))


def card_for(rt, arm, spec, info, release_cards, conformal_mod, dest, adoption):
    km = rt.km
    slug = km.slug(spec["target"])
    card_path = Path(release_cards) / f"CUBIC_kernel_{slug}.json"
    card = json.loads(card_path.read_text(encoding="utf-8"))
    kidx = {v: i for i, v in enumerate(rt.ids)}
    metrics = {}
    for scheme, key in (("random", "random"), ("genetic", "genetic")):
        df = pd.read_csv(Path(rt.out) / "preds_release" / f"{arm}__{slug}__{scheme}.csv", float_precision="round_trip")
        ii = [kidx[v] for v in df.line.astype(str)]
        z = rt.st.bootstrap(df.y_eval.to_numpy(float), df.pred.to_numpy(float), rt.W[:, ii])
        metrics[key] = dict(R2=float(z["R2"][0]), R2_lo=float(np.nanpercentile(z["R2_boot"][:, 0], 2.5)),
                            R2_hi=float(np.nanpercentile(z["R2_boot"][:, 0], 97.5)), r=float(z["r"][0]))
        if scheme == "genetic":
            frame = df.assign(role="test")
            card["conformal"] = conformal_mod.calibrate(frame, card["conformal"]["source"])
    card["cv_metrics"]["random"].update(R2=metrics["random"]["R2"], R2_lo=metrics["random"]["R2_lo"],
                                        R2_hi=metrics["random"]["R2_hi"], r=metrics["random"]["r"])
    card["cv_metrics"]["genetic"].update(R2=metrics["genetic"]["R2"], R2_lo=metrics["genetic"]["R2_lo"],
                                         R2_hi=metrics["genetic"]["R2_hi"])
    card["bundle_sha256"] = info["bundle_sha256"]
    if spec["fe"]:
        card["bundle_type"] = "kernel_fe"
    card["model_configuration"] = dict(
        family=spec["family"], training_labels="L2 (REML order spline + run-day random intercept + GRM genetic effect, "
                                               "fitted on the training lines)",
        evaluation_labels="L1", grids="v1.0", selection=info["selection"], stack_weights=info["stack_weights"],
        stack_intercept=info["stack_intercept"],
        adoption=dict(protocol_sha256=adoption["protocol_sha256"],
                      verdicts=adoption["decisions"][f"{arm}|{spec['target']}"]["verdicts"]))
    out = Path(dest) / "registry" / "cards" / "maize" / card_path.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    return card, metrics


def main():
    ap = argparse.ArgumentParser()
    for opt in ("--setup", "--geno", "--kernel-code", "--fe-source", "--gwas-source", "--l2-source", "--stats-source",
                "--core-source", "--out", "--release-bundles", "--release-cards", "--conformal-source", "--dest"):
        ap.add_argument(opt, required=True)
    a = ap.parse_args()
    a.set, a.scheme, a.fold, a.seed, a.protocol, a.command = "release", None, None, 20261201, None, "deploy"
    rt = kfc.Runtime(a)
    log = kfc.log
    adoption = json.loads((Path(a.out) / "adoption.json").read_text(encoding="utf-8"))
    conformal_mod = extract("released_conformal", a.conformal_source, ["finite_sample_quantile", "calibrate"],
                            dict(np=np, math=math))
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    G = rt.genotypes()
    all_rows = np.arange(len(rt.ids))
    Y2 = rt.cleaner.matrix(kfc.TARGETS, all_rows, all_rows, variant="L2", context="deployment/all_lines")[0]
    summary = []
    for target, arm in adoption["chosen"].items():
        if arm == "B":
            log(f"{target}: released model kept")
            continue
        spec = ARMS[arm]
        assert spec["target"] == target
        info = deploy_arm(rt, arm, spec, Y2, G, a.release_bundles, dest, log)
        card, metrics = card_for(rt, arm, spec, info, a.release_cards, conformal_mod, dest, adoption)
        summary.append(dict(info, card_metrics=metrics, conformal=dict(q90=card["conformal"]["q90"],
                                                                        coverage=card["conformal"]["coverage"])))
    kfc.write_json(dest / "staging_manifest.json", dict(adoption=adoption["chosen"], models=summary,
                                                        l2_records=rt.cleaner.records, inputs=rt.inputs,
                                                        provenance=rt.provenance))
    log("staged bundles and cards written to " + str(dest))


if __name__ == "__main__":
    main()
