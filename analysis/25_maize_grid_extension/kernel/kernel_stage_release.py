"""kernel_stage_release.py -- release-format bundles and cards of the maize kernel G models refitted with
the corrected (v1.1) grids, written to a staging directory (the release is not touched).

For every released kernel model: the released bundle is copied and its model fields are replaced by the
v1.1 final fit (kernel_deploy.py: alphas, RKHS bandwidth, stack weights and intercept, kernel centring
states, duals, training labels, in-sample prediction, 90% radius); the out-of-fold residuals stored for the
interval come from the v1.1 relatedness-partition predictions. Applicability fields (principal components,
leave-one-out distances and relatedness) depend only on the genotypes and are kept. The released card is
copied and its accuracy and interval fields are recomputed from the v1.1 out-of-fold predictions exactly as
for the released cards (Ward-50 cluster bootstrap of the stored release weights; genetic outer-OOF residual
calibration). Every bundle is reloaded from disk and its in-sample prediction recomputed with the released
loader's algebra.

Usage:
  python kernel_stage_release.py --release-models MODELS/maize/kernel --release-cards CARDS/maize \
      --new-models OUT/v1.1/release_models --new-preds OUT/v1.1/preds --setup SETUP \
      --stats-source statistics_kernel.py --conformal-source conformal.py --dest STAGING [--skip SLUG,...]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re

import numpy as np
import pandas as pd


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_functions(path, names, namespace):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    ns = dict(namespace)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), ns)
    missing = [n for n in names if n not in ns]
    assert not missing, f"{path}: missing {missing}"
    return ns


def slug(target):
    return {"log2(Oleic/Linoleic)": "ratio_Oleic_Linoleic"}.get(target, re.sub(r"[^\w.-]+", "_", target))


def component_predict(cross, diagonal, model, prefix):
    raw = cross
    if prefix == "rkhs":
        dist = np.maximum(diagonal[:, None] + model["train_diagonal"][None, :] - 2 * cross, 0)
        raw = np.exp(-float(model["rkhs_h"]) * dist / float(model["rkhs_median_distance"]))
    centered = (raw - raw.mean(1, keepdims=True) - model[prefix + "_center_mean"][None, :]
                + float(model[prefix + "_center_grand"])) / float(model[prefix + "_trace_scale"])
    c = centered[:, model[prefix + "_label_mask"]]
    c = c - c.mean(1, keepdims=True) - model[prefix + "_ridge_mean"][None, :] + float(model[prefix + "_ridge_grand"])
    return float(model[prefix + "_label_mean"]) + c @ model[prefix + "_dual"]


def main():
    ap = argparse.ArgumentParser()
    for opt in ("--release-models", "--release-cards", "--new-models", "--new-preds", "--setup", "--stats-source",
                "--conformal-source", "--dest"):
        ap.add_argument(opt, required=True)
    ap.add_argument("--skip", default="")
    ap.add_argument("--grid-config", default="v1.1", help="internal name of the corrected grid (card 'staging' field)")
    a = ap.parse_args()
    st = load_functions(a.stats_source, ["bootstrap"], dict(np=np))
    cf = load_functions(a.conformal_source, ["finite_sample_quantile", "calibrate"], dict(np=np, math=math))
    with np.load(os.path.join(a.setup, "kernel_data.npz"), allow_pickle=False) as z:
        ids = z["ids"].astype(str)
    K = np.load(os.path.join(a.setup, "grm_kernel.npy")).astype(float)
    W = np.load(os.path.join(a.setup, "bootstrap_weights_kernel.npy"))
    kidx = {v: i for i, v in enumerate(ids)}
    diag = np.diag(K)
    skip = set(s for s in a.skip.split(",") if s)
    rows = []
    for card_path in sorted(os.listdir(a.release_cards)):
        if not card_path.startswith("CUBIC_kernel_"):
            continue
        card = json.load(open(os.path.join(a.release_cards, card_path), encoding="utf-8"))
        s = slug(card["target"])
        if s in skip:
            continue
        rel = dict(np.load(os.path.join(a.release_models, s, "model.npz"), allow_pickle=False))
        new = dict(np.load(os.path.join(a.new_models, s, "model.npz"), allow_pickle=False))
        arrays = dict(rel)
        arrays.update(new)
        gen = pd.read_csv(os.path.join(a.new_preds, f"G_stack__{s}__genetic__L1.csv"))
        gen = gen[gen.role == "test"]
        resid = (gen.y_eval - gen.pred).dropna().to_numpy(float)
        arrays["oof_genetic_residuals"] = resid
        out_dir = os.path.join(a.dest, "models", "maize", "kernel", s)
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, "model.npz"), **arrays)
        with np.load(os.path.join(out_dir, "model.npz"), allow_pickle=False) as zz:
            m = {k: zz[k] for k in zz.files}
        cross = K[:, m["train_rows"]]
        comp = np.column_stack([component_predict(cross, diag, m, "gblup"), component_predict(cross, diag, m, "rkhs")])
        rec = comp @ m["stack_weights"] + float(m["stack_intercept"])
        check = float(np.max(np.abs(rec - m["pred_in_sample"])))
        assert check <= 1e-8, (s, check)
        old = dict(random_R2=card["cv_metrics"]["random"]["R2"], random_r=card["cv_metrics"]["random"].get("r"),
                   genetic_R2=card["cv_metrics"]["genetic"]["R2"], q90=card["conformal"]["q90"],
                   coverage=card["conformal"]["coverage"], alpha=rel["alpha"].tolist(), rkhs_h=float(rel["rkhs_h"]),
                   bundle_sha256=card.get("bundle_sha256"))
        for scheme in ("random", "genetic"):
            df = pd.read_csv(os.path.join(a.new_preds, f"G_stack__{s}__{scheme}__L1.csv"))
            df = df[df.role == "test"]
            ii = [kidx[v] for v in df.line.astype(str)]
            zb = st["bootstrap"](df.y_eval.to_numpy(float), df.pred.to_numpy(float), W[:, ii])
            card["cv_metrics"][scheme].update(R2=float(zb["R2"][0]), R2_lo=float(np.nanpercentile(zb["R2_boot"][:, 0], 2.5)),
                                              R2_hi=float(np.nanpercentile(zb["R2_boot"][:, 0], 97.5)))
            if scheme == "random":
                card["cv_metrics"][scheme]["r"] = float(zb["r"][0])
            else:
                card["conformal"] = cf["calibrate"](df, card["conformal"]["source"])
        card["bundle_sha256"] = sha256_file(os.path.join(out_dir, "model.npz"))
        card["staging"] = dict(grid_config=a.grid_config, note="model fields refitted with the corrected grids; narrative fields as released")
        cdir = os.path.join(a.dest, "registry", "cards", "maize")
        os.makedirs(cdir, exist_ok=True)
        with open(os.path.join(cdir, card_path), "w", encoding="utf-8") as f:
            json.dump(card, f, indent=2, ensure_ascii=False)
        rows.append(dict(card_id=card["id"], target=card["target"], reload_max_abs_diff=check,
                         alpha_v1_0=json.dumps(old["alpha"]), alpha_v1_1=json.dumps(np.asarray(new["alpha"]).tolist()),
                         rkhs_h_v1_0=old["rkhs_h"], rkhs_h_v1_1=float(new["rkhs_h"]),
                         random_R2_v1_0=old["random_R2"], random_R2_v1_1=card["cv_metrics"]["random"]["R2"],
                         random_r_v1_0=old["random_r"], random_r_v1_1=card["cv_metrics"]["random"]["r"],
                         genetic_R2_v1_0=old["genetic_R2"], genetic_R2_v1_1=card["cv_metrics"]["genetic"]["R2"],
                         q90_v1_0=old["q90"], q90_v1_1=card["conformal"]["q90"],
                         coverage_v1_0=old["coverage"], coverage_v1_1=card["conformal"]["coverage"],
                         bundle_sha256_v1_0=old["bundle_sha256"], bundle_sha256_v1_1=card["bundle_sha256"]))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.dest, "maize_kernel_staging_summary.csv"), index=False)
    print(json.dumps(dict(n_models=len(out), max_reload_diff=float(out.reload_max_abs_diff.max()))))


if __name__ == "__main__":
    main()
