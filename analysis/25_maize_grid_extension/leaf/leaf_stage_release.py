"""leaf_stage_release.py -- release-format bundles and cards of the maize leaf models (deployed G+T stack and
T-only ridge fallback) after the nested selection was re-run with the corrected (v1.1) grids, written to a
staging directory (the release is not touched).

Bundles: for every target the deployed hyperparameters of the v1.1 refit are compared with the released
bundle. Where they are unchanged the released files are copied byte for byte (the refit differs only by
floating-point noise). Where they changed, the v1.1 model.npz is used (its training labels are checked to agree with
the released ones to floating-point precision) and the released model_meta.json is copied with its model fields replaced
(components, weights, intercept, alpha_T, alpha_G4, alpha_G5, h_G5, refit_cv_R2_single_level); the
technical-axis diagnostic and the note are kept as released. The shared training files are unchanged.

Cards: every released card is copied; cv_metrics are replaced by the v1.1 values of the card's family
(panel_GT / ratio_GT for the default G+T card, panel_T_ridge / ratio_T for the T-only card; round-5 evaluate:
Ward-50 cluster-bootstrap intervals, frozen weights) and the interval of the G+T cards is recalibrated with
the released conformal code on the v1.1 relatedness-partition out-of-fold predictions. bundle_sha256 and the
dependency hashes are recomputed; narrative fields are kept as released.

Check: every staged bundle is loaded with the released self-contained leaf loader (leaf_model.load_bundle /
predict_bundle) and its predictions for the 390 training lines are compared with the in-sample predictions
written by the v1.1 deployment.

Usage:
  python leaf_stage_release.py --release-root RELEASE --deploy-panel PANEL_DEPLOYMENT --deploy-ratio RATIO_DEPLOYMENT \
      --metrics maize_leaf_card_metrics.csv --tree v1_1 --preds-root OUT_v1_1 --panel-preds PANEL_PREDS_SUBDIR \
      --ratio-preds RATIO_PREDS_SUBDIR --conformal-source conformal.py --loader-source cropmetacast_src_dir --dest STAGING
PANEL_PREDS_SUBDIR / RATIO_PREDS_SUBDIR: out-of-fold prediction folders of the two tracks, relative to OUT_v1_1.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import math
import os
import shutil
import sys
import tempfile
import types

import numpy as np
import pandas as pd

FAMILY = {("leaf_panel", "GT"): "panel_GT", ("leaf_panel", "T"): "panel_T_ridge",
          ("leaf_ratio", "GT"): "ratio_GT", ("leaf_ratio", "T"): "ratio_T"}
HYPER = ("alpha_T", "alpha_G4", "alpha_G5", "h_G5")
META_FIELDS = ("components", "weights", "intercept", "alpha_T", "alpha_G4", "alpha_G5", "h_G5",
               "refit_cv_R2_single_level")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_functions(path, names, namespace):
    src = open(path, encoding="utf-8").read()
    ns = dict(namespace)
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), ns)
    missing = [n for n in names if n not in ns]
    assert not missing, f"{path}: missing {missing}"
    return ns


def release_loader(src_dir):
    """Released self-contained leaf loader (leaf_model.py with its leaf_kernel_ops.py), imported as a package."""
    pkg = types.ModuleType("released_leaf")
    pkg.__path__ = [os.path.abspath(src_dir)]
    sys.modules["released_leaf"] = pkg
    return importlib.import_module("released_leaf.leaf_model")


def main():
    ap = argparse.ArgumentParser()
    for opt in ("--release-root", "--deploy-panel", "--deploy-ratio", "--metrics", "--preds-root", "--panel-preds",
                "--ratio-preds", "--conformal-source", "--loader-source", "--dest"):
        ap.add_argument(opt, required=True)
    ap.add_argument("--tree", default="v1_1")
    a = ap.parse_args()
    cf = load_functions(a.conformal_source, ["finite_sample_quantile", "calibrate"], dict(np=np, math=math))
    metrics = pd.read_csv(a.metrics)
    metrics = metrics[metrics.tree == a.tree]
    deploy = {"leaf_panel": a.deploy_panel, "leaf_ratio": a.deploy_ratio}
    preds_dir = {"leaf_panel": a.panel_preds, "leaf_ratio": a.ratio_preds}
    card_dir = os.path.join(a.release_root, "registry", "cards", "maize")
    cards = sorted(f for f in os.listdir(card_dir) if f.startswith("CUBIC_leaf_"))

    # ---------------------------------------------------------------- bundles
    bundle_rows = {}
    for kind in ("leaf_panel", "leaf_ratio"):
        index = json.load(open(os.path.join(deploy[kind], "bundle_index.json"), encoding="utf-8"))
        for name in index["metabolites"]:
            rel_dir = os.path.join(a.release_root, "models", "maize", kind, name)
            new_dir = os.path.join(deploy[kind], name)
            out_dir = os.path.join(a.dest, "models", "maize", kind, name)
            os.makedirs(out_dir, exist_ok=True)
            rel = dict(np.load(os.path.join(rel_dir, "model.npz"), allow_pickle=True))
            new = dict(np.load(os.path.join(new_dir, "model.npz"), allow_pickle=True))
            rel_meta = json.load(open(os.path.join(rel_dir, "model_meta.json"), encoding="utf-8"))
            new_meta = json.load(open(os.path.join(new_dir, "model_meta.json"), encoding="utf-8"))
            assert sorted(rel) == sorted(new), name
            label_diff = 0.0
            for k in ("yT", "yG"):
                assert np.array_equal(np.isnan(rel[k]), np.isnan(new[k])), (name, k)
                label_diff = max(label_diff, float(np.nanmax(np.abs(rel[k] - new[k]))))
            assert label_diff <= 1e-8, (name, label_diff)
            changed = (any(float(rel[k]) != float(new[k]) for k in HYPER)
                       or rel_meta["components"] != new_meta["components"])
            if changed:
                shutil.copyfile(os.path.join(new_dir, "model.npz"), os.path.join(out_dir, "model.npz"))
                meta = dict(rel_meta)
                meta.update({k: new_meta[k] for k in META_FIELDS})
                with open(os.path.join(out_dir, "model_meta.json"), "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2, ensure_ascii=False)
            else:
                wdiff = float(np.max(np.abs(np.asarray(rel["weights"], float) - np.asarray(new["weights"], float))))
                assert wdiff <= 1e-8, (name, wdiff)
                for fn in ("model.npz", "model_meta.json"):
                    shutil.copyfile(os.path.join(rel_dir, fn), os.path.join(out_dir, fn))
            bundle_rows[(kind, name)] = dict(
                deployment_changed=bool(changed), label_max_abs_diff=label_diff,
                **{f"{k}_v1_0": float(rel[k]) for k in HYPER}, **{f"{k}_v1_1": float(new[k]) for k in HYPER},
                weights_v1_0=json.dumps([float(x) for x in rel["weights"]]),
                weights_v1_1=json.dumps([float(x) for x in (new if changed else rel)["weights"]]),
                model_sha256_v1_0=sha256_file(os.path.join(rel_dir, "model.npz")),
                model_sha256_v1_1=sha256_file(os.path.join(out_dir, "model.npz")))

    # ---------------------------------------------------------------- reload check with the released loader
    loader = release_loader(a.loader_source)
    shared = os.path.join(a.release_root, "models", "maize", "leaf_shared")
    tp = np.load(os.path.join(shared, "shared_T_training.npz"), allow_pickle=True)
    keep, mean, scale = tp["keep"], tp["mean"], tp["scale"]
    t_new = np.zeros((len(tp["ids"]), len(tp["gene_names"])))
    t_new[:, keep] = tp["X"].astype(np.float64) * scale[keep] + mean[keep]
    gp = np.load(os.path.join(shared, "shared_G_params.npz"), allow_pickle=True)
    with np.load(os.path.join(shared, "shared_G_training.npz")) as z:
        g_all = z["G"]
    pos = {v: i for i, v in enumerate(gp["ids_all"].astype(str))}
    g_new = g_all[[pos[v] for v in tp["ids"].astype(str)]].astype(np.float64)
    reload = {}
    for kind in ("leaf_panel", "leaf_ratio"):
        index = json.load(open(os.path.join(deploy[kind], "bundle_index.json"), encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "bundle_index.json"), "w", encoding="utf-8") as f:
                json.dump(index, f)
            for fn in ("shared_T_training.npz", "shared_G_params.npz", "shared_G_training.npz"):
                shutil.copyfile(os.path.join(shared, fn), os.path.join(tmp, fn))
            for name in index["metabolites"]:
                os.makedirs(os.path.join(tmp, name))
                shutil.copyfile(os.path.join(a.dest, "models", "maize", kind, name, "model.npz"),
                                os.path.join(tmp, name, "model.npz"))
            frame, comps = loader.predict_bundle(loader.load_bundle(tmp), t_new, g_new)
        for name in index["metabolites"]:
            ref = pd.read_csv(os.path.join(deploy[kind], name, "fitted_a390.csv"))
            assert list(ref.line.astype(str)) == list(tp["ids"].astype(str)), name
            got = np.column_stack([comps[name], frame[name].to_numpy()])
            want = ref[["pred_T", "pred_G4", "pred_G5", "pred_stack"]].to_numpy(float)
            reload[(kind, name)] = float(np.max(np.abs(got - want)))

    # ---------------------------------------------------------------- cards
    rows = []
    out_cards = os.path.join(a.dest, "registry", "cards", "maize")
    os.makedirs(out_cards, exist_ok=True)
    for fn in cards:
        card = json.load(open(os.path.join(card_dir, fn), encoding="utf-8"))
        kind = card["bundle_type"]
        name = card["bundle_path"].split("/")[3]
        suffix = card["id"].rsplit("_", 1)[1]
        family = FAMILY[(kind, suffix)]
        old = dict(random_R2=card["cv_metrics"]["random"]["R2"], random_r=card["cv_metrics"]["random"].get("r"),
                   genetic_R2=card["cv_metrics"]["genetic"]["R2"],
                   q90=(card["conformal"] or {}).get("q90"), coverage=(card["conformal"] or {}).get("coverage"),
                   bundle_sha256=card["bundle_sha256"])
        for scheme in ("random", "genetic"):
            m = metrics[(metrics.target == card["target"]) & (metrics.family == family) & (metrics.scheme == scheme)]
            assert len(m) == 1, (card["id"], scheme)
            m = m.iloc[0]
            for k in list(card["cv_metrics"][scheme]):
                if k != "source":
                    card["cv_metrics"][scheme][k] = float(m[k])
        if card["conformal"] is not None:
            df = pd.read_csv(os.path.join(a.preds_root, preds_dir[kind], f"{family}__{name}__genetic__L1.csv"))
            new_cf = cf["calibrate"](df, card["conformal"]["source"])
            keys = list(card["conformal"])
            assert set(keys) <= set(new_cf), (card["id"], sorted(set(keys) - set(new_cf)))
            card["conformal"] = {k: new_cf[k] for k in keys}
        bundle = os.path.join(a.dest, card["bundle_path"])
        card["bundle_sha256"] = sha256_file(bundle)
        for dep in card["dependencies"]:
            staged = os.path.join(a.dest, dep["path"])
            dep["sha256"] = sha256_file(staged if os.path.exists(staged) else os.path.join(a.release_root, dep["path"]))
        b = bundle_rows[(kind, name)]
        card["staging"] = dict(grid_config="v1.1",
                               note=("deployed hyperparameters refitted with the corrected grids" if b["deployment_changed"]
                                     else "deployed model unchanged (released bundle kept)")
                               + "; accuracy and interval recomputed from the v1.1 nested cross-validation; narrative fields as released")
        with open(os.path.join(out_cards, fn), "w", encoding="utf-8") as f:
            json.dump(card, f, indent=2, ensure_ascii=False)
        rows.append(dict(card_id=card["id"], target=card["target"], bundle_type=kind, family=family, bundle=name,
                         deployment_changed=b["deployment_changed"], reload_max_abs_diff=reload[(kind, name)],
                         **{k: v for k, v in b.items() if k != "deployment_changed"},
                         random_R2_v1_0=old["random_R2"], random_R2_v1_1=card["cv_metrics"]["random"]["R2"],
                         random_r_v1_0=old["random_r"], random_r_v1_1=card["cv_metrics"]["random"].get("r"),
                         genetic_R2_v1_0=old["genetic_R2"], genetic_R2_v1_1=card["cv_metrics"]["genetic"]["R2"],
                         q90_v1_0=old["q90"], q90_v1_1=(card["conformal"] or {}).get("q90"),
                         coverage_v1_0=old["coverage"], coverage_v1_1=(card["conformal"] or {}).get("coverage"),
                         bundle_sha256_v1_0=old["bundle_sha256"], bundle_sha256_v1_1=card["bundle_sha256"]))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.dest, "maize_leaf_staging_summary.csv"), index=False)
    print(json.dumps(dict(n_cards=len(out), n_bundles=len(bundle_rows),
                          n_changed_bundles=int(sum(v["deployment_changed"] for v in bundle_rows.values())),
                          max_reload_diff=float(out.reload_max_abs_diff.max()))))


if __name__ == "__main__":
    main()
