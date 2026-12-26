"""rice_production_aggregate.py -- rice: aggregate per-fold worker outputs into honest-accuracy tables,
CV+ prediction intervals, candidate-inclusion tallies, and (from the `final` scheme) model cards +
deployable model bundles.

Reads <out_dir>/<dataset>_<scheme>[_<shard>].npz/.json for scheme in {random0, random1, genetic,
final} and writes tables/model cards/model bundles under the given destination directories. Designed
to be re-run as more shards complete (merges whatever is present; reports which schemes are missing).
"""
from __future__ import annotations
import os
import sys
import json
import glob
import hashlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rice_production_lib as rl


def _merge_shards(data_dir, dataset, scheme, n_targets_total):
    """Merge all `<dataset>_<scheme>*.npz/.json` shard files for one (dataset, scheme); returns
    (oof_by_target: {target_name: oof_vector}, diagnostics: {target_name: per_fold_list},
    selections: {target_name: {selected, params}} or {} for non-final schemes, missing: bool)."""
    npz_files = sorted(glob.glob(os.path.join(data_dir, f"{dataset}_{scheme}*.npz")))
    oof_by_target, diagnostics, selections = {}, {}, {}
    for npz_path in npz_files:
        json_path = npz_path[:-4] + ".json"
        if not os.path.exists(json_path):
            continue
        z = np.load(npz_path, allow_pickle=True)
        with open(json_path, encoding="utf-8") as f:
            payload = json.load(f)
        for row_i, name in enumerate(z["target_names"]):
            name = str(name)
            oof_by_target[name] = z["oof"][row_i]
        diagnostics.update(payload["diagnostics"])
        selections.update(payload.get("selections", {}))
    missing = len(oof_by_target) < n_targets_total
    return oof_by_target, diagnostics, selections, missing, len(npz_files)


def load_all_schemes(data_dir, dataset, target_names):
    n_t = len(target_names)
    out = {}
    for scheme in ("random0", "random1", "genetic", "final"):
        oof, diag, sel, missing, n_files = _merge_shards(data_dir, dataset, scheme, n_t)
        out[scheme] = dict(oof=oof, diagnostics=diag, selections=sel, missing=missing, n_files=n_files,
                            n_targets_present=len(oof))
    return out


def honest_accuracy_table(dataset, target_names, y_matrix, schemes):
    rows = []
    for ti, name in enumerate(target_names):
        y = y_matrix[:, ti]
        row = dict(dataset=dataset, target=name)
        for rep, key in [(0, "random0"), (1, "random1")]:
            oof = schemes[key]["oof"].get(name)
            row[f"r2_{key}"] = rl.r2_score(y, oof) if oof is not None else np.nan
            row[f"r_{key}"] = rl.pearson_r(y, oof) if oof is not None else np.nan
        r2r = [row["r2_random0"], row["r2_random1"]]
        r2r = [v for v in r2r if np.isfinite(v)]
        row["r2_random_mean"] = float(np.mean(r2r)) if r2r else np.nan
        rr = [row["r_random0"], row["r_random1"]]
        rr = [v for v in rr if np.isfinite(v)]
        row["r_random_mean"] = float(np.mean(rr)) if rr else np.nan
        oof_g = schemes["genetic"]["oof"].get(name)
        row["r2_genetic"] = rl.r2_score(y, oof_g) if oof_g is not None else np.nan
        row["r_genetic"] = rl.pearson_r(y, oof_g) if oof_g is not None else np.nan
        # candidate selected most often across random0+random1+genetic outer folds (15 fold-choices)
        votes = {}
        for key in ("random0", "random1", "genetic"):
            for rec in schemes[key]["diagnostics"].get(name, []):
                votes[rec["selected"]] = votes.get(rec["selected"], 0) + 1
        row["most_selected_candidate"] = max(votes, key=votes.get) if votes else None
        row["selection_votes"] = json.dumps(votes, ensure_ascii=False)
        final_sel = schemes["final"]["selections"].get(name)
        row["final_selected_candidate"] = final_sel["selected"] if final_sel else None
        rows.append(row)
    return pd.DataFrame(rows)


def cv_plus_intervals(dataset, target_names, y_matrix, schemes, level=0.9, seed=20261133,
                       n_splits=200, calib_frac=0.8):
    """CV+-style prediction intervals from the pooled random0+random1 outer OOF absolute residuals
    (protocol production: "from the outer out-of-fold absolute residuals"). To report an honest (non-
    circular) empirical coverage rather than checking the quantile against the same sample it was
    computed from, repeatedly split the OOF residual pool into a calibration subset (q90 computed
    there) and a disjoint check subset (coverage measured there), and average; the deployed q90
    reported is the quantile of the FULL pooled residual set (what a final, all-data-refit model
    would use at serving time)."""
    out = {}
    rng = np.random.default_rng(seed)
    for ti, name in enumerate(target_names):
        y = y_matrix[:, ti]
        all_abs_resid = []
        for key in ("random0", "random1"):
            oof = schemes[key]["oof"].get(name)
            if oof is None:
                continue
            m = np.isfinite(y) & np.isfinite(oof)
            all_abs_resid.append(np.abs(y[m] - oof[m]))
        pooled = np.concatenate(all_abs_resid) if all_abs_resid else np.array([])
        if len(pooled) < 10:
            out[name] = None
            continue
        n = len(pooled)
        n_calib = max(5, int(round(calib_frac * n)))
        covered = []
        qs = []
        for _ in range(n_splits):
            perm = rng.permutation(n)
            calib, check = pooled[perm[:n_calib]], pooled[perm[n_calib:]]
            if len(check) == 0:
                continue
            q = np.quantile(calib, level)
            covered.append(np.mean(check <= q))
            qs.append(q)
        q90_deploy = float(np.quantile(pooled, level))
        out[name] = dict(level=level, q90=q90_deploy, coverage=float(np.mean(covered)) if covered else np.nan,
                          coverage_sd=float(np.std(covered)) if covered else np.nan, n=int(n),
                          source="pooled_random0_random1_outer_OOF_absolute_residual_quantile",
                          method="CV_plus_repeated_calibration_check_split",
                          n_splits=n_splits, calib_frac=calib_frac)
    return out


KRR_ADMISSION_NOTE = {
    "Rice210": "best among 6 candidates on 22% of traits, median ΔR² -0.0028",
    "HZAU_leaf": "best among 6 candidates on 23% of traits, median ΔR² -0.0038",
    "HZAU_grain": "best among 6 candidates on 38% of traits, median ΔR² +0.0031",
}

FAMILY_LAYERS = {
    "LIN-G": ["G"], "WK": ["G", "T"], "LIN-T": ["T"], "LIN-GT": ["G", "T"],
    "BLEND": ["G", "T"], "ENET": None,  # ENET layers depend on whether T was available (set by caller)
    "KRR": ["G"],  # Track P admission (2026-11-13): RBF kernel ridge, G layer only
}


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


SHARED_ENET_FIELDS = ("G_mean", "G_scale", "G_cols", "T_mean", "T_scale", "T_cols",
                      "G_block_rescale", "T_block_rescale")

# KRR's standardisation state (final_mean/final_scale/final_cols) AND the training G block itself
# (final_train_rows -> indexes into the dataset's G_raw) are dataset-level constants in the `final`
# scheme, exactly like ENET's -- same sharing rationale, written as a reference npz from the first
# save this time (rice_production_krr.serialize_krr leaves them inline; this strips + shares them here).
SHARED_KRR_FIELDS = ("final_cols", "final_mean", "final_scale", "final_train_rows")


def extract_shared_krr_reference(selections, references_dir, dataset, G_raw):
    """Mirrors extract_shared_enet_reference, but ALSO bakes in the standardised training G block
    itself (not just the standardisation state) -- KRR is a kernel method, so deployment needs the
    support points, not just mean/scale. Stored once per dataset as float32 (compressed); this is
    the dataset's full training-G footprint (e.g. ~524x63582 for HZAU) but shared across every
    KRR-selected target in that dataset, not duplicated per target."""
    os.makedirs(references_dir, exist_ok=True)
    ref_saved = {}
    fname = f"{dataset}_KRR_reference.npz"
    path = os.path.join(references_dir, fname)
    for name, sel in selections.items():
        p = sel.get("params", {})
        if p.get("family") != "KRR":
            continue
        if not ref_saved:
            cols = np.asarray(p["final_cols"], int)
            mean = np.asarray(p["final_mean"], float)
            scale = np.asarray(p["final_scale"], float)
            rows = np.asarray(p["final_train_rows"], int)
            # Same imputation fix as rice_production_krr.py's inline reference writer: HZAU's G_raw has
            # ~1.2% missing genotype calls; must fill with the training mean before standardising,
            # matching rice_production_lib.feature_matrix's convention, or NaN poisons the RBF kernel.
            Graw_block = np.asarray(G_raw, float)[np.ix_(rows, cols)]
            Graw_block = np.where(np.isfinite(Graw_block), Graw_block, mean)
            Xtrain_std = (Graw_block - mean) / scale  # float64 -- see rice_production_krr.py for why
            payload = dict(final_cols=cols, final_mean=mean, final_scale=scale, final_train_rows=rows,
                           G_train_std=Xtrain_std)
            np.savez_compressed(path, **payload)
            with open(path, "rb") as f:
                ref_saved["sha256"] = sha256_bytes(f.read())
            ref_saved["fname"] = fname
        for k in SHARED_KRR_FIELDS:
            p.pop(k, None)
    return ref_saved or None


def extract_shared_enet_reference(selections, references_dir, dataset):
    """ENET's G/T standardisation state is identical across every target in the `final` scheme
    (training rows = all lines, always) -- save it ONCE as a shared reference instead of once per
    target (per-target JSON payloads were ballooning to ~200MB for ~140 ENET-selected targets).
    Returns the reference npz filename (or None if no ENET target exists) and strips the shared
    fields from each target's params dict IN PLACE."""
    os.makedirs(references_dir, exist_ok=True)
    ref_saved = {}
    fname = f"{dataset}_ENET_reference.npz"
    path = os.path.join(references_dir, fname)
    for name, sel in selections.items():
        p = sel.get("params", {})
        if p.get("family") != "ENET":
            continue
        if not ref_saved:
            payload = {k: np.asarray(p[k]) for k in SHARED_ENET_FIELDS if k in p}
            if payload:  # BUGFIX: an ENET target whose shared fields were already stripped
                         # upstream (e.g. a prior remote dedup pass) must NOT overwrite a
                         # correctly-populated reference file with an empty one.
                np.savez_compressed(path, **payload)
                with open(path, "rb") as f:
                    ref_saved["sha256"] = sha256_bytes(f.read())
                ref_saved["fname"] = fname
        for k in SHARED_ENET_FIELDS:
            p.pop(k, None)
    return ref_saved or None


def save_model_bundle(models_dir, dataset, target, params, idx):
    """Serialize one target's final selected model to a small self-contained .npz; returns
    (relative_path, sha256). `params` is the `selections[target]["params"]` dict from the `final`
    scheme worker output (plus an optional `g_only_fallback` sub-dict)."""
    os.makedirs(models_dir, exist_ok=True)
    safe = "".join(c if (c.isalnum() or c in "_-.") else "_" for c in str(target))
    fname = f"{dataset}__{safe}.npz"
    path = os.path.join(models_dir, fname)
    flat = {}
    def flatten(prefix, d):
        for k, v in d.items():
            key = f"{prefix}{k}"
            if isinstance(v, dict):
                flatten(key + ".", v)
            elif isinstance(v, (list, tuple)):
                flat[key] = np.asarray(v)
            elif v is None:
                continue
            else:
                flat[key] = np.asarray(v)
    flatten("", params)
    np.savez_compressed(path, **flat)
    with open(path, "rb") as f:
        digest = sha256_bytes(f.read())
    return fname, digest


def build_model_card(dataset, target, species, population, tissue, stage, primary, cv_row,
                      conformal_rec, bundle_fname, bundle_sha, bundle_root, models_subdir,
                      applicability, feature_namespace, reference_txt, fallback=None,
                      report_link="", protocol_sha256=""):
    family = primary["selected"]
    layers = FAMILY_LAYERS.get(family)
    if layers is None:  # ENET: depends on what was concatenated
        layers = ["G", "T"] if dataset == "Rice210" else ["G"]
    card = dict(
        id=f"production_{dataset}_{_safe_id(target)}",
        card_version="2026-11-13.production.1",
        species=species, population=population, tissue=tissue, stage=stage, target=str(target),
        feature_namespace=feature_namespace, reference=reference_txt,
        normalization="G: training subset mean imputation, empirical standard deviation standardization (ENET/WK/BLEND path) or GBLUP isotropic kernel (LIN-G/WK path, kernel normalized by Gower trace);"
                       "T: training subset z-score standardization (missing values imputed by training mean).",
        external_validation="No independent external population validation yet.",
        report_link=report_link,
        bundle_path=f"{bundle_root}/{models_subdir}/{bundle_fname}",
        bundle_directory=f"{bundle_root}/{models_subdir}",
        bundle_root=bundle_root,
        source_card="", output_unit="original scale of training labels (atlas / HZAU prepared phenotypes, no L1 residualization applied)",
        bundle_type=f"production_{dataset.lower()}",
        input_layers=layers,
        inputs_required={}, training_n={}, cv_metrics=dict(
            random=dict(R2=_nn(cv_row["r2_random_mean"]), R2_lo=_nn(min(cv_row["r2_random0"], cv_row["r2_random1"])
                         if np.isfinite(cv_row["r2_random0"]) and np.isfinite(cv_row["r2_random1"]) else np.nan),
                         R2_hi=_nn(max(cv_row["r2_random0"], cv_row["r2_random1"])
                         if np.isfinite(cv_row["r2_random0"]) and np.isfinite(cv_row["r2_random1"]) else np.nan),
                         source="production random 5-fold CV x2 repeats, outer OOF pooled"),
            genetic=dict(R2=_nn(cv_row["r2_genetic"]), R2_lo=_nn(cv_row["r2_genetic"]), R2_hi=_nn(cv_row["r2_genetic"]),
                         source="production kinship-cluster 5-fold partition, outer OOF, single pass (harder reference)")),
        applicability_thresholds=applicability, applicability_reference={},
        fallbacks=([{"model_id": f"production_{dataset}_{_safe_id(target)}_G_only", "requires_explicit_selection": True}]
                   if fallback is not None else []),
        limitations_zh=[
            "Applicable only to rice materials with genetic background, tissue, and measurement method similar to the training population (" + population + ").",
            "Genetic partitioning (kinship-cluster) evaluation is an internal population structure split and cannot be treated as independent external population validation.",
            "Output is on the original scale of training labels; no L1 residualization for batch/site effects has been applied (if applicable).",
            "The evaluation panel has assessed RF/GBM/MLP (all three datasets), KRR-RBF (this dataset: " + KRR_ADMISSION_NOTE.get(dataset, "") +
            "); RF/GBM/MLP did not meet the admission criteria (median ΔR² negative and winning on <20% of traits), and were not included in the candidate set;"
            "KRR-RBF (G layer only) met the admission criteria and has been included in the candidate set and this per-target model selection.",
        ],
        protocol_sha256=protocol_sha256,
        dependencies=[{"path": f"{bundle_root}/{models_subdir}/{bundle_fname}", "sha256": bundle_sha, "role": "runtime"}],
        bundle_sha256=bundle_sha,
        conformal=conformal_rec,
        model_label_zh=f"Selected model: {family}",
        prediction_mode="+".join(layers),
    )
    return card


def _safe_id(s):
    return "".join(c if (c.isalnum() or c in "_-") else "_" for c in str(s))


def _nn(v):
    return None if (v is None or not np.isfinite(v)) else float(v)

