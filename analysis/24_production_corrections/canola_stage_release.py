"""canola_stage_release.py -- release-format bundles and cards of one complete corrected canola run,
written to a staging directory (the release itself is not touched).

Bundles are built and verified with the unchanged release functions (canola_production_bundles:
build_all_bundles, verify_bundles_from_disk -- every bundle is reloaded from disk and its prediction for the
training lines recomputed). Card accuracy fields come from the unchanged release aggregation
(canola_production_aggregate.build_accuracy_table: pooled 5x2 random CV with line-clustered bootstrap CI,
pooled relatedness 5-fold CV with bootstrap CI, CV+ interval). Each released card of the dataset is copied
and only the fields that depend on the fitted model are replaced: selected_family, model_label,
input_layers, cv_metrics, conformal, bundle_sha256, dependencies, no_predictive_signal and signal_check.
Narrative fields are left as released.

Usage:
  python canola_stage_release.py --production-code ../11_production_models --run MERGED_RUN --data DATA.npz \
      --meta META.json --dataset-tag RIPR_leaf --bundle-tag RIPR --release-cards CARDS_DIR --dest STAGING_DIR
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pickle
import sys

import numpy as np

NO_SIGNAL_THRESHOLD = 1e-6


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--production-code", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--dataset-tag", required=True)
    ap.add_argument("--bundle-tag", required=True)
    ap.add_argument("--release-cards", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.production_code))
    import canola_production_aggregate as agg
    import canola_production_bundles as B

    with open(a.meta, encoding="utf-8") as f:
        meta = json.load(f)
    z = np.load(a.data)
    G, T, M = z["G"].astype(float), z["T"].astype(float), z["M"].astype(float)
    rows, status = agg.build_accuracy_table(a.run, meta, M)
    with open(os.path.join(a.run, "final.pkl"), "rb") as f:
        final = pickle.load(f)

    rel_models = os.path.join("models", "canola", a.dataset_tag)
    out_models = os.path.join(a.dest, rel_models)
    manifest = B.build_all_bundles(final, G, T, M, meta, out_models, a.bundle_tag)
    manifest_path = os.path.join(out_models, f"{a.bundle_tag}_manifest.json")
    verification = B.verify_bundles_from_disk(manifest_path, final)

    # release cards of the dataset; family -> label / layers as used in the released canola cards
    released = {}
    labels, layers = {}, {}
    for p in sorted(glob.glob(os.path.join(a.release_cards, "*.json"))):
        with open(p, encoding="utf-8") as f:
            card = json.load(f)
        labels.setdefault(card.get("selected_family"), card.get("model_label"))
        layers.setdefault(card.get("selected_family"), card.get("input_layers"))
        if card.get("dataset") == a.dataset_tag or card.get("population") == a.dataset_tag:
            released[card["target"]] = (os.path.basename(p), card)
    row_of = {r["target"]: r for r in rows}
    shared = manifest["shared"]
    out_cards = os.path.join(a.dest, "registry", "cards", "canola")
    os.makedirs(out_cards, exist_ok=True)
    changes = []
    for ti, mid in enumerate(meta["m_ids"]):
        fname, card = released[mid]
        row = row_of[mid]
        entry = manifest["targets"][mid]
        fam = entry["family"]
        old = dict(selected_family=card.get("selected_family"), random_r=card["cv_metrics"]["random"].get("r"),
                   random_R2=card["cv_metrics"]["random"].get("R2"), genetic_r=card["cv_metrics"]["genetic"].get("r"),
                   genetic_R2=card["cv_metrics"]["genetic"].get("R2"), q90=(card.get("conformal") or {}).get("q90"),
                   coverage=(card.get("conformal") or {}).get("coverage"), bundle_sha256=card.get("bundle_sha256"))
        card["selected_family"] = fam
        card["model_label"] = labels.get(fam, card.get("model_label"))
        card["input_layers"] = layers.get(fam, card.get("input_layers"))
        for part, key in (("random", "random"), ("genetic", "genetic")):
            card["cv_metrics"][part].update(R2=row[f"{key}_R2"], R2_lo=row[f"{key}_R2_lo"], R2_hi=row[f"{key}_R2_hi"],
                                            r=row[f"{key}_r"])
        if row.get("random_conformal") is not None:
            conf = dict(row["random_conformal"])
            if "method" in (card.get("conformal") or {}) and "method" not in conf:
                conf["method"] = card["conformal"]["method"]
            card["conformal"] = conf
        bundle_rel = f"{rel_models}/{os.path.basename(entry['bundle_path'])}".replace(os.sep, "/")
        card["bundle_path"] = bundle_rel
        card["bundle_meta_path"] = bundle_rel + ".json"
        card["bundle_sha256"] = entry["bundle_sha256"]
        card["dependencies"] = [dict(path=bundle_rel, sha256=entry["bundle_sha256"], role="runtime"),
                                dict(path=bundle_rel + ".json", sha256=entry["meta_sha256"], role="runtime"),
                                dict(path=f"{rel_models}/{os.path.basename(shared['G']['path'])}", sha256=shared["G"]["sha256"], role="runtime"),
                                dict(path=f"{rel_models}/{os.path.basename(shared['T']['path'])}", sha256=shared["T"]["sha256"], role="runtime")]
        y = M[:, ti]
        tr = np.isfinite(y)
        pred = np.full(len(y), np.nan)
        pred[np.asarray(final["test_idx"], int)] = np.asarray(final["results"][ti]["pred"], float)
        ratio = float(np.std(pred[tr]) / np.std(y[tr])) if np.std(y[tr]) > 0 else float("nan")
        card["no_predictive_signal"] = bool(ratio < NO_SIGNAL_THRESHOLD)
        if isinstance(card.get("signal_check"), dict):
            card["signal_check"]["prediction_sd_over_trait_sd"] = ratio
        card["staging"] = dict(source_run=os.path.abspath(a.run), grid_config=final.get("grid_config"),
                               note="model fields recomputed; narrative fields as released")
        with open(os.path.join(out_cards, fname), "w", encoding="utf-8") as f:
            json.dump(clean(card), f, indent=2, ensure_ascii=False)
        new = dict(selected_family=fam, random_r=row["random_r"], random_R2=row["random_R2"], genetic_r=row["genetic_r"],
                   genetic_R2=row["genetic_R2"], q90=card["conformal"].get("q90"), coverage=card["conformal"].get("coverage"),
                   bundle_sha256=entry["bundle_sha256"])
        changes.append(dict(card_id=card.get("id"), target=mid, old=clean(old), new=clean(new)))
    ver = dict(n_bundles=len(verification), n_passed=int(sum(bool(v.get("passed")) for v in verification)),
               max_abs_diff=max((v.get("max_abs_diff", np.inf) for v in verification), default=None),
               per_target=verification)
    summary = dict(dataset=a.dataset_tag, status=status, n_cards=len(changes),
                   bundle_verification=clean(ver), manifest=os.path.abspath(manifest_path), cards=changes)
    with open(os.path.join(a.dest, f"{a.dataset_tag}_staging_summary.json"), "w", encoding="utf-8") as f:
        json.dump(clean(summary), f, indent=1, ensure_ascii=False)
    print(json.dumps(dict(dataset=a.dataset_tag, n_cards=len(changes),
                          verification={k: v for k, v in clean(ver).items() if k != "per_target"})))


if __name__ == "__main__":
    main()
