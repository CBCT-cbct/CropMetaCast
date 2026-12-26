"""kernel_stage_merge.py -- final staging set of the maize kernel models: the 58 models refitted with the
corrected (v1.1) grids (kernel_stage_release.py), with the two fatty-acid models replaced by the versions
adopted in the fatty-acid confirmation (kernel_ffa_deploy.py: log2(Oleic/Linoleic) -> G_stack_FE on L2
labels, Linoleic acid -> G_stack on L2 labels).

Every overlaid bundle is checked against the bundle_sha256 of its card; the overlaid cards get a "staging"
field; the adoption manifest is written with paths relative to the staging root; the summary table gets one
row per model with the released and the staged values and the source of the change.

Usage:
  python kernel_stage_merge.py --grid-staging STAGING_V1_1 --adoption-staging STAGING_FATTY_ACID --dest STAGING_FINAL
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil

import pandas as pd

ADOPTED = {"log2(Oleic/Linoleic)": ("ratio_Oleic_Linoleic", "A3", "G_stack_FE + L2 training labels"),
           "Linoleic acid": ("Linoleic_acid", "A4", "G_stack + L2 training labels")}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-staging", required=True)
    ap.add_argument("--adoption-staging", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--grid-label", default="v1.1 grids", help="source label of the grid-staged models")
    a = ap.parse_args()
    if os.path.exists(a.dest):
        raise SystemExit(f"{a.dest} exists")
    shutil.copytree(a.grid_staging, a.dest)
    summary = pd.read_csv(os.path.join(a.dest, "maize_kernel_staging_summary.csv"))
    summary.insert(2, "source", a.grid_label)
    manifest = json.load(open(os.path.join(a.adoption_staging, "staging_manifest.json"), encoding="utf-8"))
    for target, (slug, arm, model) in ADOPTED.items():
        bundle_rel = f"models/maize/kernel/{slug}/model.npz"
        card_rel = f"registry/cards/maize/CUBIC_kernel_{slug}.json"
        for rel in (bundle_rel, card_rel):
            assert os.path.exists(os.path.join(a.dest, rel)), rel
            shutil.copyfile(os.path.join(a.adoption_staging, rel), os.path.join(a.dest, rel))
        card_path = os.path.join(a.dest, card_rel)
        card = json.load(open(card_path, encoding="utf-8"))
        assert card["bundle_sha256"] == sha256_file(os.path.join(a.dest, bundle_rel)), slug
        card["staging"] = dict(grid_config="v1.0",
                               note=f"adopted after the fatty-acid confirmation on new outer folds (arm {arm}: {model}); "
                                    "accuracy and interval from the release-partition out-of-fold predictions; "
                                    "narrative fields as released")
        with open(card_path, "w", encoding="utf-8") as f:
            json.dump(card, f, indent=2, ensure_ascii=False)
        i = summary.index[summary.target == target]
        assert len(i) == 1, target
        i = i[0]
        entry = next(m for m in manifest["models"] if m["target"] == target)
        summary.loc[i, "source"] = f"fatty-acid confirmation, arm {arm} ({model})"
        summary.loc[i, "alpha_v1_1"] = json.dumps([entry["selection"]["alpha_gblup"], entry["selection"]["alpha_rkhs"]]
                                                  + ([entry["selection"]["alpha_fe"]] if "alpha_fe" in entry["selection"] else []))
        summary.loc[i, "rkhs_h_v1_1"] = entry["selection"]["rkhs_h"]
        summary.loc[i, "random_R2_v1_1"] = card["cv_metrics"]["random"]["R2"]
        summary.loc[i, "random_r_v1_1"] = card["cv_metrics"]["random"]["r"]
        summary.loc[i, "genetic_R2_v1_1"] = card["cv_metrics"]["genetic"]["R2"]
        summary.loc[i, "q90_v1_1"] = card["conformal"]["q90"]
        summary.loc[i, "coverage_v1_1"] = card["conformal"]["coverage"]
        summary.loc[i, "bundle_sha256_v1_1"] = card["bundle_sha256"]
        summary.loc[i, "reload_max_abs_diff"] = entry["reload_max_abs_diff"]
    for m in manifest["models"]:
        m["bundle"] = "models/maize/kernel/" + m["bundle"].split("/models/maize/kernel/", 1)[1]
    with open(os.path.join(a.dest, "fatty_acid_adoption_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    summary = summary.rename(columns=lambda c: c.replace("_v1_0", "_release").replace("_v1_1", "_staged"))
    summary.to_csv(os.path.join(a.dest, "maize_kernel_staging_summary.csv"), index=False)
    print(json.dumps(dict(n_models=len(summary), sources=summary.source.value_counts().to_dict())))


if __name__ == "__main__":
    main()
