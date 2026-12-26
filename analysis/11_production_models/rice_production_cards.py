"""rice_production_cards.py -- rice: build every per-dataset deliverable (accuracy table,
conformal table, candidate-inclusion tally, model cards, model bundles + manifest) once the worker
outputs for a dataset are present under <out_dir>.

Usage (run once per dataset, after its 4 scheme outputs -- random0, random1, genetic, final -- are
present in <out_dir>):
    python rice_production_cards.py --dataset Rice210 --out_dir OUT --models_dir MODELS --tables_dir TABLES --cards_dir CARDS
"""
from __future__ import annotations
import os
import sys
import json
import argparse
import hashlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rice_production_lib as rl
import rice_production_aggregate as agg

DATASET_INFO = {
    "Rice210": dict(species="Oryza sativa", population="Rice210 (RIL mapping population; atlas, flag-leaf metabolome)",
                     tissue="flag-leaf", has_T=True,
                     feature_namespace="local folder: atlas Rice210 1619-marker grid (fixed column order; no external chrom:pos ID retained in the prepared data -- see limitations); "
                                        "T: Affymetrix Rice Genome Array probe sets (Os.*_at), 24994 probes",
                     reference="atlas Rice210 setup (G marker grid + flag-leaf expression array + flag-leaf GC-MS metabolome; earlier preparation lineage)"),
    "HZAU_leaf": dict(species="Oryza sativa", population="HZAU 529 (diverse accession panel; preparation)",
                       tissue="leaf", has_T=False,
                       feature_namespace="G: geno529 63582-SNP panel (chrom:pos:id in geno529_snps.csv), window-thinned, call>=0.9 & MAF>=0.05",
                       reference="HZAU 529-line panel, leaf metabolite/expression features (Chen 2014 source; whole-panel-eligible preparation)"),
    "HZAU_grain": dict(species="Oryza sativa", population="HZAU 529 (diverse accession panel; preparation)",
                        tissue="grain", has_T=False,
                        feature_namespace="G: geno529 63582-SNP panel (chrom:pos:id in geno529_snps.csv), window-thinned, call>=0.9 & MAF>=0.05",
                        reference="HZAU 529-line panel, grain metabolite/expression features (Chen 2016 source; whole-panel-eligible preparation)"),
}

APPLICABILITY = dict(T_coverage_refuse_below=0.9, T_coverage_warn_below=0.98,
                      G_coverage_refuse_below=0.9, G_coverage_warn_below=0.98,
                      relatedness_loo_percentile=5)


def loo_relatedness_threshold(K_G, pct=5):
    K = K_G.copy()
    np.fill_diagonal(K, -np.inf)
    loo_max = K.max(axis=1)
    return float(np.percentile(loo_max, pct))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--models_dir", required=True)
    ap.add_argument("--tables_dir", required=True)
    ap.add_argument("--cards_dir", required=True)
    ap.add_argument("--fallback_json", default=None, help="optional G-only LIN-G fallback params (Rice210 only)")
    args = ap.parse_args()

    info = DATASET_INFO[args.dataset]
    z = np.load(os.path.join(args.data_dir, f"{args.dataset}.npz"), allow_pickle=True)
    Y = np.asarray(z["Y"], float)
    K_G = np.asarray(z["K_G"], float)
    targets = [str(x) for x in z["targets"]]
    n_targets = len(targets)

    schemes = agg.load_all_schemes(args.out_dir, args.dataset, targets)
    for k, v in schemes.items():
        print(f"[{args.dataset}] scheme={k}: n_targets_present={v['n_targets_present']}/{n_targets} missing={v['missing']}")

    acc_tab = agg.honest_accuracy_table(args.dataset, targets, Y, schemes)
    conf = agg.cv_plus_intervals(args.dataset, targets, Y, schemes)

    fallback_params = {}
    if args.fallback_json and os.path.exists(args.fallback_json):
        with open(args.fallback_json, encoding="utf-8") as f:
            fallback_params = json.load(f)

    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.cards_dir, exist_ok=True)
    references_dir = os.path.join(args.models_dir, "references")
    enet_ref = agg.extract_shared_enet_reference(schemes["final"]["selections"], references_dir, args.dataset)
    if not enet_ref:
        # Either no ENET target, or (as for HZAU_grain, whose raw `final` JSON hit ~810MB before a
        # remote pre-pass already deduplicated it) the shared fields were already stripped upstream
        # and the reference npz was placed directly under references_dir -- reuse it if present.
        pre_path = os.path.join(references_dir, f"{args.dataset}_ENET_reference.npz")
        if os.path.exists(pre_path) and any(s.get("params", {}).get("family") == "ENET"
                                             for s in schemes["final"]["selections"].values()):
            with open(pre_path, "rb") as f:
                enet_ref = dict(fname=f"{args.dataset}_ENET_reference.npz", sha256=agg.sha256_bytes(f.read()))
    if enet_ref:
        print(f"[{args.dataset}] shared ENET standardisation reference: {enet_ref['fname']} "
              f"(sha256 {enet_ref['sha256'][:12]}...)")

    # KRR reference: rice_production_krr.py already strips final_cols/mean/scale/train_rows and writes
    # the shared reference (standardisation state + training-G block) into <out_dir>/references/
    # at patch time (to avoid ever materialising the per-target bloat ENET's did) -- just copy it
    # into <models_dir>/references/ here. Fall back to extract_shared_krr_reference (strip now) only
    # if for some reason the inline fields are still present (e.g. a manual non-patch re-run).
    krr_ref = None
    pre_krr_path = os.path.join(args.out_dir, "references", f"{args.dataset}_KRR_reference.npz")
    has_krr_target = any(s.get("params", {}).get("family") == "KRR" for s in schemes["final"]["selections"].values())
    if has_krr_target and os.path.exists(pre_krr_path):
        import shutil
        dst = os.path.join(references_dir, f"{args.dataset}_KRR_reference.npz")
        shutil.copyfile(pre_krr_path, dst)
        with open(dst, "rb") as f:
            krr_ref = dict(fname=f"{args.dataset}_KRR_reference.npz", sha256=agg.sha256_bytes(f.read()))
    elif has_krr_target:
        krr_ref = agg.extract_shared_krr_reference(schemes["final"]["selections"], references_dir,
                                                     args.dataset, G_raw=z["G_raw"])
    if krr_ref:
        print(f"[{args.dataset}] shared KRR standardisation+training reference: {krr_ref['fname']} "
              f"(sha256 {krr_ref['sha256'][:12]}...)")

    manifest_rows = []
    cards_written = 0
    relatedness_thr = loo_relatedness_threshold(K_G)
    applicability = dict(APPLICABILITY, relatedness_threshold_production=relatedness_thr)

    for ti, name in enumerate(targets):
        primary_sel = schemes["final"]["selections"].get(name)
        if primary_sel is None:
            continue
        fname, sha = agg.save_model_bundle(args.models_dir, args.dataset, name, primary_sel["params"], ti)
        cv_row = acc_tab.iloc[ti]
        conf_rec = conf.get(name)
        fb = None
        if info["has_T"] and primary_sel["selected"] != "LIN-G" and name in fallback_params:
            fb_fname, fb_sha = agg.save_model_bundle(args.models_dir, args.dataset, f"{name}_G_only", fallback_params[name], ti)
            fb = dict(fname=fb_fname, sha=fb_sha)
        card = agg.build_model_card(
            dataset=args.dataset, target=name, species=info["species"], population=info["population"],
            tissue=info["tissue"], stage="source-stage metadata (not independently re-verified in this analysis)",
            primary=primary_sel, cv_row=cv_row, conformal_rec=conf_rec,
            bundle_fname=fname, bundle_sha=sha, bundle_root="models", models_subdir="",
            applicability=applicability, feature_namespace=info["feature_namespace"], reference_txt=info["reference"],
            fallback=fb,
        )
        if primary_sel["selected"] == "ENET" and enet_ref:
            card["applicability_reference"]["ENET_standardisation"] = f"models/references/{enet_ref['fname']}"
        if primary_sel["selected"] == "KRR" and krr_ref:
            card["applicability_reference"]["KRR_standardisation"] = f"models/references/{krr_ref['fname']}"
        with open(os.path.join(args.cards_dir, f"{card['id']}.json"), "w", encoding="utf-8") as f:
            json.dump(card, f, ensure_ascii=False, indent=2)
        cards_written += 1
        manifest_rows.append(dict(target=name, model_id=card["id"], family=primary_sel["selected"],
                                   bundle_file=fname, bundle_sha256=sha,
                                   fallback_file=(fb["fname"] if fb else None), fallback_sha256=(fb["sha"] if fb else None)))

    os.makedirs(args.tables_dir, exist_ok=True)
    acc_tab.to_csv(os.path.join(args.tables_dir, f"{args.dataset}_accuracy.csv"), index=False)
    conf_df = pd.DataFrame([dict(target=k, **(v if v else {})) for k, v in conf.items()])
    conf_df.to_csv(os.path.join(args.tables_dir, f"{args.dataset}_conformal.csv"), index=False)
    pd.DataFrame(manifest_rows).to_csv(os.path.join(args.tables_dir, f"{args.dataset}_model_manifest.csv"), index=False)

    tally = acc_tab["final_selected_candidate"].value_counts().to_dict()
    print(f"[{args.dataset}] cards written: {cards_written}/{n_targets}; candidate tally (final): {tally}")
    summary = dict(dataset=args.dataset, n_targets=n_targets, cards_written=cards_written,
                    candidate_tally_final=tally,
                    r2_random_median=float(acc_tab["r2_random_mean"].median()),
                    r2_genetic_median=float(acc_tab["r2_genetic"].median()),
                    conformal_coverage_median=float(np.nanmedian([v["coverage"] for v in conf.values() if v])))
    with open(os.path.join(args.tables_dir, f"{args.dataset}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
