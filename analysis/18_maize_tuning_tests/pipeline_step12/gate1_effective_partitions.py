"""G1 effective design: apply section 4's all-row relatedness criterion consistently.
Preserves initial diagnostics and protocol sources; creates only new output files.
This validates prospective fitting rows, not fitted models or gates G2-G5.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

DATA_ROOT = "data/cubic"
PROJECT_ROOT = "maize_project"


def main(args):
    out = Path(args.out_dir)
    initial = Path(args.initial_dir) if args.initial_dir else out
    effective = out / "design/effective"
    initial_gate = json.loads((initial / "gate1_result.json").read_text(encoding="utf-8"))
    helper_path = Path(__file__).parent / "gate1_partitions.py"
    import hashlib
    digest = hashlib.sha256(helper_path.read_bytes()).hexdigest()
    if digest != initial_gate["script_sha256"]:
        raise ValueError("Initial G1 helper script hash changed")
    spec = importlib.util.spec_from_file_location("step12_g1_initial_helpers", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    require, sha, clean, write = helper.require, helper.sha, helper.clean, helper.write_json
    outputs = [effective / f"partitions_{t}_{s}.json" for t in ("leaf", "kernel") for s in ("random", "genetic")]
    outputs += [effective / "leaf_extension_exclusions.json", effective / "prospective_fit_indices_audit.json",
                effective / "effective_partition_hashes.json", effective / "effective_input_checks.json",
                out / "gate1_effective_result.json", out / "implementation_clarification_G1.md"]
    require(not any(p.exists() for p in outputs), "Refusing to overwrite effective G1 outputs")
    effective.mkdir(parents=True, exist_ok=True)
    old_hashes = json.loads((initial / "design/partition_hashes.json").read_text(encoding="utf-8"))
    for rel, expected in old_hashes["files"].items():
        require(sha(initial / rel) == expected, "Initial G1 output changed: " + rel)
    original_inputs = json.loads((initial / "design/gate1_input_checks.json").read_text(encoding="utf-8"))["checks"]
    input_checks = []
    data_root = Path(args.data_root)
    project_root = Path(args.project_root)

    def relocated(path):
        text = str(path).replace("\\", "/")
        for source, dest in ((DATA_ROOT, data_root), (PROJECT_ROOT, project_root)):
            if text.casefold().startswith(source.casefold() + "/"):
                return dest / text[len(source) + 1:]
        raise ValueError("Unmapped original input path: " + text)

    for entry in original_inputs:
        path = relocated(entry.get("original_protocol_path", entry["path"]))
        actual = sha(path)
        require(actual == entry["expected_sha256"], "Locked input changed: " + str(path))
        input_checks.append({"path": path, "sha256": actual, "matches": True})
    core_path = data_root / "meta/cubic_core.py"
    r4_path = data_root / "meta/step4/leaf_tuning_common.py"
    threshold = json.loads((data_root / "meta/step4/relatedness_threshold.json").read_text(encoding="utf-8-sig"))
    tau = float(threshold["tau_genetic_exclusion"])
    K_all = np.asarray(np.load(data_root / "meta/step4/grm_1379.npy", mmap_mode="r"), dtype=np.float64)
    K_kernel = np.asarray(np.load(project_root / "reports/step8_20261023/kernel/setup/grm_kernel.npy", mmap_mode="r"), dtype=np.float64)
    all_ids = np.asarray((data_root / "meta/step4/grm_1379_ids.txt").read_text(encoding="utf-8-sig").splitlines())
    make, source = helper.extract_function(core_path, "make_partitions", {"np": np})
    require(source["source_sha256"] == json.loads((initial / "design/frozen_function_extraction.json").read_text(encoding="utf-8"))["functions"][0]["source_sha256"], "Locked function provenance changed")
    reports, fit_audits, extension_schemes, leaf_change = {}, {}, {}, {}
    initial_hashes = {}
    for tissue in ("leaf", "kernel"):
        for scheme in ("random", "genetic"):
            key = tissue + "_" + scheme
            path = initial / f"design/partitions_{key}.json"
            initial_hashes[key] = sha(path)
            previous = json.loads(path.read_text(encoding="utf-8"))
            ids = np.asarray(previous["ids"], dtype=str)
            n = len(ids)
            groups = np.asarray(previous["ward25"]) if scheme == "genetic" else None
            K = K_all[:390, :390] if tissue == "leaf" else K_kernel
            raw = make(n, 20261028, groups, n_outer=7, n_inner=6)
            require(previous["seed"] == 20261028 and previous["n_outer"] == 7 and previous["n_inner"] == 6, "Initial design constants changed")
            prior_expected = helper.exclude_kernel_relatedness(raw, K, tau)[0] if tissue == "kernel" and scheme == "genetic" else raw
            require(clean(prior_expected) == previous["partitions"], "Initial partition source cannot be reproduced exactly")
            if scheme == "genetic":
                parts, exclusion = helper.exclude_kernel_relatedness(raw, K, tau)
            else:
                parts, exclusion = raw, []
            integrity = helper.inspect_partitions(parts, n, groups)
            require(integrity["status"] == "pass", "Effective integrity check failed: " + key)
            relation, pairs = (helper.relationship_audit(K, parts, ids, tau) if scheme == "genetic" else (None, []))
            require(not pairs, "Effective outer train/test relatedness failed: " + key)
            if tissue == "leaf" and scheme == "genetic":
                leaf_change = {
                    "per_outer_removed": [len(x["removed_train"]) for x in exclusion],
                    "row_fold_occurrences_removed": sum(len(x["removed_train"]) for x in exclusion),
                    "unique_core_ids_removed": sorted({str(ids[i]) for x in exclusion for i in x["removed_train"]}),
                    "outer_tests_preserved": all(np.array_equal(a["test"], b["test"]) for a, b in zip(raw, parts)),
                }
            fold_audits = []
            ext_records = []
            if tissue == "leaf":
                require(np.array_equal(all_ids[:390], ids), "Core/all1379 row mapping changed")
                allowed, _ = helper.extract_function(
                    r4_path, "allowed",
                    {"np": np, "scheme": scheme, "ext_idx": np.arange(390, 1379), "Kx": K_all[390:, :390], "TAU": tau},
                    parent_name="extended_fold")
            for part in parts:
                train, test = part["train"], part["test"]
                outer_checks = {
                    "core_fit_rows_disjoint_from_outer_test": np.intersect1d(train, test).size == 0,
                    "outer_fit_rows_unique": len(train) == len(np.unique(train)),
                }
                inner_audits = []
                extra_outer = allowed(test) if tissue == "leaf" else np.asarray([], dtype=int)
                augmented = np.concatenate([train, extra_outer]) if tissue == "leaf" else train
                outer_checks["augmented_fit_rows_disjoint_from_outer_test"] = np.intersect1d(augmented, test).size == 0
                outer_checks["augmented_fit_rows_unique"] = len(augmented) == len(np.unique(augmented))
                if scheme == "genetic":
                    full_K = K_all if tissue == "leaf" else K
                    outer_max = float(full_K[np.ix_(augmented, test)].max())
                    outer_checks["all_outer_fit_rows_at_or_below_tau"] = outer_max <= tau
                else:
                    outer_max = None
                extras_inner = []
                for inner_index, (tr, va) in enumerate(part["inner"]):
                    extra = np.intersect1d(extra_outer, allowed(va)) if tissue == "leaf" else np.asarray([], dtype=int)
                    extras_inner.append(extra)
                    aug_inner = np.concatenate([tr, extra]) if tissue == "leaf" else tr
                    checks = {
                        "core_fit_disjoint_from_inner_validation": np.intersect1d(tr, va).size == 0,
                        "core_fit_disjoint_from_outer_test": np.intersect1d(tr, test).size == 0,
                        "augmented_fit_disjoint_from_inner_validation": np.intersect1d(aug_inner, va).size == 0,
                        "augmented_fit_disjoint_from_outer_test": np.intersect1d(aug_inner, test).size == 0,
                        "core_fit_and_validation_partition_retained_outer_core": np.array_equal(np.union1d(tr, va), train),
                        "augmented_inner_fit_subset_of_outer_augmented_fit": np.setdiff1d(aug_inner, augmented).size == 0,
                        "unique_augmented_inner_fit_rows": len(np.unique(aug_inner)) == len(aug_inner),
                    }
                    extra_max = None
                    if tissue == "leaf" and scheme == "genetic":
                        extra_max = float(K_all[np.ix_(extra, np.union1d(test, va))].max()) if len(extra) else None
                        checks["extension_relatedness_to_test_and_validation_at_or_below_tau"] = extra_max is None or extra_max <= tau
                    require(all(checks.values()), "Prospective inner fitting row audit failed")
                    inner_audits.append({
                        "inner": inner_index, "core_fit_count": len(tr), "validation_count": len(va),
                        "extension_fit_count": len(extra), "augmented_fit_count": len(aug_inner),
                        "extension_max_relationship_to_outer_test_or_inner_validation": extra_max,
                        "checks": checks,
                    })
                require(all(outer_checks.values()), "Prospective outer fitting row audit failed")
                fold_audits.append({
                    "outer": part["outer"], "core_fit_count": len(train), "test_count": len(test),
                    "extension_fit_count": len(extra_outer), "augmented_fit_count": len(augmented),
                    "maximum_augmented_train_to_test_relationship": outer_max,
                    "checks": outer_checks, "inner": inner_audits,
                })
                if tissue == "leaf":
                    ext_records.append({
                        "outer": part["outer"],
                        "outer_train_extra_all1379_indices": extra_outer,
                        "inner_train_extra_all1379_indices": extras_inner,
                        "n_extras_retained": len(extra_outer), "n_extras_excluded": 989 - len(extra_outer),
                        "inner_validation_and_outer_test_use_effective_a390_only": True,
                    })
            if tissue == "leaf":
                extension_schemes[scheme] = ext_records
            fit_audits[key] = {"status": "pass", "scope": "prospective indices only; no model fit executed", "folds": fold_audits}
            reports[key] = {"status": "pass", "integrity": integrity, "relatedness": relation, "prospective_fit_indices": "pass"}
            payload = {
                "schema": "step12_effective_partitions_v1", "tissue": tissue, "scheme": scheme,
                "ids": ids, "seed": 20261028, "n_outer": 7, "n_inner": 6, "ward25": groups,
                "method": "original locked cubic_core.make_partitions plus section 4 all-outer-training-row relatedness exclusion for genetic scheme",
                "index_space": "zero-based positions in ids",
                "function_source_sha256": source["source_sha256"], "function_segment_sha256": source["source_segment_sha256"],
                "source_initial_design_sha256": initial_hashes[key],
                "relatedness_tau": tau if scheme == "genetic" else None,
                "relatedness_postprocessing": "drop core outer train rows with max GRM to outer test > tau; intersect both sides of each inner fold with retained core train" if scheme == "genetic" else "none",
                "exclusions": exclusion, "partitions": parts,
                "shared_leaf_arm_contract": "Every leaf T, G, G+T, Stack, Auto and old-grid comparison arm uses these same retained a390 rows for fitting and evaluation-label construction; G extensions follow effective leaf_extension_exclusions.json" if tissue == "leaf" else None,
                "implementation_basis": "section 4 G1 universal train-test criterion; an implementation interpretation, not a user amendment",
                "g1_status": "pass", "model_execution_authorized": False,
                "remaining_gates": ["G2", "G3", "G4_runtime", "G5"],
            }
            write(effective / f"partitions_{key}.json", payload)
    write(effective / "leaf_extension_exclusions.json", {
        "status": "pass", "ids": all_ids, "index_space": "all1379; first390=a390, last989=extensions", "tau": tau,
        "method": "exact locked extended_fold.allowed() AST; outer=allowed(test), inner=intersection(allowed(test), allowed(effective_validation))",
        "schemes": extension_schemes,
    })
    write(effective / "prospective_fit_indices_audit.json", {
        "status": "pass", "scope": "prospective fitting and feature-construction row index sets; actual model code still requires G4 runtime assertions",
        "models_fitted": 0, "gates_G2_to_G5_assessed": False, "reports": fit_audits,
    })
    write(effective / "effective_input_checks.json", {"status": "pass", "checks": input_checks})
    clarification = [
        "# G1 implementation note: uniformly enforce outer training row relatedness condition",
        "",
        "This record explains the implementation interpretation of the locked original text; it does not modify the protocol and is not a user-published A2 supplementary document.",
        "",
        "The handover document §3.1 describes the relatedness exclusion rule for 989 extended strains, but does not explicitly prohibit exclusion of a390 core training rows.",
        "The original G1 acceptance text in §4 is:",
        "> After relatedness exclusion, there are no pairs exceeding τ between outer training and outer test.",
        "",
        "Therefore the effective design, per the explicit acceptance condition in §4, applies the same threshold exclusion to all outer core training rows of genetic relative to outer test rows;"
        "Inner training and validation rows for leaf and seed are intersected with the retained outer core training rows."
        "The original cc.make_partitions function, seed, outer test assignment, and Ward25 cluster assignment remain unchanged.",
        "",
        f"Leaf genetic outer fold 0..6 excluded core training row count: {leaf_change['per_outer_removed']};"
        f"Total {leaf_change['row_fold_occurrences_removed']} row×fold records, {len(leaf_change['unique_core_ids_removed'])} unique strains.",
        "All leaf T/G/G+T/stacking/auto-family-selection and old-grid comparison arms on the new partition must uniformly use the effective a390 index;"
        "Label construction must also use these effective training rows. Relatedness exclusion is a fixed design step that does not read target labels.",
        "",
        "Random partitioning does not add relatedness exclusion. The 989 extended strains continue to reuse the original code of the locked extended_fold.allowed: "
        "The outer layer excludes by test, while the inner layer excludes by both the outer test and the current effective validation. Extended strains do not enter validation or test.",
        "",
        "G2 baseline reproduction still uses its original 5-fold design and locked behavior; this note does not change the G2 comparison target.",
        "",
        "The initial gate1_result.json, the original partitions under design/, and the fail diagnostics are all preserved and not overwritten; "
        "the current effective design is located at design/effective/, and the primary gate result is gate1_effective_result.json.",
        "This pass conclusion only covers the G1 and pre-specified fit index checks; no model has been fitted, and it does not imply that G2, G3, G4 runtime or G5 have passed.",
    ]
    with (out / "implementation_clarification_G1.md").open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(clarification) + "\n")
    hashes = {p.relative_to(out).as_posix(): sha(p) for p in outputs if p.exists()}
    write(effective / "effective_partition_hashes.json", {
        "created_before_model_fit": True, "script_sha256": sha(__file__),
        "initial_gate_sha256": sha(initial / "gate1_result.json"), "files": hashes,
    })
    result = {
        "gate": "G1", "status": "pass", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_basis": "The locked handoff section 4's universal outer train/test relatedness acceptance criterion is applied to all core rows. Section 3.1 does not prohibit core exclusion. This is an implementation interpretation, not a protocol edit or a user amendment.",
        "protocol_sources_modified": False, "initial_diagnostic_retained": True,
        "initial_gate_sha256": sha(initial / "gate1_result.json"),
        "effective_design_directory": "design/effective",
        "reports": reports, "leaf_genetic_change": leaf_change,
        "prospective_fit_indices_audit": {"status": "pass", "path": "design/effective/prospective_fit_indices_audit.json", "models_fitted": 0},
        "leaf_extension_relatedness_status": "pass", "script_sha256": sha(__file__),
        "full_model_run_allowed": False, "gates_G2_G3_G4_G5_still_required": True,
        "clarification_record": "implementation_clarification_G1.md",
        "old_five_fold_G2_design_unchanged": True,
        "remote_cli": "--data-root PATH --project-root PATH --out-dir OUTPUT_ROOT --initial-dir ROOT_CONTAINING_INITIAL_G1_OUTPUTS",
        "runtime": {"python": sys.version, "numpy": np.__version__},
    }
    write(out / "gate1_effective_result.json", result)
    print(json.dumps({"gate": "G1", "effective_status": "pass", "per_scheme": {k: v["status"] for k, v in reports.items()},
                      "leaf_core_removal_counts": leaf_change["per_outer_removed"],
                      "leaf_unique_core_ids_removed": len(leaf_change["unique_core_ids_removed"]),
                      "models_fitted": 0}, ensure_ascii=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--project-root", default=PROJECT_ROOT)
    parser.add_argument("--out-dir", default=PROJECT_ROOT + "/reports/step12_20261028/run")
    parser.add_argument("--initial-dir")
    main(parser.parse_args())

