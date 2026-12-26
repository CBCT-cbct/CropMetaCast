"""step12 G1 only: reuse exact fixed partition source, preserve unresolved scope.
Run locally or with relocated data/project roots. Creates files exclusively; no models.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

SEED = 20261028
N_OUTER = 7
N_INNER = 6
ORIGINAL_DATA = "data/cubic"
ORIGINAL_PROJECT = "maize_project"


def sha(path):
    with Path(path).open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(clean(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def norm(path):
    return str(path).replace("\\", "/").casefold()


def extract_function(path, name, environment, parent_name=None):
    source = Path(path).read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(path))
    candidates = tree.body
    if parent_name:
        parent = next(n for n in candidates if isinstance(n, ast.FunctionDef) and n.name == parent_name)
        candidates = parent.body
    node = next(n for n in candidates if isinstance(n, ast.FunctionDef) and n.name == name)
    code = compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec")
    namespace = dict(environment)
    exec(code, namespace)
    snippet = ast.get_source_segment(source, node)
    record = {
        "source_path": str(path), "source_sha256": sha(path),
        "function": name, "parent_function": parent_name,
        "line_start": node.lineno, "line_end": node.end_lineno,
        "source_segment_sha256": hashlib.sha256(snippet.encode("utf-8")).hexdigest(),
        "source_segment": snippet,
        "method": "compile original FunctionDef AST without importing module or rewriting its logic",
    }
    return namespace[name], record


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect_partitions(parts, n, groups=None):
    tests = np.zeros(n, dtype=int)
    errors = []
    details = []
    require(len(parts) == N_OUTER, "Wrong outer fold count")
    for part in parts:
        train, test = part["train"], part["test"]
        tests[test] += 1
        seen = np.zeros(n, dtype=int)
        checks = {
            "outer_train_unique": len(np.unique(train)) == len(train),
            "outer_test_unique": len(np.unique(test)) == len(test),
            "outer_train_test_disjoint": np.intersect1d(train, test).size == 0,
            "six_inner_folds": len(part["inner"]) == N_INNER,
            "nonempty_outer_train_and_test": len(train) > 0 and len(test) > 0,
        }
        inner_counts = []
        for tr, va in part["inner"]:
            seen[va] += 1
            ok = (
                len(np.unique(tr)) == len(tr)
                and len(np.unique(va)) == len(va)
                and len(tr) > 0 and len(va) > 0
                and np.intersect1d(tr, va).size == 0
                and np.array_equal(np.union1d(tr, va), train)
                and np.intersect1d(tr, test).size == 0
                and np.intersect1d(va, test).size == 0
            )
            checks.setdefault("inner_train_validation_integrity", True)
            checks["inner_train_validation_integrity"] &= bool(ok)
            inner_counts.append({"train": len(tr), "validation": len(va)})
        expected = np.zeros(n, dtype=int)
        expected[train] = 1
        checks["inner_validation_covers_retained_outer_train_exactly_once"] = bool(np.array_equal(seen, expected))
        if groups is not None:
            checks["outer_ward25_disjoint"] = np.intersect1d(groups[train], groups[test]).size == 0
            checks["inner_ward25_disjoint"] = all(np.intersect1d(groups[tr], groups[va]).size == 0 for tr, va in part["inner"])
        errors.extend(f"outer={part['outer']}:{key}" for key, ok in checks.items() if not ok)
        details.append({"outer": part["outer"], "train": len(train), "test": len(test), "inner_counts": inner_counts, "checks": checks})
    each_once = bool(np.all(tests == 1))
    if not each_once:
        errors.append("each_id_tested_exactly_once")
    one_outer_per_cluster = True
    if groups is not None:
        outer_by_id = np.full(n, -1)
        for part in parts:
            outer_by_id[part["test"]] = part["outer"]
        one_outer_per_cluster = all(len(np.unique(outer_by_id[groups == g])) == 1 for g in np.unique(groups))
        if not one_outer_per_cluster:
            errors.append("ward25_cluster_crosses_outer_folds")
    return {
        "status": "pass" if not errors else "fail",
        "each_id_tested_exactly_once": each_once,
        "ward25_cluster_in_one_outer_fold": one_outer_per_cluster if groups is not None else None,
        "outer_folds": details,
        "errors": errors,
    }


def relationship_audit(K, parts, ids, tau):
    result = []
    pairs = []
    unique_train_ids = set()
    for part in parts:
        train, test = part["train"], part["test"]
        values = K[np.ix_(train, test)]
        trpos, tepos = np.where(values > tau)
        failing_train = np.unique(train[trpos])
        unique_train_ids.update(str(ids[i]) for i in failing_train)
        result.append({
            "outer": part["outer"], "n_train": len(train), "n_test": len(test),
            "maximum_train_test_relationship": float(values.max()),
            "n_training_rows_above_tau": len(failing_train),
            "training_indices_above_tau": failing_train,
            "training_ids_above_tau": [str(ids[i]) for i in failing_train],
            "n_directed_train_test_pairs_above_tau": len(trpos),
        })
        for a, b in zip(trpos, tepos):
            pairs.append({
                "outer_fold": part["outer"], "train_index": int(train[a]), "test_index": int(test[b]),
                "train_id": str(ids[train[a]]), "test_id": str(ids[test[b]]),
                "relationship": float(values[a, b]), "tau": tau,
            })
    unordered = {tuple(sorted((p["train_id"], p["test_id"]))) for p in pairs}
    return {
        "status": "pass" if not pairs else "fail",
        "tau": tau, "folds": result,
        "training_row_fold_occurrences_above_tau": sum(x["n_training_rows_above_tau"] for x in result),
        "unique_training_ids_above_tau_count": len(unique_train_ids),
        "unique_training_ids_above_tau": sorted(unique_train_ids),
        "directed_train_test_pair_occurrences_above_tau": len(pairs),
        "unique_unordered_pairs_above_tau": len(unordered),
    }, pairs


def exclude_kernel_relatedness(raw, K, tau):
    parts = []
    exclusion = []
    for part in raw:
        tr, te = part["train"], part["test"]
        keep = tr[K[np.ix_(tr, te)].max(axis=1) <= tau]
        removed = np.setdiff1d(tr, keep)
        parts.append({
            "outer": part["outer"], "train": keep, "test": te,
            "inner": [(np.intersect1d(a, keep), np.intersect1d(b, keep)) for a, b in part["inner"]],
        })
        exclusion.append({"outer": part["outer"], "original_train": tr, "removed_train": removed})
    return parts, exclusion


def main(args):
    out = Path(args.out_dir)
    design = out / "design"
    design.mkdir(parents=True, exist_ok=True)
    destinations = [
        out / "gate1_result.json", design / "gate1_input_checks.json",
        design / "frozen_function_extraction.json", design / "leaf_extension_exclusions.json",
        design / "leaf_genetic_relatedness_violations.csv", design / "partition_hashes.json",
        design / "gate1_scope_review.md",
    ]
    destinations += [design / f"partitions_{t}_{s}.json" for t in ("leaf", "kernel") for s in ("random", "genetic")]
    require(not any(p.exists() for p in destinations), "Refusing to overwrite any existing G1 output")
    data_root = Path(args.data_root)
    project_root = Path(args.project_root)
    meta = data_root / "meta"
    protocol_path = Path(args.protocol) if args.protocol else meta / "step12/protocol_step12.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    sha_file = protocol_path.parent / "protocol_step12.sha256"
    hash_lines = [line.split() for line in sha_file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    protocol_expected = next(x[0] for x in hash_lines if x[-1] == protocol_path.name)
    require(sha(protocol_path) == protocol_expected, "Fixed protocol hash mismatch")
    core = meta / "cubic_core.py"
    r4 = meta / "step4/leaf_tuning_common.py"
    leaf_analysis = data_root / "results/analysis_set_and_frozen_scores.csv"
    leaf_expression = data_root / "results/cubic_T_log1pTPM_390lines.npz"
    ext_path = meta / "step4/extended_lines_989.csv"
    grm_ids_path = meta / "step4/grm_1379_ids.txt"
    grm_leaf_path = meta / "step4/grm_1379.npy"
    threshold_path = meta / "step4/relatedness_threshold.json"
    setup = project_root / "reports/step8_20261023/kernel/setup"
    kernel_data = setup / "kernel_data.npz"
    kernel_clusters = setup / "clusters_kernel.csv"
    grm_kernel_path = setup / "grm_kernel.npy"
    handoff = protocol_path.parent / "step12_handover_document.md"
    addendum = protocol_path.parent / "protocol_step12_addendum_A1.md"
    expected_by_path = {norm(item["path"]): item for item in protocol["inputs"]}
    input_checks = []
    for path in (core, r4, leaf_analysis, leaf_expression, ext_path, grm_ids_path, grm_leaf_path, threshold_path,
                 kernel_data, kernel_clusters, grm_kernel_path):
        if path.is_relative_to(data_root):
            original = ORIGINAL_DATA + "/" + path.relative_to(data_root).as_posix()
        else:
            original = ORIGINAL_PROJECT + "/" + path.relative_to(project_root).as_posix()
        record = expected_by_path.get(norm(original))
        require(record is not None, "No protocol hash for " + str(path))
        actual = sha(path)
        input_checks.append({"path": str(path), "original_protocol_path": record["path"], "expected_sha256": record["sha256"], "actual_sha256": actual,
                             "expected_bytes": record["bytes"], "actual_bytes": path.stat().st_size,
                             "matches": actual == record["sha256"] and path.stat().st_size == record["bytes"]})
    input_checks += [
        {"path": str(protocol_path), "expected_sha256": protocol_expected, "actual_sha256": sha(protocol_path), "matches": sha(protocol_path) == protocol_expected},
        {"path": str(handoff), "expected_sha256": protocol["handoff_document"]["sha256"], "actual_sha256": sha(handoff),
         "matches": sha(handoff) == protocol["handoff_document"]["sha256"]},
    ]
    add_expected = next(x[0] for x in hash_lines if x[-1] == addendum.name)
    input_checks.append({"path": str(addendum), "expected_sha256": add_expected, "actual_sha256": sha(addendum), "matches": sha(addendum) == add_expected})
    require(all(x["matches"] for x in input_checks), "Fixed G1 input hash mismatch")
    tau = float(json.loads(threshold_path.read_text(encoding="utf-8-sig"))["tau_genetic_exclusion"])
    require(tau == protocol["partitions"]["relatedness_exclusion_tau"], "Relatedness tau mismatch")
    a390 = pd.read_csv(leaf_analysis, dtype={"line": str})
    leaf_ids = a390["line"].to_numpy(str)
    leaf_groups = a390["ward25"].to_numpy()
    require(len(leaf_ids) == 390 and len(set(leaf_ids)) == 390, "Invalid a390 IDs")
    require(pd.notna(leaf_groups).all() and len(np.unique(leaf_groups)) == 25, "Invalid leaf Ward25 groups")
    with np.load(leaf_expression, allow_pickle=False) as archive:
        require(np.array_equal(archive["ids"].astype(str), leaf_ids), "Expression IDs do not exactly match a390 ordering")
    all_ids = np.asarray(grm_ids_path.read_text(encoding="utf-8-sig").splitlines(), dtype=str)
    ext_ids = pd.read_csv(ext_path, dtype={"line": str})["line"].to_numpy(str)
    require(len(ext_ids) == 989 and len(set(ext_ids)) == 989, "Invalid leaf extension IDs")
    require(len(all_ids) == 1379 and len(set(all_ids)) == 1379, "Invalid leaf GRM IDs")
    require(np.array_equal(all_ids, np.concatenate([leaf_ids, ext_ids])), "Leaf GRM ID alignment mismatch")
    K_leaf_all = np.asarray(np.load(grm_leaf_path, mmap_mode="r"), dtype=np.float64)
    require(K_leaf_all.shape == (1379, 1379) and np.isfinite(K_leaf_all).all(), "Invalid leaf GRM")
    K_leaf = K_leaf_all[:390, :390]
    with np.load(kernel_data, allow_pickle=False) as archive:
        kernel_ids = archive["ids"].astype(str)
    clusters = pd.read_csv(kernel_clusters, dtype={"line": str})
    require(len(kernel_ids) == 1327 and len(set(kernel_ids)) == 1327, "Invalid kernel IDs")
    require(len(clusters) == 1327 and len(set(clusters.line)) == 1327 and set(clusters.line) == set(kernel_ids), "Kernel cluster ID mismatch")
    kernel_groups = clusters.set_index("line").loc[kernel_ids, "ward25"].to_numpy()
    require(pd.notna(kernel_groups).all() and len(np.unique(kernel_groups)) == 25, "Invalid kernel Ward25 groups")
    K_kernel = np.asarray(np.load(grm_kernel_path, mmap_mode="r"), dtype=np.float64)
    require(K_kernel.shape == (1327, 1327) and np.isfinite(K_kernel).all(), "Invalid kernel GRM")
    make_partitions, source_info = extract_function(core, "make_partitions", {"np": np})
    ext_idx = np.arange(390, 1379)
    Kx = K_leaf_all[390:, :390]
    extracted_allowed = []
    extension_schemes = {}
    reports = {}
    leaf_conflict = None
    all_leaf_pairs = []
    for tissue, ids, groups, K in (("leaf", leaf_ids, leaf_groups, K_leaf), ("kernel", kernel_ids, kernel_groups, K_kernel)):
        for scheme in ("random", "genetic"):
            grouping = groups if scheme == "genetic" else None
            raw = make_partitions(len(ids), SEED, grouping, n_outer=N_OUTER, n_inner=N_INNER)
            repeated = make_partitions(len(ids), SEED, grouping, n_outer=N_OUTER, n_inner=N_INNER)
            require(clean(raw) == clean(repeated), "Fixed partition function is not deterministic")
            raw_checks = inspect_partitions(raw, len(ids), grouping)
            require(raw_checks["status"] == "pass", "Raw partition integrity failed")
            parts, exclusions = raw, []
            if tissue == "kernel" and scheme == "genetic":
                parts, exclusions = exclude_kernel_relatedness(raw, K, tau)
            checks = inspect_partitions(parts, len(ids), grouping)
            relation = None
            if scheme == "genetic":
                relation, pairs = relationship_audit(K, parts, ids, tau)
                if tissue == "leaf":
                    leaf_conflict = relation
                    all_leaf_pairs = pairs
            if tissue == "leaf":
                allowed, allowed_record = extract_function(r4, "allowed", {"np": np, "scheme": scheme, "ext_idx": ext_idx, "Kx": Kx, "TAU": tau}, parent_name="extended_fold")
                if not extracted_allowed:
                    extracted_allowed.append(allowed_record)
                extension_parts = []
                for part in parts:
                    outer_allowed = allowed(part["test"])
                    inner_allowed = [np.intersect1d(outer_allowed, allowed(va)) for _, va in part["inner"]]
                    if scheme == "genetic":
                        require(np.all(K_leaf_all[np.ix_(outer_allowed, part["test"])] <= tau), "Leaf extra outer relatedness violation")
                        for extra, (_, va) in zip(inner_allowed, part["inner"]):
                            require(np.all(K_leaf_all[np.ix_(extra, np.union1d(part["test"], va))] <= tau), "Leaf extra inner relatedness violation")
                    extension_parts.append({
                        "outer": part["outer"], "outer_train_extra_all1379_indices": outer_allowed,
                        "n_extras_retained": len(outer_allowed), "n_extras_excluded": 989 - len(outer_allowed),
                        "inner_train_extra_all1379_indices": inner_allowed,
                        "inner_validation_and_outer_test_use_a390_only": True,
                    })
                extension_schemes[scheme] = extension_parts
            status = "pass" if checks["status"] == "pass" and (relation is None or relation["status"] == "pass") else "fail"
            reports[tissue + "_" + scheme] = {"status": status, "raw_integrity": raw_checks, "effective_integrity": checks, "relatedness": relation}
            payload = {
                "schema": "step12_partitions_v1", "tissue": tissue, "scheme": scheme,
                "ids": ids, "seed": SEED, "n_outer": N_OUTER, "n_inner": N_INNER,
                "method": "fixed cubic_core.make_partitions; numpy default_rng; shuffled rows or size-balanced Ward25",
                "index_space": "zero-based positions in ids",
                "function_source_sha256": source_info["source_sha256"],
                "function_segment_sha256": source_info["source_segment_sha256"],
                "ward25": groups if scheme == "genetic" else None,
                "relatedness_tau": tau if scheme == "genetic" else None,
                "relatedness_postprocessing": (
                    "kernel outer train rows above tau to outer test excluded; both inner sides intersect retained outer train"
                    if tissue == "kernel" and scheme == "genetic"
                    else "leaf a390 retained under explicit section 3.1/fixed extended_fold scope; extension masks saved separately; G1 scope requires user clarification"
                    if tissue == "leaf" and scheme == "genetic" else "none"),
                "exclusions": exclusions, "partitions": parts,
                "g1_status": status, "model_execution_authorized": False,
            }
            write_json(design / f"partitions_{tissue}_{scheme}.json", payload)
    write_json(design / "gate1_input_checks.json", {"status": "pass", "checks": input_checks})
    write_json(design / "frozen_function_extraction.json", {"functions": [source_info] + extracted_allowed})
    write_json(design / "leaf_extension_exclusions.json", {
        "index_space": "all1379: a390 indices 0..389; extension indices 390..1378",
        "ids": all_ids, "n_core": 390, "n_extension": 989, "tau": tau,
        "method": "exact allowed() AST extracted from fixed r4.extended_fold; outer extras=allowed(test); inner extras=intersection(allowed(test),allowed(validation))",
        "status": "pass", "schemes": extension_schemes,
    })
    with (design / "leaf_genetic_relatedness_violations.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["outer_fold", "train_index", "test_index", "train_id", "test_id", "relationship", "tau"])
        writer.writeheader()
        writer.writerows(all_leaf_pairs)
    require(leaf_conflict is not None, "Missing leaf genetic audit")
    quotes = {
        "section_3_1": "G model extended training: 989 extended strains can be added to training, but under genetic partitioning, those whose maximum GRM relatedness coefficient with the outer test strains exceeds τ are excluded (same as r4.extended_fold). Extended strains never enter any tuning set or test set.",
        "section_4_G1": "After relatedness exclusion, there are no pairs exceeding τ between outer training and outer test.",
        "frozen_extended_fold": "tr_all_out = np.concatenate([base[\"train\"], allowed(base[\"test\"])])",
    }
    clarification = {
        "issue": "Scope ambiguity: section 3.1 and frozen extended_fold exclude leaf extras; section 4 G1 can be read as requiring zero over-threshold pairs for all leaf training rows.",
        "not_a_determination_of_author_intent": True,
        "exact_document_quotes": quotes,
        "candidate_A": {
            "description": "Explicitly authorize extending outer-test relatedness exclusion to a390 core rows consistently across all leaf arms, including T and old-grid baselines; intersect both inner sides with retained core rows.",
            "would_change": "Leaf training cohort and training/evaluation-label fit inputs; original outer test folds and original Ward25 allocation would remain.",
            "core_row_fold_occurrences_removed": leaf_conflict["training_row_fold_occurrences_above_tau"],
            "unique_core_ids_removed": leaf_conflict["unique_training_ids_above_tau_count"],
            "per_outer_counts": [r["n_training_rows_above_tau"] for r in leaf_conflict["folds"]],
            "implemented": False,
        },
        "candidate_B": {
            "description": "Explicitly clarify that the leaf G1 relatedness condition applies only to the 989 extension candidates; kernel exclusion continues for all its training rows.",
            "would_change": "G1 interpretation/documented scope; leaf a390 training rows, current partition files and locked extended_fold logic stay as generated.",
            "core_over_threshold_pairs_would_remain": leaf_conflict["directed_train_test_pair_occurrences_above_tau"],
            "implemented": False,
        },
    }
    status = "fail" if any(x["status"] == "fail" for x in reports.values()) else "pass"
    lines = [
        "# G1 kinship exclusion scope to be clarified",
        "",
        "Only partitions and audit were generated here; no model was run. Under the strict full-training-row interpretation, G1 failed; the following is protocol scope ambiguity, not an assumption of the author's intent.",
        "",
        "Handover document §3.1 original text:",
        "> " + quotes["section_3_1"],
        "",
        "Handover document §4 gating original text:",
        "> " + quotes["section_4_G1"],
        "",
        "Fixed r4.extended_fold retains base train, and applies allowed(test) only to extended lines.",
        f"Leaf genetic partition per-fold above-threshold core training row counts (outer 0..6): {clarification['candidate_A']['per_outer_counts']}.",
        f"Total {leaf_conflict['training_row_fold_occurrences_above_tau']} row x fold records, {leaf_conflict['unique_training_ids_above_tau_count']} unique a390 lines;"
        f"{leaf_conflict['directed_train_test_pair_occurrences_above_tau']} directed train-test pair records, {leaf_conflict['unique_unordered_pairs_above_tau']} deduplicated undirected line pairs.",
        f"Maximum GRM={max(x['maximum_train_test_relationship'] for x in leaf_conflict['folds']):.15g}, threshold={tau:.16g}.",
        "",
        "Neither of the two clarifications pending user selection has been executed:",
        "",
        "- A: Explicitly extend the leaf core a390 outer-training kinship exclusion to all leaf arms, including T and the old grid baseline, and filter the inner layer accordingly. This will change the training set and label-fitting inputs, while preserving the original outer test assignment.",
        "- B: Specify that the leaf G1 kinship condition only constrains the 989 extended candidate lines. Retain the locked leaf core training logic, but the above core above-threshold pairs still exist; seed continues to be excluded per §3.2.",
        "",
        "All four current partitions files carry model_execution_authorized=false; the model must not be started on this basis."
    ]
    with (design / "gate1_scope_review.md").open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    output_hashes = {str(p.relative_to(out)).replace("\\", "/"): sha(p) for p in destinations if p.exists()}
    write_json(design / "partition_hashes.json", {
        "seed": SEED, "protocol_sha256": sha(protocol_path), "script_sha256": sha(__file__),
        "files": output_hashes, "frozen_before_any_model": True,
    })
    gate = {
        "gate": "G1", "status": status,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform()},
        "seed": SEED, "n_outer": N_OUTER, "n_inner": N_INNER,
        "protocol_sha256": sha(protocol_path), "script_sha256": sha(__file__),
        "input_hash_checks": "design/gate1_input_checks.json",
        "function_provenance": "design/frozen_function_extraction.json",
        "reports": reports, "leaf_extension_relatedness_status": "pass",
        "clarification_required": clarification if status == "fail" else None,
        "full_model_run_allowed": False, "models_started": 0,
        "next_action": "User clarifies leaf relatedness scope; do not silently modify locked protocol or label/fitting behavior.",
        "path_portability": {
            "cli": "--data-root PATH --project-root PATH --out-dir NEW_EMPTY_G1_OUTPUT_DIR [--protocol PATH]",
            "input_integrity": "Relocated input paths are matched to original paths in locked protocol and hashes checked.",
            "no_in_place_overwrite": True,
        },
    }
    write_json(out / "gate1_result.json", gate)
    print(json.dumps({
        "gate": "G1", "status": status,
        "leaf_genetic_counts": [x["n_training_rows_above_tau"] for x in leaf_conflict["folds"]],
        "unique_core_ids": leaf_conflict["unique_training_ids_above_tau_count"],
        "core_row_fold_occurrences": leaf_conflict["training_row_fold_occurrences_above_tau"],
        "directed_pair_occurrences": leaf_conflict["directed_train_test_pair_occurrences_above_tau"],
        "unique_unordered_pairs": leaf_conflict["unique_unordered_pairs_above_tau"],
        "result": str(out / "gate1_result.json"),
    }, ensure_ascii=False))
    return 0 if status == "pass" else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=ORIGINAL_DATA)
    parser.add_argument("--project-root", default=ORIGINAL_PROJECT)
    parser.add_argument("--out-dir", default=ORIGINAL_PROJECT + "/reports/step12_20261028/run")
    parser.add_argument("--protocol")
    sys.exit(main(parser.parse_args()))

