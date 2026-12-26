"""Outcome-blind R26 provenance and preparation checkpoint; never fits or correlates.

Run with the R24 maize-ml interpreter. No R24 module is imported: selected
preparation/filter definitions are executed unchanged through AST extraction.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from datetime import datetime, timezone

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out"
R24 = ROOT.parent / "atlas"
MZ = ROOT.parents[2] / "maize_metabolome_prediction"


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def extract(path, names, namespace):
    tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    nodes = [x for x in tree.body if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in names]
    assert {x.name for x in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


def copy_record(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = sha(source)
    if destination.exists():
        assert sha(destination) == expected, f"Existing copy differs: {destination}"
    else:
        shutil.copy2(source, destination)
    actual = sha(destination)
    assert expected == actual
    return dict(source=str(source.resolve()), copy=str(destination.relative_to(ROOT)),
                source_sha256=expected, copy_sha256=actual, identical=True)


def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT / "gates/R26_stop.json").exists(), "Resolve the single stop before resuming"
    assert not (OUT / "step0.json").exists(), "Step 0 already exists; verify/reuse it instead"
    write(OUT / "status.json", dict(status="RUNNING", step="step0", updated_at=now(),
          running="hash verification and outcome-blind preparation", fits=0, correlations=0))
    frozen = read(ROOT / "freeze_record_main.json")
    manifest = read(ROOT / "inputs/input_manifest.json")
    checks = []
    pairs = [(ROOT / "protocol_rice_bio_v1.md", frozen["protocol_sha256"]),
             (ROOT / "inputs/input_manifest.json", frozen["input_manifest_sha256"]),
             (ROOT / "brief_rice_bio.md", frozen["brief_sha256"])]
    pairs += [(ROOT / "inputs" / key, value) for key, value in manifest["outputs"].items()]
    for key, value in manifest["sources"].items():
        decoded = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), key)
        pairs.append((Path(decoded), value))
    for path, expected in pairs:
        actual = sha(path) if path.is_file() else None
        checks.append(dict(path=str(path.resolve()), expected_sha256=expected,
                           actual_sha256=actual, match=actual == expected))
    write(OUT / "audit/input_hash_checks.json", dict(created_at=now(), checks=checks))
    assert all(x["match"] for x in checks), "Locked input mismatch: stop before preparation"

    refs = [
        (ROOT / "protocol_rice_bio_v1.md", "protocol_rice_bio_v1.md"),
        (ROOT / "TASK_20261112-50_rice_bio.md", "TASK_20261112-50_rice_bio.md"),
        (ROOT / "freeze_record_main.json", "freeze_record_main.json"),
        (ROOT / "brief_rice_bio.md", "brief_rice_bio.md"),
        (ROOT / "inputs/input_manifest.json", "input_manifest.json"),
        (R24 / "out/lead_decision_20261110.md", "atlas/lead_decision_20261110.md"),
        (R24 / "out/freeze_record.json", "atlas/freeze_record.json"),
        (R24 / "out/audit/preflight.json", "atlas/preflight.json"),
        (ROOT.parent / "atlas_ext/out/protocol_atlas_ext.md", "atlas_ext/protocol_atlas_ext.md"),
        (ROOT.parent / "atlas_ext/out/protocol_atlas_ext.json", "atlas_ext/protocol_atlas_ext.json"),
        (ROOT.parent / "atlas_ext/out/scripts/atlas_ext_secondary.py", "atlas_ext/atlas_ext_secondary.py"),
        (ROOT.parent / "ag_gt_roles/lead_erratum_AG_inference_20261111.md", "ag/lead_erratum_AG_inference_20261111.md"),
        (ROOT.parent / "ag_gt_roles/lead_decision_AG_open_points_20261111.md", "ag/lead_decision_AG_open_points_20261111.md"),
        (ROOT.parent / "ag_gt_roles/protocol_GT_roles_AG_v1.md", "ag/protocol_GT_roles_AG_v1.md"),
        (MZ / "prepare_rice210.py", "preparation/prepare_rice210.py"),
        (MZ / "reports/step17_20261104/replication/scripts/cv_core.py", "preparation/cv_core.py"),
        (MZ / "reports/step17_20261104/replication/scripts/segment_data.py", "preparation/segment_data.py"),
    ]
    reference_records = [copy_record(src, OUT / "reference" / dest) for src, dest in refs]
    scripts = [copy_record(p, OUT / "scripts_atlas" / p.name) for p in sorted((R24 / "out/scripts").glob("*.py"))]
    previous = read(R24 / "out/freeze_record.json")
    script_checks = []
    for item in scripts:
        key = "out\\scripts\\" + Path(item["source"]).name
        expected = previous["scripts"].get(key)
        script_checks.append(dict(path=item["copy"], expected_atlas_sha256=expected,
                                  actual_sha256=item["copy_sha256"], match=expected == item["copy_sha256"]))
    assert all(x["match"] for x in script_checks), "Locked script mismatch"
    setup = [copy_record(p, OUT / "setup/Rice210" / p.name) for p in sorted((R24 / "out/setup/Rice210").iterdir()) if p.is_file()]
    setup_checks = []
    for item in setup:
        key = "out\\setup\\Rice210\\" + Path(item["source"]).name
        expected = previous["data"].get(key)
        setup_checks.append(dict(path=item["copy"], expected_atlas_sha256=expected,
                                actual_sha256=item["copy_sha256"],
                                match=expected == item["copy_sha256"] if expected else None,
                                note="Post-freeze auxiliary file; copied and hashed, not used in step 0" if expected is None else ""))
    assert all(x["match"] is not False for x in setup_checks), "Locked setup mismatch"
    raw = MZ / "data/raw/rice210/Rice_Metabolites.csv"
    raw_hash = sha(raw)
    freeze = dict(status="LOCAL_FREEZE_VERIFIED_BEFORE_ANY_FIT_OR_CORRELATION", created_at=now(),
                  protocol_sha256=sha(ROOT / "protocol_rice_bio_v1.md"),
                  input_manifest_sha256=sha(ROOT / "inputs/input_manifest.json"),
                  input_hash_checks=checks, references=reference_records, scripts_atlas=scripts,
                  atlas_script_freeze_checks=script_checks, setup_copies=setup, atlas_setup_freeze_checks=setup_checks,
                  raw_metabolites=dict(path=str(raw), sha256=raw_hash),
                  python_executable=sys.executable,
                  python_source="out/reference/atlas/preflight.json: python_executable (R24 freeze has no environment field)",
                  server_prespecification=dict(status="ASSERTED_BY_TASK_NOT_INDEPENDENTLY_VERIFIED", location="~/hg/prereg/",
                                              before_first_fit_required=True),
                  fits_before_freeze=0, correlations_before_freeze=0)
    assert str(Path(sys.executable)).lower() == read(R24 / "out/audit/preflight.json")["python_executable"].lower()
    write(OUT / "freeze_record.json", freeze)

    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits
    limits = threadpool_limits(1)
    md = read(OUT / "setup/Rice210/metadata.json")
    design = read(OUT / "setup/Rice210/design.json")
    X = np.load(OUT / "setup/Rice210/X.npy", mmap_mode="r")
    # Unchanged R24 feature_state delegates array filtering to unchanged R17 feature_fit.
    core = dict(np=np, LOG1P_01=float(np.log1p(.1)))
    extract(OUT / "reference/preparation/cv_core.py", {"feature_fit"}, core)
    import types
    ns = dict(np=np, rc=types.SimpleNamespace(feature_fit=core["feature_fit"]))
    extract(OUT / "scripts_atlas/atlas_biology.py", {"feature_state"}, ns)
    state = ns["feature_state"](X, md["x_kind"])
    expressed = np.flatnonzero(state["keep"])
    np.save(OUT / "setup/expressed_pool.npy", expressed)
    tier1 = read(ROOT / "inputs/pathway_sets_tier1_colidx.json")
    states = []
    for fold in design["partitions"]["random"]:
        training = [a for a, b in fold["inner"]] + [fold["train"]]
        states.extend(ns["feature_state"](X[np.asarray(a)], md["x_kind"])["keep"] for a in training)
    eligible_original, eligible_actual = [], []
    eligible_rows = []
    for target, cols in tier1.items():
        cols = np.asarray(cols, dtype=int)
        actual = cols[state["keep"][cols]]
        old_count = min(int(s[cols].sum()) for s in states)
        actual_count = min(int(s[actual].sum()) for s in states)
        if old_count >= 10:
            eligible_original.append(target)
        if actual_count >= 10:
            eligible_actual.append(target)
        eligible_rows.append(dict(target=target, source_probes=len(cols), expressed_probes=len(actual),
                                  minimum_training_probes_before_E=old_count, minimum_training_probes_after_E=actual_count,
                                  eligible_before_E=old_count >= 10, eligible_after_E=actual_count >= 10))
    write(OUT / "setup/jh3_feature_eligibility_counts.json", dict(training_feature_sets=len(states), targets=eligible_rows))
    # GS2 does not use E. Check only undefined-input counts; never compute a correlation.
    pm = pd.read_csv(ROOT / "inputs/probe_gene_map.csv", dtype=str).fillna("")
    coord = pm[pm.rap.ne("") & pm.chr.ne("")].drop_duplicates(["probe", "rap"])
    pidx = {p: i for i, p in enumerate(md["gene_names"])}
    gs2_cols = sorted({pidx[p] for p in coord.probe})
    gs2_x = np.asarray(X[:, gs2_cols], dtype=float)
    undefined_x = (~np.isfinite(gs2_x).all(0)) | (np.std(gs2_x, axis=0) == 0)

    prep = dict(pd=pd, Path=Path)
    extract(OUT / "reference/preparation/prepare_rice210.py", {"read_matrix"}, prep)
    frame = prep["read_matrix"](raw)
    assert set(frame.columns) == set(md["ids"])
    frame = frame.loc[:, md["ids"]]
    leaf = frame.loc[md["compounds"]].to_numpy(dtype=np.float64).T
    assert np.array_equal(leaf, np.load(OUT / "setup/Rice210/Y.npy"), equal_nan=True), "Raw leaf reconstruction differs"
    seed_names = [name for name in frame.index if name.endswith("-S")]
    seed = frame.loc[seed_names].to_numpy(dtype=np.float64).T
    exclusions = dict(re=re)
    extract(OUT / "scripts_atlas/atlas_prepare_data.py", {"excluded"}, exclusions)
    records, keep = [], []
    for j, name in enumerate(seed_names):
        missing = 1 - np.isfinite(seed[:, j]).mean()
        variance = np.nanvar(seed[:, j])
        reason = exclusions["excluded"](name)
        if missing > .2 + 1e-12:
            reason = reason or "missing_above_limit"
        if not variance > 0:
            reason = reason or "zero_or_undefined_variance"
        if not reason:
            keep.append(j)
        records.append(dict(feature_id=name, source_column=j, eligible=not bool(reason), exclusion_reason=reason))
    seed_dir = OUT / "setup/Rice210_seed"
    seed_dir.mkdir(exist_ok=True)
    np.save(seed_dir / "Y.npy", seed[:, keep])
    pd.DataFrame(records).to_csv(seed_dir / "eligibility_counts.csv", index=False)
    write(seed_dir / "metadata.json", dict(n=len(md["ids"]), ids=md["ids"],
          compounds=[seed_names[j] for j in keep], targets=[f"S{j+1:05d}" for j in keep],
          source_columns=keep, has_T=True, gene_names=md["gene_names"], x_kind=md["x_kind"],
          X_reference="../Rice210/X.npy", K_reference="../Rice210/K.npy", design_reference="../Rice210/design.json",
          preparation="Untransformed author-supplied log2 values; transpose/reorder to R24 IDs; exact R24 exclusions, missing<=20%, variance>0; no label imputation"))
    paired = set(x[:-2] for x in md["compounds"]) & set(seed_names[j][:-2] for j in keep)
    fc = pd.read_csv(ROOT / "inputs/compound_function_classes.csv").fillna("")
    summary = dict(status="PASS", completed_at=now(), counts_only=True, fits=0, correlations=0,
          frozen_hash_checks=len(checks), frozen_hash_checks_passed=sum(x["match"] for x in checks),
          atlas_scripts_copied=len(scripts), atlas_scripts_unchanged=True, atlas_setup_files_copied=len(setup),
          leaf_lines=X.shape[0], leaf_targets=leaf.shape[1], array_probes=X.shape[1],
          expressed_pool_count=len(expressed), training_feature_sets=len(states),
          tier1_targets_with_probes=sum(bool(x) for x in tier1.values()),
          jh3_eligible_before_E=len(eligible_original), jh3_eligible_after_E=len(eligible_actual),
          jh3_eligibility_changed_targets=sorted(set(eligible_original) ^ set(eligible_actual)),
          gs2_coordinate_genes=int(coord.rap.nunique()), gs2_coordinate_probes=len(gs2_cols),
          gs2_duplicate_probe_gene_rows_removed=int(len(pm[pm.rap.ne("") & pm.chr.ne("")]) - len(coord)),
          gs2_undefined_probe_input_count=int(undefined_x.sum()),
          gs2_nonfinite_leaf_entries=int((~np.isfinite(leaf)).sum()),
          gs2_zero_variance_leaf_targets=int((np.std(leaf, axis=0) == 0).sum()),
          gs2_class_target_counts={str(k): int(v) for k, v in fc[fc.function_class.ne("")].function_class.value_counts().items()},
          seed_source_targets=len(seed_names), seed_eligible_targets=len(keep), seed_excluded_targets=len(seed_names)-len(keep),
          paired_leaf_seed_peak_count=len(paired), raw_leaf_reconstruction_matches_atlas=True,
          derived_sha256={str(p.relative_to(ROOT)): sha(p) for p in [OUT / "setup/expressed_pool.npy", seed_dir / "Y.npy", seed_dir / "metadata.json", seed_dir / "eligibility_counts.csv"]},
          runtime=dict(python=sys.executable, numpy=np.__version__, pandas=pd.__version__, worker_processes=1, blas_threads=1,
                       total_memory_limit_gb=16, actual_matrices_under_1gb=True),
          next_step="Consolidated primary-definition review, then smoke S only after all required errata")
    write(OUT / "step0.json", summary)
    write(OUT / "status.json", dict(status="STEP0_COMPLETE_PRIMARY_REVIEW", updated_at=now(),
          done=["all locked hashes verified", "references/scripts/setup copied and hashed", "seed Y prepared", "expressed pool and eligibility counts"],
          running=None, fits_completed=0, correlations_completed=0, jh3_runtime_projection=None,
          projection_reason="No J-H3 fits permitted before smoke design resolution", next_step=summary["next_step"]))
    print(json.dumps({k: summary[k] for k in ["status", "frozen_hash_checks", "expressed_pool_count", "jh3_eligible_after_E", "gs2_undefined_probe_input_count", "seed_eligible_targets", "paired_leaf_seed_peak_count"]}))


if __name__ == "__main__":
    main()
