"""step12 G11 and G12 backends using fixed scientific functions.

No evaluation labels are accepted. The caller supplies fold-fitted K_train and
K_eval and explicit sample IDs. All feature/parameter selection stays upstream.
G11 alpha batches reuse fixed fe_grid; G12 reuses fixed ridge_multi.
"""
from __future__ import annotations
import ast
import copy
import hashlib
import json
from pathlib import Path
import time
import types
import numpy as np
from threadpoolctl import threadpool_limits

G11_THRESHOLDS = (1e-4, 1e-5, 4.155e-6, 1e-7)
G11_TOP = (1, 3, 5, 10)
G11_WINDOWS = (500000, 1000000, 2000000)
G12_THRESHOLDS = (1e-4, 1e-5, 1e-6)
G12_WINDOWS = (50000, 250000, 1000000)
G12_WEIGHTS = tuple(float(x) / 20 for x in range(21))
G12_TARGETS = ("log2(Oleic/Linoleic)", "Linoleic acid")
_R7_FROZEN_SHA = "cbe8dc832c4a45114c041ef150c7f80a6de3982b1c785a252643a906a9d8a0be"


class SpecialCandidateUnavailable(ValueError):
    """An otherwise legal candidate has no usable markers or no label variation."""


def _hash_array(array):
    value = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(json.dumps(value.shape).encode())
    h.update(memoryview(value).cast("B"))
    return h.hexdigest()


def _hash_ids(ids):
    return hashlib.sha256(("\n".join(str(x) for x in ids) + "\n").encode("utf-8")).hexdigest()


def _scope(train_ids, n, *, eval_ids=None, n_eval=None, outer_test_ids=(), validation_ids=()):
    train = np.asarray(train_ids, dtype=str)
    if train.ndim != 1 or len(train) != n or len(set(train)) != n:
        raise ValueError("Training IDs must be unique and align with G/y/K rows")
    forbidden = set(str(x) for x in outer_test_ids) | set(str(x) for x in validation_ids)
    if set(train) & forbidden:
        raise AssertionError("Training/GWAS rows overlap outer test or inner validation rows")
    if eval_ids is not None:
        evaluation = np.asarray(eval_ids, dtype=str)
        if evaluation.ndim != 1 or len(evaluation) != n_eval or len(set(evaluation)) != n_eval:
            raise ValueError("Evaluation IDs must be unique and align with cross-kernel rows")
        if set(train) & set(evaluation):
            raise AssertionError("Fitting and evaluation IDs overlap")
    return train


def _expose_literal(rt, name, path, function_name, literal, global_name):
    """Change exactly one fixed literal into an explicit runtime parameter."""
    path = rt.observe(path)
    source = path.read_text(encoding="utf-8-sig")
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == function_name)
    original = ast.dump(function, include_attributes=False)
    class Expose(ast.NodeTransformer):
        count = 0
        def visit_Constant(self, node):
            if type(node.value) is type(literal) and node.value == literal:
                self.count += 1
                return ast.copy_location(ast.Name(id=global_name, ctx=ast.Load()), node)
            return node
    modifier = Expose()
    adapted = modifier.visit(copy.deepcopy(function))
    if modifier.count != 1:
        raise RuntimeError(f"Expected one fixed {literal!r} literal in {function_name}, found {modifier.count}")
    ast.fix_missing_locations(adapted)
    code = compile(ast.Module(body=[adapted], type_ignores=[]), str(path), "exec")
    rt.sources[name] = dict(
        path=str(path), sha256=rt.inputs[str(path)]["sha256"],
        definitions=[function_name], original_function_ast_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_function_ast_sha256=hashlib.sha256(ast.dump(adapted, include_attributes=False).encode()).hexdigest(),
        method="one fixed Constant AST node exposed as a named parameter; all other AST nodes unchanged",
        changes=[dict(original_literal=literal, injected_global=global_name, count=1)])
    def instantiate(value):
        namespace = dict(np=np)
        namespace[global_name] = value
        exec(code, namespace)
        return namespace[function_name]
    return instantiate


def _frozen(rt):
    cached = getattr(rt, "_step12_special_frozen", None)
    if cached is not None:
        return cached
    p, d = rt.project, rt.data
    r7_path = d / "meta/step7/step7_common.py"
    observed = rt.observe(r7_path)
    if rt.inputs[str(observed)]["sha256"] != _R7_FROZEN_SHA:
        raise RuntimeError("step7 GWAS engine differs from its step11 fixed SHA256")
    core = rt.extract("tuning_special_center", p / "kernel_ridge_core.py",
                      ["CenterScale", "center_trace"])
    km = rt.extract("tuning_special_kernel_models", p / "reports/step8_20261023/kernel/scripts/kernel_models.py",
                    ["ridge_multi", "g_kernels"], dict(cc=core, H_GRID=[]))
    fe_path = p / "reports/step11_20261025/kernel_loci/scripts/fe_models.py"
    fe = rt.extract("tuning_special_fe", fe_path, ["fe_grid", "row_hash", "clump"])
    gwas = rt.extract("tuning_special_gwas", r7_path, ["lmm_null", "gls_scan"])
    geno_path = d / "meta/step4/final_models_step4.py"
    geno = rt.extract("tuning_special_geno", geno_path, ["geno_standardiser", "geno_cross"])
    clump_for_window = _expose_literal(rt, "tuning_special_clump_window", fe_path,
                                       "clump", 2000000, "_R12_WINDOW_BP")
    standardiser_for_maf = _expose_literal(rt, "tuning_special_geno_maf", geno_path,
                                          "geno_standardiser", 0.05, "_R12_MAF")
    cached = types.SimpleNamespace(core=core, km=km, fe=fe, gwas=gwas, geno=geno,
                                   clump_for_window=clump_for_window,
                                   standardiser_for_maf=standardiser_for_maf)
    rt._step12_special_frozen = cached
    return cached


def _train_inputs(G_train, y_train, K_train, chrom=None, pos=None):
    G = np.asarray(G_train)
    y = np.asarray(y_train, dtype=np.float64)
    K = np.asarray(K_train, dtype=np.float64)
    if G.ndim != 2 or y.ndim != 1 or len(y) != len(G) or K.shape != (len(y), len(y)):
        raise ValueError("Training G/y/K shape mismatch")
    if G.shape[1] == 0 or np.isinf(G).any() or np.isinf(y).any() or not np.isfinite(K).all():
        raise ValueError("Invalid genotype, label or training-kernel values")
    if np.any(np.isfinite(G) & ((G < 0) | (G > 2))):
        raise ValueError("G must be raw diploid dosage 0/1/2 with NaN, not standardized features")
    if not np.allclose(K, K.T, rtol=0, atol=1e-7):
        raise ValueError("Training kernel is not symmetric")
    if chrom is not None:
        chrom, pos = np.asarray(chrom), np.asarray(pos)
        if chrom.shape != (G.shape[1],) or pos.shape != (G.shape[1],):
            raise ValueError("Chromosome/position vectors must align with genotype columns")
    return G, y, K


def _scan_identity(G, y, K, chrom, pos, ids, maf):
    finite = np.isfinite(y)
    effective = np.flatnonzero(finite)
    if len(effective) < 3 or np.std(y[finite]) < 1e-14:
        raise SpecialCandidateUnavailable("GWAS requires at least three finite variable training labels")
    raw = np.asarray(G[finite], dtype=np.float32)
    yy = np.asarray(y[finite], dtype=np.float64)
    subK = K[np.ix_(finite, finite)]
    identity = {
        "ordered_design_ids_sha256": _hash_ids(ids), "ordered_effective_ids_sha256": _hash_ids(ids[finite]),
        "effective_genotypes_sha256": _hash_array(raw), "y_sha256": _hash_array(yy),
        "training_kernel_sha256": _hash_array(subK), "chrom_sha256": _hash_array(np.asarray(chrom)),
        "pos_sha256": _hash_array(np.asarray(pos)), "maf": float(maf),
        "n_design": len(y), "n_effective": len(yy), "n_markers": G.shape[1],
        "frozen_gwas_source_sha256": _R7_FROZEN_SHA,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return key, identity, effective, raw, yy, subK


def gwas_scan(rt, G_train, y_train, K_train, chrom, pos, *, train_ids,
              outer_test_ids=(), validation_ids=(), maf=.05, cache=None):
    """Fixed REML/P3D scan on finite TRAIN labels; optional in-memory content cache."""
    if maf not in (.01, .05):
        raise ValueError("MAF must be 0.01 or 0.05")
    G, y, K = _train_inputs(G_train, y_train, K_train, chrom, pos)
    ids = _scope(train_ids, len(y), outer_test_ids=outer_test_ids, validation_ids=validation_ids)
    frozen = _frozen(rt)
    key, identity, rows, raw, yy, subK = _scan_identity(G, y, K, chrom, pos, ids, maf)
    if cache is not None and key in cache:
        result = cache[key]
        _validate_scan_payload(result)
        return result
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        frequency = np.nanmean(raw, axis=0) / 2.
        keep = np.flatnonzero(np.minimum(frequency, 1. - frequency) >= maf)
        if len(keep) == 0:
            raise SpecialCandidateUnavailable("No training-MAF-eligible GWAS markers")
        X = np.ones((len(yy), 1))
        null = frozen.gwas.lmm_null(yy, subK, X)
        if not null["mask"].all() or null["n"] != len(rows):
            raise AssertionError("Fixed GWAS null changed the effective training rows")
        partial = frozen.gwas.gls_scan(yy, raw[:, keep], subK, X, null=null)
    scan = {name: np.full(G.shape[1], np.nan) for name in partial}
    for name, values in partial.items():
        scan[name][keep] = values
        scan[name].flags.writeable = False
    payload_hashes = {name: _hash_array(value) for name, value in scan.items()}
    result = {
        "scan": scan, "effective_rows": rows, "identity": identity, "signature": key,
        "metadata": {"fit_scope": "finite labels in supplied training rows only",
                     "gwas_row_ids": ids[rows].tolist(), "gwas_rows_sha256": frozen.fe.row_hash(rows, ids),
                     "design_row_ids": ids.tolist(), "n_maf_pass": len(keep),
                     "n_tested": int(np.isfinite(scan["p"]).sum()), "h2": float(null["h2"]),
                     "maf_scope": "finite-label training rows; fixed run_fe discover convention",
                     "call_rate_filter": "not added to fixed GWAS scan",
                     "scan_array_sha256": payload_hashes, "seconds": time.perf_counter() - start,
                     "n_jobs": 1, "evaluation_labels_received": False},
    }
    if cache is not None:
        cache[key] = result
    return result


def _validate_scan_payload(result):
    for name, expected in result["metadata"]["scan_array_sha256"].items():
        if _hash_array(result["scan"][name]) != expected:
            raise AssertionError("Cached GWAS scan arrays were modified")


def _alphas(alpha, alphas):
    if (alpha is None) == (alphas is None):
        raise ValueError("Supply exactly one of alpha or alphas")
    values = np.atleast_1d(np.asarray([alpha] if alphas is None else alphas, dtype=float))
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or np.any(values < 1e-15):
        raise ValueError("Alpha fractions must be finite and >=1e-15")
    return values, alphas is None


def _eval_inputs(G, V, K, C, train_ids, eval_ids, outer_test_ids):
    V, C = np.asarray(V), np.asarray(C, float)
    if V.ndim != 2 or V.shape[1] != G.shape[1] or C.shape != (len(V), len(G)):
        raise ValueError("Evaluation G or cross-kernel dimensions do not align")
    if np.isinf(V).any() or not np.isfinite(C).all():
        raise ValueError("Invalid evaluation genotype/cross-kernel values")
    if np.any(np.isfinite(V) & ((V < 0) | (V > 2))):
        raise ValueError("Evaluation G must be raw dosages")
    ids = _scope(train_ids, len(G), eval_ids=eval_ids, n_eval=len(V), outer_test_ids=outer_test_ids)
    return V, C, ids


def _prediction_result(predictions, values, single, metadata):
    if not np.isfinite(predictions).all():
        raise FloatingPointError("Special-family predictions are not finite")
    result = {"predictions": np.asarray(predictions, dtype=float),
              "alphas": values, "metadata": metadata, "edge_unresolved": False,
              "best_iteration": None}
    if single:
        result["prediction"] = result["predictions"][0]
    return result


def fit_g11(rt, G_train, y_train, G_eval, K_train, K_eval, chrom, pos, *,
            train_ids, eval_ids, outer_test_ids=(), alpha=None, alphas=None,
            threshold=4.155e-6, top=5, window_bp=2000000, maf=.05,
            scan=None, cache=None):
    """Fixed GBLUP plus train-discovered unpenalized SNP effects.

    Windows expose only clump's hard-coded 2 Mb proximity constant. The fixed
    additional same-chromosome LD screen within 10 Mb and r^2>=0.1 is preserved.
    K_train/K_eval must have been built using the same training-fold feature fit.
    """
    if threshold not in G11_THRESHOLDS or top not in G11_TOP or window_bp not in G11_WINDOWS or maf not in (.01, .05):
        raise ValueError("G11 threshold/top/window is outside the fixed grid")
    values, single = _alphas(alpha, alphas)
    G, y, K = _train_inputs(G_train, y_train, K_train, chrom, pos)
    V, C, ids = _eval_inputs(G, G_eval, K, K_eval, train_ids, eval_ids, outer_test_ids)
    frozen = _frozen(rt)
    if scan is None:
        scan = gwas_scan(rt, G, y, K, chrom, pos, train_ids=ids,
                         outer_test_ids=outer_test_ids, validation_ids=eval_ids, maf=maf, cache=cache)
    else:
        key = _scan_identity(G, y, K, chrom, pos, ids, maf)[0]
        if key != scan["signature"]:
            raise AssertionError("GWAS scan belongs to different training rows, labels, genotypes, MAF or kernel")
        _validate_scan_payload(scan)
    leads = frozen.clump_for_window(int(window_bp))(
        scan["scan"], G, scan["effective_rows"], np.asarray(chrom), np.asarray(pos), threshold, top=top, ld=True)
    n, ne = len(G), len(V)
    # fe_grid reads only train/train and evaluation/train through first g_kernels
    # yield; unused evaluation/evaluation entries never enter fitting.
    combined_K = np.zeros((n + ne, n + ne), dtype=float)
    combined_K[:n, :n], combined_K[n:, :n], combined_K[:n, n:] = K, C, C.T
    small_G = np.concatenate([G[:, leads], V[:, leads]], axis=0)
    with threadpool_limits(limits=1):
        predictions = frozen.fe.fe_grid(
            frozen.km, combined_K, np.arange(n), np.arange(n, n + ne), y, small_G,
            list(range(len(leads))), values)
    metadata = {
        "family": "G11", "threshold": threshold, "top": top, "window_bp": window_bp, "maf": maf,
        "selected_marker_indices": leads,
        "selected_markers": [{"index": i, "chrom": int(chrom[i]), "pos": int(pos[i]), "p": float(scan["scan"]["p"][i])} for i in leads],
        "gwas_signature": scan["signature"], "gwas": scan["metadata"],
        "fit_row_ids": ids.tolist(), "evaluation_row_ids": list(map(str, eval_ids)),
        "lead_discovery_and_LD_rows": scan["metadata"]["gwas_row_ids"],
        "ld_rule_retained": "same chromosome, within 10 Mb, reject r^2>=0.1; effective training rows only",
        "adaptation": "Only clump's hard-coded 2 Mb proximity constant is exposed as window_bp",
        "covariance_alpha": "n_design_training*alpha, fixed fe_grid convention",
        "evaluation_labels_received": False, "n_jobs": 1,
    }
    return _prediction_result(predictions, values, single, metadata)


def amp_sets(rt, chrom, pos, target, *, threshold, window_bp):
    """Threshold fixed independent AMP leads and map their coordinate windows.

    Returns full 90,256-grid marker_indices. Callers applying SNP-density
    subsetting must map/intersect these indices explicitly before fit_amp.
    """
    if target not in G12_TARGETS or threshold not in G12_THRESHOLDS or window_bp not in G12_WINDOWS:
        raise ValueError("G12 target/threshold/window is outside the fixed grid")
    chrom, pos = np.asarray(chrom), np.asarray(pos)
    archive_path = rt.observe(rt.data / "geno/cubic_grid20kb.npz")
    with np.load(archive_path, allow_pickle=False) as archive:
        cp = archive["chrom_pos"]
    if chrom.shape != (90256,) or not np.array_equal(chrom, cp[:, 0]) or not np.array_equal(pos, cp[:, 1]):
        raise ValueError("AMP windows require the complete fixed CUBIC 90,256-marker coordinate order")
    base = rt.project / "reports/step11_20261025/kernel_loci"
    leads = rt.read_csv(base / "amp_gwas_leads.csv")
    saved = rt.read_json(base / "amp_snp_sets.json")
    rt.observe(base / "amp_trait_mapping.json")
    rt.observe(base / "scripts/run_amp.py")
    lead = leads[leads["target"] == target].sort_values(["p", "lead_rank"])
    if lead.empty:
        raise SpecialCandidateUnavailable("No fixed AMP leads for target")
    # Original file contains ten greedily 2-Mb-clumped leads. Both supported
    # traits have a terminal p above 1e-4, so this prefix covers every requested
    # threshold-qualified clumped lead without requiring the full AMP scan.
    if float(lead["p"].max()) < float(threshold):
        raise SpecialCandidateUnavailable("Saved AMP lead prefix is truncated below requested threshold")
    reconstruct = set()
    for row in lead.itertuples():
        reconstruct.update(np.flatnonzero((chrom == row.chrom) & (np.abs(pos.astype(np.int64) - int(row.pos)) <= 250000)).tolist())
    frozen_set = set(saved["targets"][target]["marker_indices"])
    if reconstruct != frozen_set:
        raise AssertionError("Supplied coordinates do not reconstruct fixed AMP +/-250kb marker set")
    chosen = lead[np.isfinite(lead["p"]) & (lead["p"] < threshold)]
    selected = set()
    for row in chosen.itertuples():
        selected.update(np.flatnonzero((chrom == row.chrom) & (np.abs(pos.astype(np.int64) - int(row.pos)) <= window_bp)).tolist())
    indices = np.asarray(sorted(selected), dtype=int)
    return {
        "marker_indices": indices,
        "metadata": {
            "target": target, "threshold": threshold, "window_bp": window_bp,
            "n_selected_leads": len(chosen), "n_markers": len(indices),
            "selected_leads": chosen.to_dict(orient="records"),
            "discovery": "fixed external AMP-only 2-Mb-clumped lead list; no CUBIC labels",
            "saved_prefix_covers_threshold": True,
            "frozen_250kb_set_reconstruction_passed": True,
            "coordinate_system": saved["targets"][target]["chromosome_positions"],
            "marker_indices_space": "complete fixed CUBIC 90256 marker order",
            "source_sha256": rt.inputs[str((base / "amp_gwas_leads.csv").resolve())]["sha256"],
        },
    }


def fit_amp(rt, G_train, y_train, G_eval, K_train, K_eval, marker_indices, *,
            weight, alpha=None, alphas=None, maf=.05, train_ids, eval_ids,
            outer_test_ids=()):
    """Train-only AMP-set kernel mixed with supplied base G kernel, fixed ridge."""
    if not any(abs(float(weight) - w) < 1e-12 for w in G12_WEIGHTS):
        raise ValueError("G12 weight must be one of 0, 0.05, ..., 1")
    if maf not in (.01, .05):
        raise ValueError("G12 training MAF must be 0.01 or 0.05")
    values, single = _alphas(alpha, alphas)
    G, y, K = _train_inputs(G_train, y_train, K_train)
    V, C, ids = _eval_inputs(G, G_eval, K, K_eval, train_ids, eval_ids, outer_test_ids)
    if np.isfinite(y).sum() < 2:
        raise SpecialCandidateUnavailable("Kernel fitting requires two finite training labels")
    markers = np.asarray(marker_indices)
    if markers.ndim != 1 or not np.issubdtype(markers.dtype, np.integer):
        raise ValueError("marker_indices must be an integer vector in supplied G column space")
    if len(set(markers.tolist())) != len(markers) or np.any(markers < 0) or np.any(markers >= G.shape[1]):
        raise ValueError("Duplicate or out-of-range AMP marker indices")
    frozen = _frozen(rt)
    metadata = {
        "family": "G12", "weight": float(weight), "maf": maf, "requested_marker_count": len(markers),
        "fit_row_ids": ids.tolist(), "evaluation_row_ids": list(map(str, eval_ids)),
        "genotype_fit_scope": "all supplied training rows; no evaluation rows",
        "evaluation_labels_received": False, "n_jobs": 1,
    }
    with threadpool_limits(limits=1):
        if weight == 0:
            Kmix, Cmix = K, C
            metadata.update(n_markers_retained=0, zero_weight_baseline=True)
        else:
            if len(markers) == 0:
                raise SpecialCandidateUnavailable("Positive AMP weight with an empty externally selected marker set")
            subset = np.asarray(G[:, markers], dtype=float)
            frequency = np.nanmean(subset, axis=0) / 2.
            usable = (np.isfinite(subset).mean(axis=0) >= .9) & (np.minimum(frequency, 1 - frequency) >= maf)
            if not usable.any():
                raise SpecialCandidateUnavailable("No AMP-set markers pass training-only call rate and MAF")
            parameters, Z, KS = frozen.standardiser_for_maf(float(maf))(subset)
            if not np.isfinite(KS).all() or not np.isfinite(parameters["gower"]) or parameters["gower"] <= 0:
                raise SpecialCandidateUnavailable("AMP-set training kernel is degenerate")
            CS, _ = frozen.geno.geno_cross(parameters, Z, V[:, markers])
            Kmix = (1. - weight) * K + weight * KS
            Cmix = (1. - weight) * C + weight * CS
            metadata.update(n_markers_retained=int(parameters["m"]), zero_weight_baseline=False,
                            retained_marker_indices=markers[parameters["keep"]].tolist(),
                            gower_train=float(parameters["gower"]),
                            adaptation="Fixed geno_standardiser MAF constant exposed; standardization/Gower fit only on training rows")
        kt, ce, _ = frozen.core.center_trace(Kmix, Cmix)
        predictions = frozen.km.ridge_multi(kt, ce, y[:, None], values)[:, :, 0]
    return _prediction_result(predictions, values, single, metadata)


def grid_spec():
    """Parameter grids; alpha tuning/edge extensions are shared with G1 upstream."""
    return {
        "G11": {"threshold": G11_THRESHOLDS, "top": G11_TOP, "window_bp": G11_WINDOWS,
                "n_locus_configurations": 48},
        "G12": {"threshold": G12_THRESHOLDS, "window_bp": G12_WINDOWS,
                "weight": G12_WEIGHTS, "targets": G12_TARGETS,
                "n_set_weight_configurations": 189},
        "G5": {"model": ("BayesB", "BayesC"), "R2": (.25, .5),
               "nIter": 20000, "burnIn": 5000, "thin": 5, "marker_stride": 2,
               "diagnostics": "residual varE abs(Geweke z)<2 and ESS>200",
               "runtime_requirements": "R >=4.3, BGLR, coda"},
    }


def synthetic_self_test(rt):
    """No biological labels or primary contrasts. Check source reuse and scope."""
    rng = np.random.default_rng(20261028)
    n, nv, m = 40, 9, 14
    G = rng.binomial(2, .4, (n, m)).astype(np.float32)
    V = rng.binomial(2, .4, (nv, m)).astype(np.float32)
    ids = np.asarray([f"synthetic_train_{i}" for i in range(n)])
    eids = np.asarray([f"synthetic_eval_{i}" for i in range(nv)])
    chrom = np.repeat([1, 2], m // 2)
    pos = np.tile(np.arange(m // 2) * 3000000 + 100000, 2)
    frozen = _frozen(rt)
    params, Z, K = frozen.geno.geno_standardiser(G)
    C, _ = frozen.geno.geno_cross(params, Z, V)
    y = 2. * G[:, 0] + rng.normal(scale=.3, size=n)
    cache = {}
    scan = gwas_scan(rt, G, y, K, chrom, pos, train_ids=ids, validation_ids=eids, cache=cache)
    assert gwas_scan(rt, G, y, K, chrom, pos, train_ids=ids, cache=cache) is scan
    adapted = frozen.clump_for_window(2000000)(scan["scan"], G, scan["effective_rows"], chrom, pos, 1e-4, top=5)
    original = frozen.fe.clump(scan["scan"], G, scan["effective_rows"], chrom, pos, 1e-4, top=5)
    assert adapted == original
    fit = fit_g11(rt, G, y, V, K, C, chrom, pos, train_ids=ids, eval_ids=eids,
                  alphas=[.01, .1], scan=scan, threshold=1e-4)
    assert fit["predictions"].shape == (2, nv)
    base_k, base_c, _ = frozen.core.center_trace(K, C)
    expected = frozen.km.ridge_multi(base_k, base_c, y[:, None], [.01])[:, :, 0]
    no_amp = fit_amp(rt, G, y, V, K, C, np.asarray([], int), weight=0,
                      alpha=.01, train_ids=ids, eval_ids=eids)
    assert np.max(np.abs(no_amp["prediction"] - expected[0])) < 1e-12
    yes_amp = fit_amp(rt, G, y, V, K, C, np.arange(5), weight=.5,
                       alphas=[.01, .1], maf=.01, train_ids=ids, eval_ids=eids)
    assert yes_amp["predictions"].shape == (2, nv)
    q, z, k = frozen.standardiser_for_maf(.05)(G)
    assert np.array_equal(q["keep"], params["keep"]) and np.max(np.abs(k - K)) == 0
    rejected = []
    for name, action in [
        ("scope_overlap", lambda: gwas_scan(rt, G, y, K, chrom, pos, train_ids=ids, outer_test_ids=[ids[0]])),
        ("scan_wrong_labels", lambda: fit_g11(rt, G, y + 1, V, K, C, chrom, pos, train_ids=ids, eval_ids=eids, alpha=.01, scan=scan)),
        ("fit_eval_overlap", lambda: fit_amp(rt, G, y, V, K, C, np.arange(5), weight=.5, alpha=.01, train_ids=ids, eval_ids=ids[:nv])),
    ]:
        try:
            action()
        except AssertionError:
            rejected.append(name)
        else:
            raise AssertionError("Expected leakage rejection: " + name)
    return {"status": "pass", "synthetic_only": True, "G11_predictions_shape": list(fit["predictions"].shape),
            "G12_predictions_shape": list(yes_amp["predictions"].shape),
            "G12_zero_weight_max_abs_difference": float(np.max(np.abs(no_amp["prediction"] - expected[0]))),
            "clump_2Mb_exact_original_equivalence": True, "MAF05_exact_original_equivalence": True,
            "rejected_invalid_scopes": rejected, "actual_main_tests_run": 0}


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _bglr_archive_root(dest, input_archive=None):
    """Locate the explicit archive, or the verified driver cache/bglr_units root."""
    dest = Path(dest).resolve()
    if input_archive is None:
        unit_roots = [parent for parent in dest.parents if parent.name == 'bglr_units']
        if not unit_roots:
            raise ValueError('G5 work_dir outside bglr_units requires explicit input_archive')
        unit_root = unit_roots[0].resolve()
        if not dest.is_relative_to(unit_root):
            raise AssertionError('G5 work_dir is outside resolved bglr_units')
        root = unit_root.parent / 'bglr_input_archive'
    else:
        root = Path(input_archive).resolve()
    if root == dest or root.is_relative_to(dest):
        raise ValueError('G5 shared input archive must be outside the per-fit work directory')
    return root


def _verify_gzip_input(path, expected_sha256, expected_bytes):
    """Verify the gzip CRC/trailer plus streamed uncompressed SHA256 and size."""
    import gzip
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise AssertionError('G5 archive must be a regular, nonsymlink file')
    digest, count = hashlib.sha256(), 0
    with gzip.open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            count += len(block)
            if count > expected_bytes:
                raise AssertionError('G5 gzip uncompressed size exceeds input size')
            digest.update(block)
    actual = digest.hexdigest()
    if count != expected_bytes or actual != expected_sha256:
        raise AssertionError('G5 gzip does not reproduce the exact original input')
    return dict(verified_decompressed_sha256=actual, verified_decompressed_bytes=count,
                compressed_sha256=_file_sha256(path), compressed_bytes=path.stat().st_size)


def _archive_one_bglr_input(source, archive_root, digest, byte_count):
    """Content-addressed, locked publication; existing archives are never replaced."""
    import gzip
    import os
    import shutil
    import uuid
    root = Path(archive_root).resolve()
    target = root/digest[:2]/(digest+'.f64.gz')
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = target.with_suffix(target.suffix+'.lock')
    token, owned = uuid.uuid4().hex, False
    deadline = time.monotonic()+600
    temporary = target.with_name(target.name+'.'+token+'.tmp')
    try:
        while not target.exists():
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, 'w', encoding='ascii') as handle:
                    handle.write(token)
                owned = True
                break
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('G5 input archive publication lock timed out: '+str(lock))
                time.sleep(.1)
        created = False
        if owned and not target.exists():
            with temporary.open('xb') as raw:
                # Empty filename and mtime=0 make the gzip bytes independent of
                # per-fit paths/times. Only compression changes, never matrix math.
                with gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=3, mtime=0) as compressed:
                    with Path(source).open('rb') as original:
                        shutil.copyfileobj(original, compressed, length=4 * 1024 * 1024)
                raw.flush()
                os.fsync(raw.fileno())
            _verify_gzip_input(temporary, digest, byte_count)
            # The temporary file is on the same volume. A hard link publishes
            # atomically and fails if a concurrent archive already exists.
            try:
                os.link(temporary, target)
                created = True
            except FileExistsError:
                pass
        checked = _verify_gzip_input(target, digest, byte_count)
        return dict(archive_path=str(target), archive_created=created, **checked)
    finally:
        if temporary.is_file():
            temporary.unlink()
        if owned and lock.is_file() and lock.read_text(encoding='ascii') == token:
            lock.unlink()


def _archive_bglr_inputs(dest, paths, manifest, archive_root):
    """Called only after successful R output validation; retain all failed inputs.

    Both archived matrices must verify before either original is removed. A
    durable receipt is written first, so even interrupted cleanup is auditable.
    Labels, manifests, diagnostics, chain files and model outputs remain intact.
    """
    import os
    from datetime import datetime, timezone
    dest, root = Path(dest).resolve(), Path(archive_root).resolve()
    expected_names = dict(train='X_train.f64', evaluation='X_eval.f64')
    sources, entries = {}, {}
    receipt_path = dest/'storage_receipt.json'
    if receipt_path.exists():
        raise FileExistsError('Refusing to overwrite an existing G5 storage receipt')
    # Validate every source before creating any archive or deleting any input.
    for role, filename in expected_names.items():
        source = Path(paths[role])
        if source.is_symlink() or source.resolve() != dest/filename or not source.is_file():
            raise AssertionError('G5 cleanup may touch only this fit exact nonsymlink input files')
        digest = manifest['input_hashes'][role]
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid input SHA256 in G5 manifest')
        if _file_sha256(source) != digest:
            raise AssertionError('G5 original input changed since R manifest was written')
        sources[role] = (source, digest, source.stat().st_size)
    for role, (source, digest, byte_count) in sources.items():
        archive = _archive_one_bglr_input(source, root, digest, byte_count)
        try:
            relative = os.path.relpath(archive['archive_path'], dest)
        except ValueError:  # Windows explicit archive may be on another volume.
            relative = None
        entries[role] = dict(original_path=str(source), original_filename=source.name,
            source_sha256=digest, original_bytes=byte_count, compression='gzip',
            archive_relative_to_work_dir=relative, original_removed=False, **archive)
    receipt = dict(schema='step12_bglr_input_storage_v1', status='archives_verified',
        work_dir=str(dest), archive_root=str(root), entries=entries,
        input_manifest_sha256=_file_sha256(dest/'R_input_manifest.json'),
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        execution_validation='R returned zero; prediction order/finite values and diagnostics/fit details checked',
        deletion_rule='both gzip streams verified against original SHA256 and byte counts before deleting either exact per-fit matrix')

    def write_receipt(path, mode):
        with path.open(mode, encoding='utf-8', newline='\n') as handle:
            json.dump(receipt, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())

    write_receipt(receipt_path, 'x')
    # The only input deletions are these two individually verified, exact files.
    for role, (source, _, _) in sources.items():
        if source.is_symlink() or source.resolve() != dest/expected_names[role]:
            raise AssertionError('G5 input path changed before cleanup')
        try:
            source.unlink()
            entries[role]['original_removed'] = True
        except OSError as error:
            # Retain a locked original and report it; the verified archive and
            # completed scientific fit remain valid. Never delete other paths.
            entries[role]['cleanup_error'] = repr(error)
    receipt['status'] = 'archived'
    receipt['all_original_matrices_removed'] = all(e['original_removed'] for e in entries.values())
    temporary = dest/'storage_receipt.final.tmp'
    write_receipt(temporary, 'x')
    os.replace(temporary, receipt_path)
    return dict(receipt_path=str(receipt_path), receipt_sha256=_file_sha256(receipt_path), **receipt)


def fit_bglr(rt, G_train, y_train, G_eval, *, train_ids, eval_ids,
              outer_test_ids=(), model="BayesB", R2=.5, maf=.05, seed=0,
              work_dir, rscript="Rscript", r_library=None, timeout_seconds=None, input_archive=None):
    """G5 production BGLR job. Requires complete raw 90256-SNP column order.

    Internally selects every second SNP and fits preprocessing on finite-label
    training rows only. Creates a new work_dir and invokes R with no eval labels.
    Nonconverged fits return predictions plus converged=False, never a gate pass.
    Successful validated jobs archive the two exact input matrices by SHA256,
    verify decompression, then delete only those originals. Failed jobs keep them.
    """
    import csv
    import os
    import shutil
    import subprocess
    if model not in ("BayesB", "BayesC") or R2 not in (.25, .5) or maf not in (.01, .05):
        raise ValueError("G5 model/R2/MAF is outside the fixed choices")
    if isinstance(seed, bool) or int(seed) != seed or not 0 <= seed < 2**31:
        raise ValueError("R seed must be an integer in [0, 2^31)")
    executable = shutil.which(str(rscript))
    if executable is None:
        raise RuntimeError("Rscript unavailable; install/configure R+BGLR+coda before G5")
    G, y, V = np.asarray(G_train), np.asarray(y_train, float), np.asarray(G_eval)
    if G.ndim != 2 or V.ndim != 2 or G.shape[1] != 90256 or V.shape[1] != 90256 or y.shape != (len(G),):
        raise ValueError("G5 requires complete raw 90256-marker G_train/G_eval with aligned single-target labels")
    if np.isinf(G).any() or np.isinf(V).any() or np.isinf(y).any():
        raise ValueError("Infinite genotype/label values are invalid")
    if any(np.any(np.isfinite(a) & ((a < 0) | (a > 2))) for a in (G, V)):
        raise ValueError("G5 inputs must be raw diploid dosage arrays")
    ids = _scope(train_ids, len(G), eval_ids=eval_ids, n_eval=len(V), outer_test_ids=outer_test_ids)
    finite = np.isfinite(y)
    if finite.sum() < 3 or np.std(y[finite]) < 1e-14:
        raise SpecialCandidateUnavailable("G5 requires finite variable training labels")
    frozen = _frozen(rt)
    original_columns = np.arange(0, 90256, 2)
    with threadpool_limits(limits=1):
        raw = np.asarray(G[finite][:, original_columns], float)
        frequency = np.nanmean(raw, axis=0) / 2.
        usable = (np.isfinite(raw).mean(axis=0) >= .9) & (np.minimum(frequency, 1-frequency) >= maf)
        if not usable.any():
            raise SpecialCandidateUnavailable("No G5 markers pass training call/MAF filters")
        parameters, X, unused_K = frozen.standardiser_for_maf(float(maf))(raw)
        if not np.isfinite(X).all() or not np.isfinite(parameters["gower"]) or parameters["gower"] <= 0:
            raise SpecialCandidateUnavailable("Degenerate G5 feature matrix")
        raw_eval = np.asarray(V[:, original_columns][:, parameters["keep"]], float)
        Xe = (np.where(np.isfinite(raw_eval), raw_eval, parameters["mu"]) - parameters["mu"]) / parameters["sd"]
    del unused_K, raw, raw_eval
    dest = Path(work_dir).resolve()
    archive_root = _bglr_archive_root(dest, input_archive)
    dest.mkdir(parents=True, exist_ok=False)
    paths = {"train": dest/"X_train.f64", "evaluation": dest/"X_eval.f64", "labels": dest/"training_labels.csv"}
    for array, path in ((X, paths["train"]), (Xe, paths["evaluation"])):
        with path.open("xb") as handle:
            np.asarray(array.T, dtype="<f8").tofile(handle)
    with paths["labels"].open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["y"])
        writer.writerows([[format(value, ".17g")] for value in y[finite]])
    r_file = Path(__file__).with_name("tuning_bglr.R").resolve()
    command = [executable, "--vanilla", str(r_file), str(paths["train"]), str(paths["evaluation"]),
               str(paths["labels"]), str(len(X)), str(len(Xe)), str(X.shape[1]), model,
               str(float(R2)), str(int(seed)), str(r_library or "")]
    env = os.environ.copy()
    if os.name == "nt":
        for locale_key in ("LC_ALL", "LC_CTYPE", "LANG"):
            env.pop(locale_key, None)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    if r_library:
        env["R_LIBS_USER"] = str(r_library)
    manifest = {
        "family": "G5", "model": model, "R2": R2, "maf": maf, "seed": int(seed),
        "nIter": 20000, "burnIn": 5000, "thin": 5, "marker_stride": 2,
        "n_markers_before_training_filter": 45128, "n_markers_retained": int(X.shape[1]),
        "fit_row_ids": ids[finite].tolist(), "evaluation_row_ids": list(map(str, eval_ids)),
        "training_rows_sha256": _hash_ids(ids[finite]), "evaluation_labels_received": False,
        "retained_original_marker_indices": original_columns[parameters["keep"]].tolist(),
        "input_hashes": {key: _file_sha256(path) for key, path in paths.items()},
        "R_script_sha256": hashlib.sha256(r_file.read_bytes()).hexdigest(),
        "standardization": "fixed geno_standardiser; train finite-label rows only; no eval fitting",
        "mixture_probability": "BGLR samples probIn with Beta full conditional; prior initial probIn=.5, counts=10",
    }
    with (dest/"R_input_manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with (dest/"R.log").open("x", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=dest, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=timeout_seconds, check=False, creationflags=creationflags)
    if completed.returncode != 0:
        raise RuntimeError(f"G5 R job failed with status {completed.returncode}; see {dest/'R.log'}")
    with (dest/"predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
        predictions = list(csv.DictReader(handle))
    if [int(row["eval_index"]) for row in predictions] != list(range(len(V))):
        raise AssertionError("G5 returned incorrect evaluation row order")
    prediction = np.asarray([float(row["prediction"]) for row in predictions])
    if not np.isfinite(prediction).all():
        raise FloatingPointError("G5 prediction is not finite")
    with (dest/"diagnostics.csv").open(encoding="utf-8-sig", newline="") as handle:
        diagnostics = next(csv.DictReader(handle))
    with (dest/"fit_details.csv").open(encoding="utf-8-sig", newline="") as handle:
        details = next(csv.DictReader(handle))
    if diagnostics['converged'].upper() not in ('TRUE', 'FALSE'):
        raise AssertionError('Invalid G5 convergence status')
    for key, expected in dict(n_train=len(X), n_eval=len(Xe), n_markers=X.shape[1],
                              nIter=20000, burnIn=5000, thin=5, seed=int(seed)).items():
        if int(details[key]) != expected:
            raise AssertionError('G5 fit-details mismatch: '+key)
    if details['model'] != model or float(details['prior_R2']) != float(R2):
        raise AssertionError('G5 fitted model/prior disagrees with request')
    if int(diagnostics['post_burnin_samples']) != 3000:
        raise AssertionError('G5 posterior diagnostic sample count differs')
    converged = diagnostics["converged"].upper() == "TRUE"
    if details['converged'].upper() != diagnostics['converged'].upper():
        raise AssertionError('G5 fit and diagnostic convergence flags disagree')
    storage = _archive_bglr_inputs(dest, paths, manifest, archive_root)
    return {
        "prediction": prediction, "best_iteration": 20000, "edge_unresolved": False,
        "converged": converged,
        "metadata": dict(manifest, work_dir=str(dest), diagnostics=diagnostics, fit_details=details,
                         convergence_rule="residual varE abs(Geweke z)<2 and ESS>200; probIn sampled",
                         runtime_status="completed" if converged else "completed_not_converged",
                         input_storage=storage,
                         n_jobs=1),
    }


