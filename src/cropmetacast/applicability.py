"""Input checks (coverage, species, tissue, relatedness to the training lines) against the training references of the maize models."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from .config import MODELS_DIR as ROOT
_RANK = {"OK": 0, "WARN": 1, "REFUSE": 2}


def coverage_decision(layer: str, coverage: float) -> tuple[str, str]:
    """Protocol cutoffs are exact; boundaries at .80/.90 warn, .95/.98 pass."""
    low, high = {"T": (.80, .95), "G": (.90, .98)}[layer]
    label = "Model gene coverage" if layer == "T" else "Genotype marker match rate"
    if not np.isfinite(coverage) or coverage < 0 or coverage > 1:
        return "REFUSE", f"{label} invalid."
    status = "REFUSE" if coverage < low else "WARN" if coverage < high else "OK"
    return status, f"{label} {100 * coverage:.2f}%; refuse threshold {100 * low:.2f}%, warn upper bound {100 * high:.2f}%."


def _normal_species(value: object) -> str:
    name = str(value or "").lower().strip()
    if name in {"maize", "corn", "zea mays", "zea_mays", "玉米"}:
        return "maize"
    if name in {"", "unknown", "未知", "不确定", "none"}:
        return "unknown"
    return name


def _normal_tissue(value: object) -> str:
    name = str(value or "").lower().strip()
    if any(x in name for x in ("leaf", "叶")):
        return "leaf"
    if any(x in name for x in ("kernel", "seed", "籽粒", "种子")):
        return "kernel"
    if name in {"", "unknown", "未知", "none"}:
        return "unknown"
    return name


def _resolve_reference(card: dict, layer: str) -> Path:
    reference = card.get("applicability_reference", {}).get(layer)
    if reference is None:
        group = "kernel" if card.get("bundle_type") in ("kernel", "kernel_fe") else "leaf"
        return ROOT / "registry" / "references" / f"{group}_{layer}.json"
    path = Path(reference)
    return path if path.is_absolute() else ROOT / path


@lru_cache(maxsize=2)
def _load_reference(manifest_path: str) -> dict:
    path = Path(manifest_path)
    meta = json.loads(path.read_text(encoding="utf-8"))
    data_path = path.parent / meta["data_path"]
    sha = hashlib.sha256()
    with data_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
    if sha.hexdigest() != meta["data_sha256"]:
        raise ValueError("The training reference file failed its checksum test.")
    with np.load(data_path, allow_pickle=False) as z:
        result = {k: z[k] for k in z.files}
    result["manifest"] = meta
    return result


def _pc_distance(scores: np.ndarray, reference: dict) -> np.ndarray:
    delta = scores - reference["pc_mean"]
    with np.errstate(over="ignore", invalid="ignore"):
        distance = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", delta, reference["pc_cov_inverse"], delta)))
    if not np.isfinite(distance).all():
        raise ValueError("Input values exceed the computable range; cannot obtain a finite Mahalanobis distance.")
    return distance


def _per_line(matrix: np.ndarray, layer: str, path: Path):
    """Per-line Mahalanobis distance in the training principal components and, for G, the largest genomic
    relationship to the training lines; genotype cross-kernels are computed in blocks. Inside a run of
    cropmetacast predict --species (shared input cache) the result is computed once per input matrix and reference."""
    from .multispecies import cached
    return cached(("reference_lines", str(path.resolve()), layer), matrix,
                  lambda: _per_line_compute(matrix, layer, path))


def _per_line_compute(matrix: np.ndarray, layer: str, path: Path):
    reference = _load_reference(str(path.resolve()))
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[1] != len(reference["feature_names"]):
        raise ValueError(f"{layer} feature column count does not match the training reference.")
    if matrix.shape[0] == 0:
        raise ValueError("Input has no samples.")
    distances = []
    relationships = []
    keep = reference["keep"]
    for start in range(0, len(matrix), 64):
        new = matrix[start:start + 64]
        if layer == "T":
            mean, scale = reference["mean"][keep], reference["scale"][keep]
            x = np.asarray(new[:, keep], dtype=float)
            x = (np.where(np.isfinite(x), x, mean) - mean) / scale
            scores = (x - reference["standardized_mean"]) @ reference["projection"]
        else:
            raw = reference["G"]
            cross = np.zeros((len(new), len(raw)), dtype=float)
            positions = np.flatnonzero(keep)
            mu, sd = reference["mu"], reference["sd"]
            # The leaf mu/sd cover kept markers; the current grid keeps all markers.
            if len(mu) == len(keep):
                mu, sd = mu[keep], sd[keep]
            for j in range(0, len(positions), 1024):
                ii = positions[j:j + 1024]
                a = np.asarray(raw[:, ii], dtype=float)
                b = np.asarray(new[:, ii], dtype=float)
                a[a == int(reference["missing_code"])] = np.nan
                center, scale = mu[j:j + len(ii)], sd[j:j + len(ii)]
                a = (np.where(np.isfinite(a), a, center) - center) / scale
                b = (np.where(np.isfinite(b), b, center) - center) / scale
                cross += b @ a.T
            cross /= float(reference["denominator"])
            if bool(reference["cross_float32"]):
                cross = cross.astype(np.float32).astype(float)
            relationships.extend(cross.max(1).tolist())
            centered = cross - cross.mean(1, keepdims=True) - reference["pc_kernel_mean"][None, :] + float(reference["pc_kernel_grand"])
            scores = centered @ reference["pc_vectors"] / np.sqrt(reference["pc_eigenvalues"])[None, :]
        distances.extend(_pc_distance(scores, reference).tolist())
    return reference, np.asarray(distances), (np.asarray(relationships) if relationships else None)


def line_checks(matrix: np.ndarray, layer: str, card: dict) -> dict:
    """Per-line values of the training-population checks of a maize model (used by cropmetacast predict --species)."""
    reference, distances, relationships = _per_line(matrix, layer, _resolve_reference(card, layer))
    out = dict(mahalanobis=distances, mahalanobis_q99=float(reference["pc_loo_distance99"]))
    if relationships is not None:
        out.update(relatedness=relationships, relatedness_q05=float(reference["loo_maxrel05"]))
    return out


def _reference_statistics(matrix: np.ndarray, layer: str, path: Path) -> dict:
    """Return compact summaries of the per-line checks."""
    reference, distances, relationships = _per_line(matrix, layer, path)
    threshold = float(reference["pc_loo_distance99"])
    result = dict(reference_id=reference["manifest"]["reference_id"],
                  training_n=int(len(reference["ids"])), n_pcs=int(len(reference["pc_mean"])),
                  mahalanobis=dict(unit="dimensionless", minimum=round(float(distances.min()), 6),
                                   maximum=round(float(distances.max()), 6),
                                   loo_q99=round(threshold, 6), outside_count=int((distances > threshold).sum())))
    if relationships is not None:
        threshold = float(reference["loo_maxrel05"])
        result["relatedness"] = dict(unit="Gower normalized genomic relatedness", minimum=round(float(relationships.min()), 6),
                                     maximum=round(float(relationships.max()), 6), loo_q05=round(threshold, 6),
                                     outside_count=int((relationships < threshold).sum()))
    return result


def check_prepared(prepared: dict, card: dict) -> dict:
    """Check converted matrices; never mutate inputs or perform predictions.

    Required layers follow the deployed card. T/G components of a G+T stack
    are reference fits and are not silently substituted as deployable models.
    """
    if card.get("bundle_type") == "production":
        from . import multispecies
        return multispecies.check_prepared(prepared, card)
    decisions: list[dict] = []
    warnings = list(dict.fromkeys(str(x) for x in prepared.get("warnings", [])))
    statistics: dict = {}
    recommended_fallback = None
    fallback_unavailable_reason = None

    def add(status: str, reason: str, code: str) -> None:
        decisions.append(dict(status=status, code=code, reason=reason))
        if status == "WARN" and reason not in warnings:
            warnings.append(reason)

    model_id = card.get("id", card.get("model_id", ""))
    expected_species = _normal_species(card.get("species", "Zea mays"))
    species = _normal_species(prepared.get("species"))
    if species not in {"unknown", expected_species}:
        add("REFUSE", "Input species does not match the model; the existing model only supports maize and cannot predict across species.", "species_mismatch")
    elif species == "unknown":
        add("WARN", "Cannot confirm species from input alone; sample must be confirmed as maize.", "species_unconfirmed")
    tissue = _normal_tissue(prepared.get("tissue"))
    expected_tissue = _normal_tissue(card.get("tissue", "kernel" if card.get("bundle_type") in ("kernel", "kernel_fe") else "leaf"))
    explicit_tissue = bool(prepared.get("tissue_explicit", "tissue" in prepared))
    if explicit_tissue and tissue not in {"unknown", expected_tissue}:
        add("REFUSE", "Requested tissue does not match the model's training tissue; please use the model for the corresponding tissue.", "tissue_mismatch")
    elif not explicit_tissue or tissue == "unknown":
        add("WARN", "Input does not specify tissue and sampling stage; the model applies to the tissue and stage recorded on its model card.", "tissue_unconfirmed")
    required = card.get("input_layers", ["G"] if card.get("bundle_type") in ("kernel", "kernel_fe") else ["G", "T"])
    if isinstance(required, str):
        required = [x.strip() for x in required.replace("+", ",").split(",")]
    if not isinstance(required, (list, tuple)) or not required:
        add("REFUSE", "Model card does not provide a valid required input layer.", "invalid_model_card")
        required = []
    if "G" in required and prepared.get("G") is None and prepared.get("T") is not None:
        from .registry import get_card
        for entry in card.get("fallbacks", []):
            candidate = get_card(entry["model_id"])
            if candidate.get("is_fallback") and candidate.get("fallback_for") == model_id and candidate["input_layers"] == ["T"]:
                recommended_fallback = dict(model_id=candidate["id"],
                    model_label=candidate["model_label"], metrics=candidate["cv_metrics"],
                    limitations=candidate["limitations"], requires_explicit_selection=True)
                break
        if recommended_fallback is None:
            fallback_unavailable_reason = card.get("fallback_unavailable_reason", "No transcriptome-only backup model exists for this metabolite.")
    if card.get("is_fallback"):
        add("WARN", "Transcriptome-only backup model for lines without genotypes; its accuracy is lower than that of the G+T model.", "transcriptome_only_fallback")
        if card.get("conformal") is None:
            add("WARN", card["interval_unavailable_reason"], "interval_unavailable")
    sample_counts = set()
    for layer in required:
        if layer not in {"T", "G"}:
            add("REFUSE", f"Input layer {layer} required by the model is not yet supported.", "unsupported_layer")
            continue
        matrix = prepared.get(layer)
        if matrix is None:
            suffix = ("The transcriptome-only backup model named in recommended_fallback can be selected explicitly (cropmetacast predict --species selects it automatically); its input check is run separately."
                      if layer == "G" and recommended_fallback else "No alternative model is available.")
            add("REFUSE", f"Missing required {layer} input for the model; {suffix}", f"missing_{layer}")
            continue
        values = np.asarray(matrix)
        if values.ndim != 2 or not len(values):
            add("REFUSE", f"{layer} input must be a non-empty sample x feature matrix.", f"shape_{layer}")
            continue
        sample_counts.add(len(values))
        if values.dtype.kind not in "biuf":
            add("REFUSE", f"{layer} input contains non-numeric types.", f"numeric_{layer}")
            continue
        full_feature_count = values.shape[1]
        mask = prepared.get("T_feature_mask") if layer == "T" else None
        if mask is not None:
            mask = np.asarray(mask)
            if mask.dtype.kind != "b" or mask.shape != (full_feature_count,) or not mask.any():
                add("REFUSE", "T model feature mask is inconsistent with input.", "feature_mask_T")
                continue
            values = values[:, mask]
        if np.isinf(values).any():
            add("REFUSE", f"{layer} input contains infinite values and cannot be used for model prediction.", f"infinite_{layer}")
        finite_counts = np.isfinite(values).sum(axis=1)
        if not (finite_counts > 0).all():
            add("REFUSE", f"{layer} has at least one sample with no valid values.", f"empty_sample_{layer}")
        coverage = prepared.get(f"coverage_{layer.lower()}")
        if coverage is None:
            add("REFUSE", f"Unable to verify {layer} feature match rate; please re-convert the input.", f"coverage_unknown_{layer}")
            continue
        try:
            coverage = float(coverage)
        except (TypeError, ValueError):
            coverage = float("nan")
        status, reason = coverage_decision(layer, coverage)
        add(status, reason, f"coverage_{layer}")
        finite_coverage = finite_counts / values.shape[1] if values.shape[1] else np.zeros(len(values))
        missing_count = int(values.size - finite_counts.sum())
        statistics[layer] = dict(coverage_percent=round(coverage * 100, 2) if np.isfinite(coverage) else None, coverage_unit="%",
                                 sample_finite_coverage_percent_min=round(float(finite_coverage.min()) * 100, 2),
                                 sample_finite_coverage_percent_max=round(float(finite_coverage.max()) * 100, 2),
                                 missing_value_count=missing_count, missing_value_unit="items")
        if mask is not None:
            full_coverage = prepared.get("coverage_t_full_universe")
            statistics[layer].update(coverage_basis="model_used_genes", feature_count=int(mask.sum()),
                full_universe_feature_count=full_feature_count,
                full_universe_coverage_percent=round(100 * full_coverage, 2) if full_coverage is not None else None)
        if missing_count:
            add("WARN", f"{layer} has {missing_count} missing values; predictions are imputed using the fixed model's training mean, and the sample's valid-value coverage is reported separately.", f"numeric_missing_{layer}")
    sample_ids = prepared.get("sample_ids", prepared.get("samples"))
    if sample_ids is not None:
        sample_counts.add(len(sample_ids))
    if len(sample_counts) > 1:
        add("REFUSE", "Sample count mismatch between input layers or sample IDs.", "sample_count_mismatch")
    # Refused inputs do not need expensive comparisons or incomplete imputation.
    if not any(d["status"] == "REFUSE" for d in decisions):
        for layer in required:
            try:
                stats = _reference_statistics(prepared[layer], layer, _resolve_reference(card, layer))
                statistics[layer].update(stats)
                count = stats["mahalanobis"]["outside_count"]
                if count:
                    add("WARN", f"{layer} has {count} samples whose training PC Mahalanobis distance exceeds the 99th percentile of the leave-one-out reference, indicating distribution shift.", f"pc_outlier_{layer}")
                count = stats.get("relatedness", {}).get("outside_count", 0)
                if count:
                    add("WARN", f"{count} samples have maximum relatedness to the training population below the 5th percentile of the leave-one-out reference; genetic background extrapolation should be treated with caution.", "low_relatedness")
            except (OSError, KeyError, ValueError) as error:
                add("REFUSE", f"Unable to complete {layer} training reference verification: {error}", f"reference_error_{layer}")
    for warning in list(warnings):
        if not any(d["reason"] == warning for d in decisions):
            add("WARN", warning, "conversion_warning")
    status = max((d["status"] for d in decisions), key=_RANK.get, default="OK")
    if status == "OK":
        add("OK", "Species, tissue, feature coverage and training-population checks passed; the model still applies only within the range recorded on its model card.", "passed")
    result = dict(model_id=model_id, status=status,
                reasons=[d["reason"] for d in decisions], warnings=warnings,
                decisions=decisions, statistics=statistics)
    if recommended_fallback is not None:
        result["recommended_fallback"] = recommended_fallback
    if fallback_unavailable_reason is not None:
        result["fallback_unavailable_reason"] = fallback_unavailable_reason
    return result
