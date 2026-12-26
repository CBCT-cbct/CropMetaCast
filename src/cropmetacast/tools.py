"""Deterministic, compact, JSON-serializable tool interface."""
from __future__ import annotations

import functools
import traceback
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from . import __version__
from .config import OUTPUT_DIR, REGISTRY_DIR


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _input_sources(paths):
    """Include files implicitly consumed by a PLINK trio reader."""
    found = []
    for value in paths:
        path = Path(value).resolve()
        related = [path.with_suffix(suffix) for suffix in (".bed", ".bim", ".fam")] if path.suffix.lower() in {".bed", ".bim", ".fam"} else [path]
        for item in related:
            if item not in found:
                found.append(item)
    return [{"path": str(p), "sha256": file_sha256(p)} for p in found]


def _native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return _native(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _rounded(value: Any, digits: int = 4) -> Any:
    if isinstance(value, dict):
        return {k: _rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v, digits) for v in value]
    if isinstance(value, float):
        return round(value, digits) if math.isfinite(value) else None
    return _native(value)


def _public(name):
    def decorate(function):
        @functools.wraps(function)
        def run(*args, **kwargs):
            try:
                result = _native(function(*args, **kwargs))
                result.setdefault("status", "OK")
                result.setdefault("message", "Processing complete.")
                result.setdefault("warnings", [])
            except Exception as exc:
                message = str(exc)
                # Pass through messages raised by this package itself; hide messages of library errors.
                frames = traceback.extract_tb(exc.__traceback__)
                # messages of this package and of its sub-packages (cropmetacast.train, cropmetacast.prepare)
                own = bool(frames) and Path(frames[-1].filename).resolve().is_relative_to(Path(__file__).resolve().parent)
                if not own or not message:
                    message = "Unable to process the request; please check the file format, parameters, and model ID."
                result = {"status": "REFUSE", "message": message[:600], "warnings": [],
                          "error_type": type(exc).__name__}
            result["tool"] = name
            result["schema_version"] = "1.0"
            # NaN/Infinity must never leak into a function-calling response.
            json.dumps(result, ensure_ascii=False, allow_nan=False)
            return result
        return run
    return decorate


def _card(model_id):
    from .registry import get_card
    try:
        return get_card(model_id)
    except (KeyError, FileNotFoundError, ValueError) as exc:
        raise ValueError("Model not found; please check the model list first.") from exc


def _prepare(path, card, **options):
    if card.get("bundle_type") == "production":
        from .multispecies import prepare_input as prepare_production
        return prepare_production(path, card, **{k: v for k, v in options.items() if v is not None})
    from .conversion import prepare_input
    return prepare_input(path, card, **{k: v for k, v in options.items() if v is not None})


@_public("inspect_file")
def inspect_file(path: str) -> dict:
    """Identify file, species, ID namespace, and value type; return evidence and a few examples."""
    from .inspector import inspect_file as inspect
    from .multispecies import recognize_input
    recognized = recognize_input(path)
    if recognized is not None:
        recognized.setdefault("message", "; ".join(recognized.get("reasons", [])))
        return recognized
    result = inspect(path)
    result.setdefault("message", "; ".join(result.get("reasons", [])) if result.get("status") == "REFUSE"
                      else "File identification complete; value type is rule-based, please state the source if needed.")
    value_units = {"TPM": "transcripts per million", "raw_counts": "counts", "0/1/2": "allele copy number", "-1/0/1": "centered allele dosage"}
    result.setdefault("units", {"n_samples": "samples", "n_features": "features", "coverage": "ratio",
                                "missing_fraction": "ratio", "value_range": value_units.get(result.get("value_type"), "depends on the identified value type")})
    result["decimal_places"] = 6
    return result


@_public("list_models")
def list_models(tissue: str | None = None, target: str | None = None,
                input_layer: str | None = None, offset: int = 0, limit: int = 20) -> dict:
    """Page through the maize models and their cross-validated R² (random and relatedness-based splits)."""
    from .registry import list_cards
    if not isinstance(offset, int) or offset < 0 or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("offset must be a non-negative integer, limit must be between 1 and 100.")
    cards = list_cards()
    if tissue:
        tissue = {"叶片": "leaf", "籽粒": "kernel", "种子": "kernel"}.get(tissue, tissue)
        cards = [c for c in cards if c["tissue"] == tissue]
    if target:
        cards = [c for c in cards if target.casefold() in c["target"].casefold()]
    if input_layer:
        cards = [c for c in cards if input_layer in c["input_layers"]]
    models = []
    for c in cards[offset:offset + limit]:
        models.append({"id": c["id"], "model_id": c["id"], "target": c["target"],
                       "tissue": c["tissue"], "input_layers": c["input_layers"],
                       "is_fallback": c.get("is_fallback", False),
                       "model_label": c.get("model_label", "Default G+T model" if "T" in c["input_layers"] else "Grain G model"),
                       "fallback_for": c.get("fallback_for"),
                       "metrics": _rounded({scheme: {key: value for key, value in metric.items() if key != "source"}
                                              for scheme, metric in c.get("metrics", c.get("cv_metrics", {})).items()}),
                       "card_version": c.get("card_version", c.get("version", "1.0"))})
    return {"message": "Accuracies are those of the nested cross-validation on the training lines, not of the uploaded data.",
            "models": models, "total": len(cards), "offset": offset,
            "next_offset": offset + limit if offset + limit < len(cards) else None,
            "units": {"total": "models", "R2": "dimensionless"}, "metric_decimal_places": 4}


@_public("explain_model")
def explain_model(model_id: str) -> dict:
    """Explain the model: input requirements, cross-validated accuracy, limitations and file checksums."""
    c = _card(model_id)
    fields = ("id", "card_version", "version", "species", "population", "tissue", "stage", "target",
              "input_layers", "inputs_required", "feature_namespace", "reference", "normalization", "normalisation", "training_n",
              "metrics", "cv_metrics", "external_validation", "applicability_thresholds", "fallbacks",
              "limitations", "bundle_sha256", "report_link", "conformal", "output_unit",
              "is_fallback", "model_label", "fallback_for", "prediction_mode", "evaluation",
              "interval_unavailable_reason", "fallback_unavailable_reason")
    card = {k: c[k] for k in fields if k in c}
    card = _rounded(card, 6)
    return {"message": "The validation results and limitations in the model card are as follows.", "model_id": c["id"], "card": card,
            "card_path": str(REGISTRY_DIR / (f"cards/{c['species_key']}" if c.get("bundle_type") == "production" else "cards/maize") / f"{c['id']}.json"),
            "units": {"R2": "dimensionless", "training_n": "lines", "coverage": "ratio"}}


@_public("check_applicability")
def check_applicability(path: str, model_id: str, genotype_path: str | None = None,
                        value_type: str | None = None, tissue: str | None = None,
                        species: str | None = None, lengths_path: str | None = None,
                        coordinate_reference: str | None = None, genotype_coding: str | None = None,
                        allow_panel_lookup: bool = True) -> dict:
    """Input check: coverage, species, tissue, PC distance and relatedness to the training lines against the thresholds on the card."""
    from .applicability import check_prepared
    c = _card(model_id)
    prepared = _prepare(path, c, genotype_path=genotype_path, value_type=value_type,
                        tissue=tissue, species=species, lengths_path=lengths_path,
                        coordinate_reference=coordinate_reference, genotype_coding=genotype_coding,
                        allow_panel_lookup=allow_panel_lookup)
    result = check_prepared(prepared, c)
    result["model_id"] = c["id"]
    result["units"] = {"training_n": "lines", "n_pcs": "principal components", "outside_count": "samples",
                       "coverage_percent": "%", "mahalanobis": "dimensionless", "relatedness": "Gower-standardized genomic relatedness"}
    result["message"] = {"OK": "Passed the input check.", "WARN": "Prediction allowed, but please read the warnings first.",
                         "REFUSE": "Failed the input check; this model cannot be used for these data."}[result["status"]]
    return _rounded(result, 6)


def _write_table(table, out: Path, provenance: dict):
    import pandas as pd
    out = out.resolve()
    if out.suffix.lower() not in {".csv", ".xlsx"}:
        raise ValueError("Result files only support .csv or .xlsx.")
    if out.exists():
        raise ValueError("Output file already exists; please use a new file name to preserve the original file.")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        table.to_csv(out, index=False, encoding="utf-8-sig", float_format="%.6f")
    else:
        with pd.ExcelWriter(out, engine="openpyxl") as writer:
            table.to_excel(writer, sheet_name="Prediction Results", index=False)
            pd.DataFrame([{"Field": k, "Value": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}
                          for k, v in provenance.items()]).to_excel(writer, sheet_name="Source & Warnings", index=False)
            for ws in writer.book.worksheets:
                for row in ws.iter_rows():
                    for cell in row:
                        if isinstance(cell.value, str) and cell.value.startswith("="):
                            cell.data_type = "s"
                        elif isinstance(cell.value, float):
                            cell.number_format = "0.000000"
    provenance = dict(provenance, artifact_sha256=file_sha256(out), artifact=str(out))
    sidecar = out.with_suffix(out.suffix + ".provenance.json")
    sidecar.write_text(json.dumps(_native(provenance), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return str(out), str(sidecar)


def _calibration(card):
    value = card.get("conformal")
    if isinstance(value, dict):
        return value
    if value is None and card.get("is_fallback") and card.get("interval_unavailable_reason"):
        return None
    raise ValueError("This model has no interval calibration record.")


def _models_release():
    """Name of the models record folder and the SHA-256 of its SHA256SUMS.txt (when present), for provenance."""
    from .config import MODELS_DIR
    sums = Path(MODELS_DIR) / "SHA256SUMS.txt"
    return {"folder": Path(MODELS_DIR).name, "sha256sums_sha256": file_sha256(sums) if sums.is_file() else None}


@_public("predict")
def predict(path: str, model_id: str, out: str | None = None, genotype_path: str | None = None,
            value_type: str | None = None, tissue: str | None = None, species: str | None = None,
            lengths_path: str | None = None, coordinate_reference: str | None = None,
            genotype_coding: str | None = None, allow_panel_lookup: bool = True) -> dict:
    """Re-run the input check, call the final model, and export a prediction table with intervals and provenance."""
    import numpy as np
    import pandas as pd
    from .applicability import check_prepared
    from .predictor import predict_arrays
    c = _card(model_id)
    prepared = _prepare(path, c, genotype_path=genotype_path, value_type=value_type,
                        tissue=tissue, species=species, lengths_path=lengths_path,
                        coordinate_reference=coordinate_reference, genotype_coding=genotype_coding,
                        allow_panel_lookup=allow_panel_lookup)
    checked = check_prepared(prepared, c)
    if checked["status"] == "REFUSE":
        return dict(checked, model_id=c["id"], message="Failed the input check; no prediction file generated.")
    mode = "T" if c["input_layers"] == ["T"] else "G+T" if "T" in c["input_layers"] else "G"
    result = predict_arrays(c, T=prepared.get("T") if "T" in mode else None,
                            G=prepared.get("G") if "G" in mode else None, mode=mode)
    prediction = np.asarray(result["prediction"], dtype=float).reshape(-1)
    if len(prediction) != len(prepared["samples"]) or not np.isfinite(prediction).all():
        raise ValueError("Model output length mismatch or non-finite values present; export stopped.")
    calibration = _calibration(c)
    q = float(calibration.get("q90", calibration.get("quantile", calibration.get("q", float("nan"))))) if calibration else np.nan
    if calibration is not None and (not np.isfinite(q) or q < 0):
        raise ValueError("Interval calibration record lacks valid residual quantiles.")
    interval_level = 0.9 if calibration else None
    interval_status = "available" if calibration else "unavailable"
    interval_limitation = calibration.get("limitation", "Internal cross-calibration does not guarantee strict coverage with independent splits.") if calibration else c["interval_unavailable_reason"]
    model_warnings = list(result.get("warnings", [])) if isinstance(result, dict) else []
    warnings = list(dict.fromkeys(prepared.get("warnings", []) + checked.get("warnings", []) + model_warnings))
    status = "WARN" if checked["status"] == "OK" and model_warnings else checked["status"]
    unit = c.get("output_unit", "L1: calibrated log2 relative peak area")
    version = c.get("card_version", c.get("version", "1.0"))
    sha = c["bundle_sha256"]
    table = pd.DataFrame({"sample_id": prepared["samples"], "prediction": prediction,
                          "lower_90": prediction - q, "upper_90": prediction + q,
                          "unit": unit, "model_id": c["id"], "card_version": version,
                          "bundle_sha256": sha, "warnings": "; ".join(warnings)})
    # Production models without predictive signal: the value is the training mean; say so in every output.
    no_signal = bool(result.get("no_predictive_signal")) if isinstance(result, dict) else False
    if no_signal:
        table.insert(2, "prediction_flag", result["flag"])
    sources = [p for p in (path, genotype_path, lengths_path) if p is not None]
    provenance = {"model_id": c["id"], "card_version": version, "bundle_sha256": sha, "models_release": _models_release(),
                  "tool_version": __version__, "input_files": _input_sources(sources), "warnings": warnings,
                  "requested_options": {"value_type": value_type, "tissue": tissue, "species": species,
                    "coordinate_reference": coordinate_reference, "genotype_coding": genotype_coding,
                    "allow_panel_lookup": allow_panel_lookup},
                  "effective_input": {"species": prepared.get("species"), "tissue": prepared.get("tissue"),
                    "tissue_explicit": prepared.get("tissue_explicit"), "coverage_t": prepared.get("coverage_t"),
                    "coverage_g": prepared.get("coverage_g"), "conversion": prepared.get("conversion_metadata", {})},
                  "unit": unit, "mode": mode, "decimal_places": 6, "interval_level": interval_level,
                  "interval_status": interval_status, "interval_limitation": interval_limitation,
                  "conformal": calibration, "applicability": _rounded(checked, 6),
                  "note": c.get("interval_note", "Interval calibrated on cross-validation residuals of the relatedness-based split; coverage may be lower for lines unlike the training lines.") if calibration else interval_limitation}
    if no_signal:
        provenance.update(predictive_signal=False, prediction_flag=result["flag"], prediction_flag_message=result["message"])
    if out is None:
        from uuid import uuid4
        out = str(OUTPUT_DIR / f"{c['id']}_{uuid4().hex[:12]}.csv")
    result_path, provenance_path = _write_table(table, Path(out), provenance)
    flagged = ({"predictive_signal": False, "prediction_flag": result["flag"], "prediction_flag_message": result["message"]}
               if no_signal else {})
    return {**flagged, "status": status,
            "message": (result["message"] if no_signal
                        else "Prediction exported; see the result file for full values and provenance."),
            "warnings": warnings, "model_id": c["id"], "n_samples": len(table),
            "result_path": result_path, "provenance_path": provenance_path,
            "preview": _rounded(table.head(3)[["sample_id", "prediction", "lower_90", "upper_90"]].to_dict("records"), 6),
            "units": {"prediction": unit, "lower_90": unit, "upper_90": unit, "n_samples": "samples",
                      "interval_level": "proportion", "empirical_coverage": "proportion"},
            "decimal_places": 6, "interval_level": interval_level, "interval_status": interval_status,
            "interval_method": c.get("interval_method", "Calibrated on absolute residuals of the outer relatedness-based cross-validation; coverage evaluated by leaving out one outer fold at a time.") if calibration else c.get("interval_method_unavailable", "Not available: no interval was calibrated for the transcriptome-only backup models."),
            "interval_limitation": interval_limitation,
            "empirical_coverage": _rounded(calibration.get("crossfit_coverage", calibration.get("coverage")), 6) if calibration else None}


DATASET_KEYS = ("CUBIC_kernel", "CUBIC_leaf", "Rice210", "HZAU_leaf", "HZAU_grain", "IPK", "RIPR_leaf")


def _dataset_cards(dataset: str, include_fallbacks: bool):
    """Model cards of one dataset: rice and canola by their dataset key, maize by CUBIC_kernel or CUBIC_leaf."""
    from . import multispecies as ms
    from .registry import list_cards as maize_cards
    if dataset in ("CUBIC_kernel", "CUBIC_leaf"):
        tissue = dataset.split("_")[1]
        cards = [c for c in maize_cards() if ("kernel" if c["bundle_type"] in ("kernel", "kernel_fe") else "leaf") == tissue]
    else:
        species = next((sp for sp in ms.SPECIES_INDEX if any(r["dataset"] == dataset for r in ms.summaries(sp))), None)
        if species is None:
            raise ValueError(f"Unknown dataset {dataset!r}; use one of {', '.join(DATASET_KEYS)}.")
        cards = [ms.get_card(r["id"]) for r in sorted(ms.summaries(species), key=lambda r: r["id"]) if r["dataset"] == dataset]
    return [c for c in cards if include_fallbacks or not c.get("is_fallback")]


# model type written to models.csv for cards without selected_family, model_type or model_label (maize kernel cards);
# the same wording as the model_family column of registry/model_index.csv
BUNDLE_FAMILY = {"kernel": "stack of GBLUP and Gaussian-kernel regression",
                 "kernel_fe": "stack of GBLUP and Gaussian-kernel regression with a third GBLUP component carrying lead-marker fixed effects"}


def _missing_inputs(paths):
    """Input files that are not regular files (a PLINK binary set needs its .bed, .bim and .fam)."""
    missing = []
    for p in paths:
        if not p:
            continue
        q = Path(p)
        if not q.is_file():
            missing.append(str(q))
        elif q.suffix.lower() in (".bed", ".bim", ".fam"):
            missing += [str(q.with_suffix(x)) for x in (".bed", ".bim", ".fam") if not q.with_suffix(x).is_file()]
    return missing


def _model_family(card: dict):
    return (card.get("selected_family") or card.get("model_type") or card.get("model_label")
            or BUNDLE_FAMILY.get(card.get("bundle_type")))


@_public("predict_all")
def predict_all(path: str, dataset: str, out: str, include_fallbacks: bool = False, genotype_path: str | None = None,
                value_type: str | None = None, tissue: str | None = None, species: str | None = None,
                lengths_path: str | None = None, coordinate_reference: str | None = None,
                genotype_coding: str | None = None, allow_panel_lookup: bool = True) -> dict:
    """Predict every metabolite model of one dataset for the lines in one input file.

    The input is prepared once for each group of models that share a bundle type, input layers and dataset; each model is
    then checked and called exactly as by predict(), so every value equals the single-model export. Writes to the folder
    `out` (which must not already hold these files): predictions.csv, lower_90.csv and upper_90.csv (lines x models),
    models.csv (one row per model: status, warnings, not-predictable flag, interval status, card accuracy) and provenance.json.
    The overall status is REFUSE when no model could be called, WARN when any model was refused, returned WARN or is not
    predictable, and OK otherwise; models.csv gives the status of every model."""
    import numpy as np
    import pandas as pd
    from .applicability import check_prepared
    from .predictor import predict_arrays
    cards = _dataset_cards(dataset, include_fallbacks)
    if not cards:
        raise ValueError("No model cards for this dataset.")
    missing = _missing_inputs((path, genotype_path, lengths_path))
    if missing:                                                        # nothing is written for a missing input file
        raise FileNotFoundError("Input file not found: " + ", ".join(missing))
    out_dir = Path(out)
    existing = [n for n in ("predictions.csv", "lower_90.csv", "upper_90.csv", "models.csv", "provenance.json") if (out_dir / n).exists()]
    if existing:
        raise ValueError("Output folder already holds " + ", ".join(existing) + "; please use a new folder to preserve the original files.")
    out_dir.mkdir(parents=True, exist_ok=True)
    options = dict(genotype_path=genotype_path, value_type=value_type, tissue=tissue, species=species,
                   lengths_path=lengths_path, coordinate_reference=coordinate_reference, genotype_coding=genotype_coding,
                   allow_panel_lookup=allow_panel_lookup)
    prepared_by_group, samples = {}, None
    preds, lows, highs, rows = {}, {}, {}, []
    for c in cards:
        group = (c["bundle_type"] if c["bundle_type"] != "kernel_fe" else "kernel", tuple(c["input_layers"]), c.get("dataset"))
        if group not in prepared_by_group:
            try:
                prepared_by_group[group] = _prepare(path, c, **options)
            except Exception as exc:                                   # the input does not provide these layers
                prepared_by_group[group] = exc
        prepared = prepared_by_group[group]
        row = dict(model_id=c["id"], target=c.get("target"),
                   selected_family=_model_family(c),
                   card_version=c.get("card_version", c.get("version", "1.0")),
                   input_layers="+".join(c["input_layers"]), is_fallback=bool(c.get("is_fallback")),
                   no_predictive_signal=bool(c.get("no_predictive_signal")),
                   card_r_random=(c.get("cv_metrics", {}).get("random") or {}).get("r"),
                   card_R2_random=(c.get("cv_metrics", {}).get("random") or {}).get("R2"),
                   bundle_sha256=c["bundle_sha256"])
        if isinstance(prepared, Exception):
            rows.append(dict(row, status="REFUSE", message="Input could not be prepared for this model: " + str(prepared)[:300]))
            continue
        if samples is None:
            samples = list(prepared["samples"])
        elif list(prepared["samples"]) != samples:
            raise ValueError("Sample order differs between model groups; prepare the layers in one file.")
        checked = check_prepared(prepared, c)
        warnings = list(dict.fromkeys(prepared.get("warnings", []) + checked.get("warnings", [])))
        if checked["status"] == "REFUSE":
            rows.append(dict(row, status="REFUSE", message="Failed the input check.", warnings="; ".join(warnings)))
            continue
        mode = "T" if c["input_layers"] == ["T"] else "G+T" if "T" in c["input_layers"] else "G"
        result = predict_arrays(c, T=prepared.get("T") if "T" in mode else None, G=prepared.get("G") if "G" in mode else None, mode=mode)
        prediction = np.asarray(result["prediction"], dtype=float).reshape(-1)
        if len(prediction) != len(samples) or not np.isfinite(prediction).all():
            raise ValueError(f"Model {c['id']}: output length mismatch or non-finite values; export stopped.")
        calibration = _calibration(c)
        q = float(calibration.get("q90", calibration.get("quantile", calibration.get("q", float("nan"))))) if calibration else np.nan
        if calibration is not None and (not np.isfinite(q) or q < 0):
            raise ValueError(f"Model {c['id']}: interval calibration record lacks valid residual quantiles; export stopped.")
        model_warnings = list(result.get("warnings", [])) if isinstance(result, dict) else []
        warnings = list(dict.fromkeys(warnings + model_warnings))
        model_status = "WARN" if checked["status"] == "OK" and model_warnings else checked["status"]
        preds[c["id"]] = prediction
        lows[c["id"]] = prediction - q if calibration else np.full(len(prediction), np.nan)
        highs[c["id"]] = prediction + q if calibration else np.full(len(prediction), np.nan)
        no_signal = bool(result.get("no_predictive_signal")) if isinstance(result, dict) else False
        rows.append(dict(row, status=model_status, interval_status="available" if calibration else "unavailable",
                         prediction_flag=result.get("flag") if no_signal else None,
                         message=result.get("message") if no_signal else None, warnings="; ".join(warnings)))
    table = pd.DataFrame(rows)
    paths = {}
    if preds:
        for name, block in (("predictions", preds), ("lower_90", lows), ("upper_90", highs)):
            frame = pd.DataFrame(block, index=pd.Index(samples, name="sample_id"))
            frame.to_csv(out_dir / f"{name}.csv", encoding="utf-8-sig", float_format="%.6f")
            paths[name] = str(out_dir / f"{name}.csv")
    table.to_csv(out_dir / "models.csv", index=False, encoding="utf-8-sig")
    paths["models"] = str(out_dir / "models.csv")
    provenance = {"dataset": dataset, "tool_version": __version__, "models_release": _models_release(),
                  "card_versions": sorted(set(table.card_version.astype(str))) if len(table) else [],
                  "input_files": _input_sources([p for p in (path, genotype_path, lengths_path) if p]),
                  "requested_options": {"value_type": value_type, "tissue": tissue, "species": species,
                                        "coordinate_reference": coordinate_reference, "genotype_coding": genotype_coding,
                                        "allow_panel_lookup": allow_panel_lookup, "include_fallbacks": include_fallbacks},
                  "n_models": len(cards), "n_predicted": len(preds), "n_refused": int((table.status == "REFUSE").sum()),
                  "n_warn": int((table.status == "WARN").sum()),
                  "n_no_predictive_signal": int(table.loc[table.status != "REFUSE", "no_predictive_signal"].sum()) if len(table) else 0,
                  "include_fallbacks": include_fallbacks, "decimal_places": 6,
                  "note": "Each value equals the single-model export of predict(); intervals are the cards' 90% intervals; "
                          "models.csv gives the status and warnings of every model."}
    (out_dir / "provenance.json").write_text(json.dumps(_native(provenance), ensure_ascii=False, indent=2), encoding="utf-8")
    paths["provenance"] = str(out_dir / "provenance.json")
    summary = []
    if provenance["n_refused"]:
        summary.append(f"{provenance['n_refused']} of {len(cards)} models refused (see models.csv).")
    if provenance["n_warn"]:
        summary.append(f"{provenance['n_warn']} of {len(cards)} models returned WARN (see the warnings column of models.csv).")
    if provenance["n_no_predictive_signal"]:
        summary.append(f"{provenance['n_no_predictive_signal']} models are not predictable (no predictive ability); they return the training-population mean.")
    status = "REFUSE" if not preds else ("WARN" if summary else "OK")
    return {"status": status, "message": f"{len(preds)} of {len(cards)} models predicted for {len(samples or [])} lines.",
            "warnings": summary, "dataset": dataset, "n_samples": len(samples or []),
            **{k: provenance[k] for k in ("n_models", "n_predicted", "n_refused", "n_warn", "n_no_predictive_signal")},
            "paths": paths}



@_public("export_results")
def export_results(path: str, out: str) -> dict:
    """Convert prediction results with a valid provenance record into CSV or XLSX."""
    import pandas as pd
    source = Path(path)
    sidecar = source.with_suffix(source.suffix + ".provenance.json")
    if not sidecar.is_file():
        raise ValueError("Missing prediction provenance record; call predict first.")
    provenance = json.loads(sidecar.read_text(encoding="utf-8-sig"))
    if file_sha256(source) != provenance.get("artifact_sha256"):
        raise ValueError("Result file SHA256 does not match provenance record; cannot export.")
    card = _card(provenance["model_id"])
    if provenance.get("bundle_sha256") != card["bundle_sha256"]:
        raise ValueError("Model package version does not match provenance record; cannot export.")
    if source.suffix.lower() == ".csv":
        table = pd.read_csv(source, encoding="utf-8-sig", dtype={"sample_id": str}, keep_default_na=False)
    elif source.suffix.lower() == ".xlsx":
        table = pd.read_excel(source, sheet_name="Prediction Results", dtype={"sample_id": str}, keep_default_na=False)
    else:
        raise ValueError("Only CSV or XLSX files generated by predict are supported.")
    provenance["exported_from"] = str(source.resolve())
    result_path, provenance_path = _write_table(table, Path(out), provenance)
    return {"message": "Result exported with provenance information retained.", "result_path": result_path,
            "provenance_path": provenance_path, "n_samples": len(table),
            "warnings": provenance.get("warnings", []), "units": {"n_samples": "samples"}}


@_public("run")
def run(species: str, out: str, genotype=None, expression=None, tissue: str | None = None,
        datasets: list | None = None, population: str | None = "auto", value_type: str | None = None,
        lengths_path: str | None = None, coordinate_reference: str | None = None, genotype_coding: str | None = None,
        threads: int | None = None, max_reads: int | None = None, chunk_reads: int | None = None) -> dict:
    """One command (cropmetacast predict --species ...): every usable metabolite model of a species for the lines in
    the genotype data (and expression data); `genotype` and `expression` are a file, a run accession or a list of them,
    processed or raw. Writes OUT/cropmetacast_results.xlsx (sheets predictions, lower_90, upper_90, metabolites, lines,
    readme), the same tables as CSV and run_provenance.json. See cropmetacast.oneclick."""
    from .oneclick import run as run_all
    return run_all(species=species, genotype=genotype, out=out, expression=expression, tissue=tissue, datasets=datasets,
                   population=population, value_type=value_type, lengths_path=lengths_path,
                   coordinate_reference=coordinate_reference, genotype_coding=genotype_coding, threads=threads,
                   max_reads=max_reads, chunk_reads=chunk_reads)


predict_species = run
