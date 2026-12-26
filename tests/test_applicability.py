"""Protocol boundary checks plus checks against real frozen training references.

Small artificial score matrices below are labelled software checks only; none
are substituted for biological data or published applicability references.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from cropmetacast import applicability as app


@pytest.mark.parametrize("layer,coverage,status", [
    ("T", 0.0, "REFUSE"), ("T", .799999, "REFUSE"), ("T", .8, "WARN"),
    ("T", .949999, "WARN"), ("T", .95, "OK"), ("T", 1., "OK"),
    ("G", .899999, "REFUSE"), ("G", .90, "WARN"), ("G", .979999, "WARN"),
    ("G", .98, "OK"), ("G", 1., "OK"), ("G", float("nan"), "REFUSE"),
    ("T", -1., "REFUSE"), ("G", 1.1, "REFUSE"),
])
def test_protocol_coverage_boundaries(layer, coverage, status):
    assert app.coverage_decision(layer, coverage)[0] == status


def toy_prepared(**changes):
    """Labelled software fixture: no biological interpretation."""
    prepared = dict(T=np.ones((2, 4)), G=np.ones((2, 4)),
                    coverage_t=1., coverage_g=1., species="Zea mays",
                    tissue="leaf", tissue_explicit=True, warnings=[])
    prepared.update(changes)
    return prepared


def toy_card(**changes):
    card = dict(id="software_check_only", input_layers=["G", "T"],
                species="Zea mays", tissue="leaf", bundle_type="leaf_panel")
    card.update(changes)
    return card


@pytest.mark.parametrize("changes,code", [
    ({"species": "Oryza sativa"}, "species_mismatch"),
    ({"tissue": "root"}, "tissue_mismatch"),
    ({"tissue": "kernel"}, "tissue_mismatch"),
    ({"G": None}, "missing_G"),
    ({"T": None}, "missing_T"),
    ({"coverage_t": .6}, "coverage_T"),
    ({"coverage_g": .89}, "coverage_G"),
    ({"coverage_t": None}, "coverage_unknown_T"),
    ({"T": np.full((2, 4), np.nan)}, "empty_sample_T"),
    ({"T": np.ones(4)}, "shape_T"),
    ({"T": np.full((2, 4), "bad")}, "numeric_T"),
    ({"T": np.full((2, 4), np.inf)}, "infinite_T"),
    ({"G": np.ones((3, 4))}, "sample_count_mismatch"),
    ({"samples": ["one"]}, "sample_count_mismatch"),
])
def test_refusal_precedes_distribution_computation(changes, code, monkeypatch):
    def unexpected(*args):
        pytest.fail("Refused inputs must not trigger reference computation")
    monkeypatch.setattr(app, "_reference_statistics", unexpected)
    result = app.check_prepared(toy_prepared(**changes), toy_card())
    assert result["status"] == "REFUSE"
    assert code in {d["code"] for d in result["decisions"]}
    json.dumps(result, ensure_ascii=False, allow_nan=False)


def test_missing_layer_has_no_silent_fallback():
    result = app.check_prepared(toy_prepared(G=None), toy_card(fallbacks=[]))
    assert result["status"] == "REFUSE"
    assert any("alternative model" in r for r in result["reasons"])


def software_statistics(*args):
    """Labelled fixture for checking status aggregation, not numerical accuracy."""
    return dict(reference_id="software_fixture", training_n=10, n_pcs=2,
                mahalanobis=dict(unit="无量纲", minimum=1., maximum=2., loo_q99=3., outside_count=0))


def test_unverified_orientation_warning_is_preserved(monkeypatch):
    monkeypatch.setattr(app, "_reference_statistics", software_statistics)
    warning = "Allele direction not verified."
    result = app.check_prepared(toy_prepared(warnings=[warning]), toy_card())
    assert result["status"] == "WARN"
    assert warning in result["warnings"]


def test_unspecified_tissue_is_not_inferred_from_genotype(monkeypatch):
    monkeypatch.setattr(app, "_reference_statistics", software_statistics)
    result = app.check_prepared(toy_prepared(tissue="leaf", tissue_explicit=False),
                                toy_card(tissue="mature kernel", bundle_type="kernel", input_layers=["G"]))
    assert result["status"] == "WARN"
    assert "tissue_unconfirmed" in {d["code"] for d in result["decisions"]}
    assert "tissue_mismatch" not in {d["code"] for d in result["decisions"]}


def test_distribution_flags_are_warnings(monkeypatch):
    def statistics(*args):
        result = software_statistics()
        result["mahalanobis"]["outside_count"] = 1
        result["relatedness"] = dict(unit="软件检查", minimum=.1, maximum=.2, loo_q05=.3, outside_count=2)
        return result
    monkeypatch.setattr(app, "_reference_statistics", statistics)
    result = app.check_prepared(toy_prepared(), toy_card())
    assert result["status"] == "WARN"
    codes = {d["code"] for d in result["decisions"]}
    assert {"pc_outlier_T", "pc_outlier_G", "low_relatedness"}.issubset(codes)


def test_unavailable_reference_refuses(monkeypatch):
    def absent(*args):
        raise OSError("Reference file does not exist.")
    monkeypatch.setattr(app, "_reference_statistics", absent)
    result = app.check_prepared(toy_prepared(), toy_card())
    assert result["status"] == "REFUSE"
    assert "reference_error_T" in {d["code"] for d in result["decisions"]}


def test_partial_numeric_missing_is_reported_separately(monkeypatch):
    monkeypatch.setattr(app, "_reference_statistics", software_statistics)
    values = np.ones((2, 4))
    values[0, :3] = np.nan
    result = app.check_prepared(toy_prepared(T=values), toy_card())
    assert result["status"] == "WARN"
    assert result["statistics"]["T"]["coverage_percent"] == 100.
    assert result["statistics"]["T"]["sample_finite_coverage_percent_min"] == 25.
    assert result["statistics"]["T"]["missing_value_count"] == 3


@pytest.mark.parametrize("layers", [[], None, 12, ["unsupported"]])
def test_malformed_model_card_refuses(layers):
    result = app.check_prepared(toy_prepared(), toy_card(input_layers=layers))
    assert result["status"] == "REFUSE"


@pytest.mark.parametrize("name,n", [("leaf_T", 390), ("leaf_G", 1379), ("kernel_G", 1327)])
def test_real_reference_integrity_and_quantiles(name, n):
    reference = app._load_reference(str(app.ROOT / "registry" / "references" / f"{name}.json"))
    assert len(reference["ids"]) == n
    assert reference["pc_covariance"].shape == (10, 10)
    assert np.all(np.isfinite(reference["pc_loo_distances"]))
    assert float(reference["pc_loo_distance99"]) == pytest.approx(np.quantile(reference["pc_loo_distances"], .99), abs=1e-12)
    if name.endswith("G"):
        assert float(reference["loo_maxrel05"]) == pytest.approx(np.quantile(reference["loo_max_relatedness"], .05), abs=1e-12)
    app._load_reference.cache_clear()






def test_real_leaf_g_frozen_grm_probe():
    reference = app._load_reference(str(app.ROOT / "registry/references/leaf_G.json"))
    assert float(reference["gram_probe_max_diff"]) < 2e-6
    app._load_reference.cache_clear()


@pytest.mark.parametrize("name", ["leaf_G", "kernel_G"])
def test_real_g_projection_matches_training_pc_scores(name):
    path = app.ROOT / "registry/references" / f"{name}.json"
    reference = app._load_reference(str(path))
    matrix = reference["G"][:1].astype(float)
    matrix[matrix == int(reference["missing_code"])] = np.nan
    pcs = reference["pc_vectors"][:1] * np.sqrt(reference["pc_eigenvalues"])[None, :]
    expected = app._pc_distance(pcs, reference)[0]
    result = app._reference_statistics(matrix, "G", path)
    assert result["mahalanobis"]["maximum"] == pytest.approx(expected, abs=2e-6)
    assert result["relatedness"]["maximum"] > result["relatedness"]["loo_q05"]
    app._load_reference.cache_clear()


