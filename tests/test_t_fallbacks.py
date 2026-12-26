"""Real frozen-data regression cases; new names are software fixture labels."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import jsonschema
from cropmetacast import tools
from cropmetacast.applicability import check_prepared
from cropmetacast.config import REGISTRY_DIR, resolve
from cropmetacast.conversion import prepare_input
from cropmetacast.predictor import predict_arrays
from cropmetacast.registry import get_card, list_cards, sha256
from test_tools import validate

FALLBACK_IDS = [c["id"] for c in list_cards() if c.get("is_fallback")]
LIMITATION = "Transcriptome-only backup model for lines without genotypes; its accuracy is lower than that of the G+T model."


@pytest.fixture(scope="module")
def kept_tpm(tmp_path_factory):
    card = get_card("CUBIC_leaf_Glucose_GT")
    with np.load(resolve(card["shared_T_path"])) as z:
        keep = z["keep"]
        names = z["gene_names"][keep].astype(str)
        logt = z["X"][:3].astype(float) * z["scale"][keep] + z["mean"][keep]
    assert len(names) == 23964
    # Numerical reconstruction can undershoot zero because X is saved float32.
    tpm = np.maximum(np.expm1(logt), 0)
    frame = pd.DataFrame(tpm.T, index=names, columns=["NEW_LINE_A", "NEW_LINE_B", "NEW_LINE_C"])
    path = tmp_path_factory.mktemp("kept_tpm") / "leaf_TPM.csv"
    frame.to_csv(path, index_label="gene_id", encoding="utf-8-sig")
    return path


def test_23964_gene_new_lines_have_full_used_coverage_without_spurious_missing(kept_tpm):
    result = validate(tools.check_applicability(str(kept_tpm), "CUBIC_leaf_Glucose_GT"))
    assert result["status"] == "REFUSE"
    stats = result["statistics"]["T"]
    assert stats["coverage_percent"] == 100
    assert stats["coverage_basis"] == "model_used_genes"
    assert stats["feature_count"] == 23964 and stats["full_universe_feature_count"] == 39756
    assert stats["full_universe_coverage_percent"] == round(100 * 23964 / 39756, 2)
    assert stats["missing_value_count"] == 0
    assert stats["sample_finite_coverage_percent_min"] == 100
    assert not any("missing values" in w for w in result["warnings"])
    assert {d["code"] for d in result["decisions"] if d["status"] == "REFUSE"} == {"missing_G"}
    recommendation = result["recommended_fallback"]
    assert recommendation["model_id"] == "CUBIC_leaf_Glucose_T"
    assert recommendation["requires_explicit_selection"] is True
    for scheme in ["random", "genetic"]:
        expected = get_card(recommendation["model_id"])["cv_metrics"][scheme]
        for key in ["R2", "R2_lo", "R2_hi"]:
            assert recommendation["metrics"][scheme][key] == round(expected[key], 6)


def test_real_missing_kept_values_still_warn_and_unused_values_do_not(kept_tpm):
    card = get_card("CUBIC_leaf_Glucose_T")
    prepared = prepare_input(kept_tpm, card, tissue="leaf")
    kept = np.flatnonzero(prepared["T_feature_mask"])
    prepared["T"][0, kept[:2]] = np.nan
    result = check_prepared(prepared, card)
    assert result["statistics"]["T"]["missing_value_count"] == 2
    assert "numeric_missing_T" in {d["code"] for d in result["decisions"]}
    prepared["T"][0, kept] = np.nan
    result = check_prepared(prepared, card)
    assert result["status"] == "REFUSE" and "empty_sample_T" in {d["code"] for d in result["decisions"]}


def test_missing_kept_gene_reduces_feature_coverage(kept_tpm, tmp_path):
    frame = pd.read_csv(kept_tpm, index_col=0)
    path = tmp_path / "missing_used.csv"
    frame.iloc[1:].to_csv(path, encoding="utf-8-sig")
    prepared = prepare_input(path, get_card("CUBIC_leaf_Glucose_T"), value_type="TPM")
    assert prepared["coverage_t"] == (23964 - 1) / 23964
    assert check_prepared(prepared, get_card("CUBIC_leaf_Glucose_T"))["statistics"]["T"]["missing_value_count"] == 3


def test_parent_predict_never_silently_switches_and_explicit_fallback_runs(kept_tpm, tmp_path):
    parent_out = tmp_path / "parent.csv"
    refused = validate(tools.predict(str(kept_tpm), "CUBIC_leaf_Glucose_GT", str(parent_out), tissue="leaf"))
    assert refused["status"] == "REFUSE" and not parent_out.exists()
    assert refused["recommended_fallback"]["model_id"] == "CUBIC_leaf_Glucose_T"
    result = validate(tools.predict(str(kept_tpm), "CUBIC_leaf_Glucose_T", str(tmp_path / "fallback.csv"), tissue="leaf"))
    assert result["status"] == "WARN", result
    assert LIMITATION in result["warnings"]
    assert result["interval_status"] == "unavailable"
    assert result["interval_level"] is None and result["empirical_coverage"] is None
    assert all(p["lower_90"] is None and p["upper_90"] is None for p in result["preview"])
    table = pd.read_csv(result["result_path"])
    assert table.model_id.eq("CUBIC_leaf_Glucose_T").all() and table.prediction.notna().all()
    assert table.lower_90.isna().all() and table.upper_90.isna().all()
    provenance = json.loads(Path(result["provenance_path"]).read_text("utf-8"))
    assert provenance["mode"] == "T" and provenance["conformal"] is None
    assert provenance["effective_input"]["coverage_t"] == 1 and provenance["effective_input"]["coverage_g"] is None
    validate(tools.export_results(result["result_path"], str(tmp_path / "fallback.xlsx")))


def test_list_models_and_cards_label_all_fallbacks():
    result = validate(tools.list_models(tissue="leaf", limit=100))
    models = [c for c in result["models"] if c["is_fallback"]]
    assert len(models) == 23
    for model in models:
        assert model["input_layers"] == ["T"] and "backup" in model["model_label"].lower()
        assert model["fallback_for"][:-3] + "_T" == model["id"]
        explained = validate(tools.explain_model(model["id"]))["card"]
        assert explained["is_fallback"] and LIMITATION in explained["limitations"]
        assert explained["training_n"] == {"T": 390}
    assert not any(c["is_fallback"] for c in validate(tools.list_models(tissue="kernel", limit=100))["models"])






@pytest.mark.parametrize("mutation", ["missing_metrics", "bad_ci", "implicit", "bad_coverage"])
def test_schema_rejects_invalid_new_fields(kept_tpm, mutation):
    value = tools.check_applicability(str(kept_tpm), "CUBIC_leaf_Glucose_GT")
    if mutation == "missing_metrics":
        del value["recommended_fallback"]["metrics"]["genetic"]
    elif mutation == "bad_ci":
        value["recommended_fallback"]["metrics"]["genetic"]["R2_lo"] = "invented"
    elif mutation == "implicit":
        value["recommended_fallback"]["requires_explicit_selection"] = False
    else:
        value["statistics"]["T"]["coverage_basis"] = "all_transcripts"
    with pytest.raises(jsonschema.ValidationError):
        validate(value)


def test_card_schema_rejects_fallback_with_inherited_GT_interval():
    card = get_card("CUBIC_leaf_Glucose_T")
    card["conformal"] = get_card("CUBIC_leaf_Glucose_GT")["conformal"]
    schema = json.loads((REGISTRY_DIR / "model_card.schema.json").read_text("utf-8"))
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(card, schema)
