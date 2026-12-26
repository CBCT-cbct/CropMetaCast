"""Public contracts on real frozen models and real panel line identifiers."""
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import jsonschema
import numpy as np
import pandas as pd
import pytest

from cropmetacast import tools
from cropmetacast.config import MODELS_DIR, PACKAGE_ROOT, data_dir
from cropmetacast.registry import list_cards


def validate(result):
    schemas = json.loads((PACKAGE_ROOT / "schemas" / "tool_outputs.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(result, schemas[result["tool"]])
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


@pytest.fixture(scope="module")
def real_input(tmp_path_factory):
    if data_dir() is None:
        pytest.skip("line-ID lookup needs the public CUBIC panel matrices (CROPMETACAST_DATA)")
    path = tmp_path_factory.mktemp("tools") / "品系.csv"
    with np.load(MODELS_DIR / "models/maize/leaf_shared/shared_T_training.npz", allow_pickle=True) as z:
        ids = z["ids"][:2].astype(str)
    pd.DataFrame({"line_id": ids}).to_csv(path, index=False, encoding="utf-8-sig")
    return path


@pytest.fixture(scope="module")
def leaf_card():
    return next(c for c in list_cards() if c["bundle_type"] == "leaf_panel")


@pytest.fixture(scope="module")
def successful_prediction(real_input, leaf_card):
    result = validate(tools.predict(str(real_input), leaf_card["id"], str(real_input.parent / "预测.csv"), tissue="leaf"))
    assert result["status"] in {"OK", "WARN"}, result
    return result




def test_real_models_pagination():
    first = validate(tools.list_models(limit=3))
    second = validate(tools.list_models(offset=3, limit=3))
    assert first["total"] >= 28
    assert first["next_offset"] == 3
    assert not ({c["id"] for c in first["models"]} & {c["id"] for c in second["models"]})
    assert validate(tools.list_models(tissue="kernel"))["models"]


def test_real_card_and_inspection(leaf_card, real_input):
    explained = validate(tools.explain_model(leaf_card["id"]))
    assert Path(explained["card_path"]).is_file()
    assert explained["card"]["bundle_sha256"] == leaf_card["bundle_sha256"]
    assert validate(tools.inspect_file(str(real_input)))["status"] != "REFUSE"


def test_check_and_wrong_tissue(leaf_card, real_input):
    checked = validate(tools.check_applicability(str(real_input), leaf_card["id"], tissue="leaf"))
    assert checked["status"] in {"OK", "WARN"}, checked
    wrong = validate(tools.check_applicability(str(real_input), leaf_card["id"], tissue="root"))
    assert wrong["status"] == "REFUSE"


def test_predict_rechecks_and_does_not_write_on_refusal(leaf_card, real_input):
    out = real_input.parent / "must_not_exist.csv"
    result = validate(tools.predict(str(real_input), leaf_card["id"], str(out), tissue="root"))
    assert result["status"] == "REFUSE"
    assert not out.exists()


def test_prediction_has_compact_preview_and_real_provenance(successful_prediction, leaf_card):
    result = successful_prediction
    assert len(result["preview"]) == 2
    assert result["n_samples"] == 2
    table = pd.read_csv(result["result_path"], encoding="utf-8-sig")
    provenance = json.loads(Path(result["provenance_path"]).read_text(encoding="utf-8"))
    assert provenance["artifact_sha256"] == tools.file_sha256(result["result_path"])
    assert provenance["requested_options"]["tissue"] == "leaf"
    assert provenance["effective_input"]["species"] == "Zea mays"
    assert table.model_id.eq(leaf_card["id"]).all()
    assert table.bundle_sha256.eq(leaf_card["bundle_sha256"]).all()
    assert (table.lower_90 <= table.prediction).all()
    assert (table.prediction <= table.upper_90).all()
    assert np.allclose(table.upper_90 - table.lower_90, 2 * leaf_card["conformal"]["q90"], atol=2e-6)
    assert Path(result["result_path"]).read_bytes().startswith(b"\xef\xbb\xbf")


def test_export_preserves_na_like_identifiers_software_check(successful_prediction, tmp_path):
    # Keep real predictions; substitute labels solely to exercise serialization.
    table = pd.read_csv(successful_prediction["result_path"], encoding="utf-8-sig", keep_default_na=False)
    table["sample_id"] = ["NA", "NULL"]
    provenance = json.loads(Path(successful_prediction["provenance_path"]).read_text(encoding="utf-8"))
    source, _ = tools._write_table(table, tmp_path / "labels.csv", provenance)
    exported = validate(tools.export_results(source, str(tmp_path / "labels.xlsx")))
    assert exported["status"] == "OK", exported
    final = validate(tools.export_results(exported["result_path"], str(tmp_path / "labels_back.csv")))
    actual = pd.read_csv(final["result_path"], encoding="utf-8-sig", keep_default_na=False)
    assert actual.sample_id.tolist() == ["NA", "NULL"]


def test_provenance_expands_plink_companions_software_check(tmp_path):
    for suffix in (".bed", ".bim", ".fam"):
        (tmp_path / ("example" + suffix)).write_bytes(suffix.encode("utf-8"))
    sources = tools._input_sources([tmp_path / "example.bed"])
    assert {Path(x["path"]).suffix for x in sources} == {".bed", ".bim", ".fam"}
    assert all(x["sha256"] == tools.file_sha256(x["path"]) for x in sources)


def test_export_roundtrip_and_tamper_detection(successful_prediction):
    source = Path(successful_prediction["result_path"])
    xlsx = validate(tools.export_results(str(source), str(source.with_suffix(".xlsx"))))
    assert xlsx["status"] == "OK", xlsx
    back = validate(tools.export_results(xlsx["result_path"], str(source.parent / "roundtrip.csv")))
    assert back["status"] == "OK"
    a = pd.read_csv(source, encoding="utf-8-sig")
    b = pd.read_csv(back["result_path"], encoding="utf-8-sig")
    pd.testing.assert_frame_equal(a, b)
    modified = Path(back["result_path"])
    modified.write_bytes(modified.read_bytes() + b"\n")
    rejected = validate(tools.export_results(str(modified), str(source.parent / "tampered.xlsx")))
    assert rejected["status"] == "REFUSE"


@pytest.mark.parametrize("function,args", [
    (tools.explain_model, ("does_not_exist",)),
    (tools.inspect_file, ("missing_file.csv",)),
    (tools.check_applicability, ("missing_file.csv", "does_not_exist")),
    (tools.predict, ("missing_file.csv", "does_not_exist")),
    (tools.export_results, ("missing_file.csv", "result.csv")),
    (tools.list_models, (None, None, None, -1)),
])
def test_error_outputs_are_schema_valid(function, args):
    assert validate(function(*args))["status"] == "REFUSE"


def test_kernel_public_prediction(real_input):
    card = next(c for c in list_cards() if c["bundle_type"] == "kernel")
    result = validate(tools.predict(str(real_input), card["id"], str(real_input.parent / "kernel.csv"), tissue="kernel"))
    assert result["status"] in {"OK", "WARN"}, result
    assert result["n_samples"] == 2


def test_cli_list_and_malformed_input(real_input):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join(p for p in (str(PACKAGE_ROOT.parent), os.environ.get("PYTHONPATH", "")) if p))
    completed = subprocess.run([sys.executable, "-B", "-m", "cropmetacast", "models", "list", "--limit", "2"],
                               cwd=PACKAGE_ROOT.parent, env=env, capture_output=True, encoding="utf-8", timeout=60)
    assert completed.returncode == 0, completed.stderr
    assert len(validate(json.loads(completed.stdout))["models"]) == 2
    completed = subprocess.run([sys.executable, "-B", "-m", "cropmetacast", "inspect", "does_not_exist.csv"],
                               cwd=PACKAGE_ROOT.parent, env=env, capture_output=True, encoding="utf-8", timeout=60)
    assert completed.returncode == 2
    validate(json.loads(completed.stdout))
