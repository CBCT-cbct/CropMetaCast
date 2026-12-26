import json
from pathlib import Path
import pytest
import jsonschema
from cropmetacast.config import resolve, REGISTRY_DIR
from cropmetacast.registry import get_card,list_cards,load_bundle,register_bundle,verify_dependencies


def test_every_registered_card_matches_schema():
    schema=json.loads((REGISTRY_DIR/"model_card.schema.json").read_text("utf-8"))
    cards=list_cards()
    assert len([c for c in cards if not c.get("is_fallback")])==81
    assert len([c for c in cards if c.get("is_fallback")])==23
    assert len({c["id"] for c in cards})==len(cards)
    for card in cards:
        jsonschema.validate(card,schema)
        assert card["cv_metrics"]["genetic"]["R2_lo"]<=card["cv_metrics"]["genetic"]["R2_hi"]
        if card.get("is_fallback") or card["bundle_type"] in ("kernel","kernel_fe"):
            assert not card["fallbacks"]
        else:
            assert card["fallbacks"]==[dict(model_id=card["id"][:-3]+"_T",requires_explicit_selection=True)]
        assert resolve(card["bundle_path"]).is_file()


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError,match="not in the model index"):
        get_card("not_a_model")


def test_register_existing_bundle_into_isolated_registry(tmp_path):
    original=list_cards()[0]
    source=tmp_path/"new_card.json"
    source.write_text(json.dumps(original,ensure_ascii=False),encoding="utf-8")
    result=register_bundle(source,tmp_path/"registry")
    assert result["status"]=="OK"
    with pytest.raises(ValueError,match="already in the model index"):
        register_bundle(source,tmp_path/"registry")


def test_altered_dependency_is_rejected(tmp_path):
    source=tmp_path/"corrupt.bin";source.write_bytes(b"labelled software check")
    with pytest.raises(ValueError,match="SHA256"):
        verify_dependencies({"dependencies":[dict(path=str(source),sha256="0"*64)]})


def test_preprocessing_and_source_metrics_are_explicit():
    cards=list_cards()
    for c in cards:
        assert c["bundle_sha256"] in {d["sha256"] for d in c["dependencies"]}
        if c["bundle_type"] not in ("kernel","kernel_fe"):
            t=c["inputs_required"]["T"]
            assert t["n_features"]==39756
            assert t["kallisto_version"]=="0.50.1"
            assert "primary" in t["gene_level_rule"]
        if "G" in c["input_layers"]:
            assert c["inputs_required"]["G"]["n_features"]==90256
        else:
            assert c["is_fallback"] and set(c["inputs_required"])=={"T"}


def test_path_traversal_model_id_rejected(tmp_path):
    card=list_cards()[0];card["id"]="../bad"
    source=tmp_path/"bad.json";source.write_text(json.dumps(card),encoding="utf-8")
    with pytest.raises(ValueError,match="ID"):
        register_bundle(source,tmp_path/"registry")


