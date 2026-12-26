"""Rice / canola production models behind the maize tool layer.

Direct predictions come from the production scripts (r33_predict.py, r33c_bundles.py) and the
production stored kernels; registry predictions come from cropmetacast only. Training lines are
passed to the registry as if they were new samples.
"""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from cropmetacast.config import resolve

from cropmetacast import applicability, multispecies as ms, predictor, registry, tools

REPORT_DIR = os.environ.get("R33P_REPORT_DIR")
TOL = 1e-9
EQUALITY, _DIRECT, _MODULES = [], {}, {}


def _module(name, path):
    if name not in _MODULES:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MODULES[name] = module
    return _MODULES[name]


def _sample(per_group=2):
    picked = []
    for species in ("rice", "canola"):
        groups = {}
        for row in sorted(ms.summaries(species), key=lambda r: r["id"]):
            if row["deployable"]:
                groups.setdefault((row["dataset"], row["family"], row["is_fallback"]), []).append(row)
        for key in sorted(groups):
            picked += groups[key][:per_group]
    return sorted(picked, key=lambda r: r["dataset"])


CASES = _sample()


def _first(dataset, family, fallback=False):
    return next(r for r in sorted(ms.summaries(ms.datasets()[dataset]["species"]), key=lambda r: r["id"])
                if r["dataset"] == dataset and r["family"] == family and r["is_fallback"] == fallback)


def _direct_data(dataset):
    if _DIRECT.get("name") != dataset:
        _DIRECT.clear()
        ms.dataset_state.cache_clear()
        d = ms.datasets()[dataset]
        _DIRECT["name"] = dataset
        if d["kind"] == "rice":
            with np.load(resolve(d["files"]["data"]["path"]), allow_pickle=False) as z:
                _DIRECT.update(G=z["G_raw"].astype(float), K_G=z["K_G"],
                               T=z["T_raw"].astype(float) if "T_raw" in z.files else None,
                               K_T=z["K_T"] if "K_T" in z.files else None)
        else:
            _DIRECT.update(G=np.load(resolve(d["files"]["shared_G"]["path"]))["G"],
                           T=np.load(resolve(d["files"]["shared_T"]["path"]))["T"], cache={})
    return _DIRECT






@pytest.fixture(scope="module", autouse=True)
def _write_reports():
    yield
    if REPORT_DIR and EQUALITY:
        Path(REPORT_DIR).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(EQUALITY).to_csv(Path(REPORT_DIR) / "equality_report.csv", index=False, encoding="utf-8-sig")


# ------------------------------------------------------------------ registry and species field
def test_maize_registry_unchanged_and_defaults_to_maize():
    cards = registry.list_cards()
    assert len(cards) == 104 and len(registry.list_cards("maize")) == 104
    assert {registry.card_species(c) for c in cards} == {"maize"}
    assert not any(c.get("bundle_type") == "production" for c in cards)
    with pytest.raises(ValueError):
        registry.get_card("no_such_model")


def test_species_registries_are_complete():
    rice, canola = ms.summaries("rice"), ms.summaries("canola")
    assert len([r for r in rice if not r["is_fallback"]]) == 2360 and len(canola) == 168
    assert len([r for r in rice if r["is_fallback"]]) == 642          # PlantMPA v1.0: 7 fallbacks dropped
    # PlantMPA v1.0: 440 Rice210 metabolites select LIN-GT; all carry their component parameters.
    assert len([r for r in rice if not r["deployable"]]) == 0
    assert len([r for r in rice if r["dataset"] == "Rice210" and r["family"] == "LIN-GT" and r["deployable"]]) == 440
    assert len([r for r in rice + canola if r["deployable"] and not r["is_fallback"]]) == 2528
    required = {"id", "species", "species_key", "dataset", "tissue", "selected_family", "input_layers", "bundle_type",
                "bundle_path", "bundle_sha256", "dependencies", "deployable", "applicability_thresholds"}
    for species, rows in (("rice", rice), ("canola", canola)):
        for card in registry.list_cards(species):
            assert required <= set(card) and registry.card_species(card) == species
            assert card["bundle_type"] == "production"
            if not card.get("is_fallback"):
                assert card["conformal"]["q90"] >= 0 and {"random", "genetic"} <= set(card["cv_metrics"])


def test_every_r33_dependency_is_hash_pinned_and_verified():
    for species in ("rice", "canola"):
        for card in registry.list_cards(species):
            registry.verify_dependencies(card)
    card = registry.get_card(CASES[0]["id"])
    with pytest.raises(ValueError):
        registry.verify_dependencies(dict(card, bundle_sha256="0" * 64))


# ------------------------------------------------------------------ registry == direct bundle




# ------------------------------------------------------------------ Rice210 G+T (LIN-GT) re-export
def _lingt_rows():
    return [r for r in sorted(ms.summaries("rice"), key=lambda r: r["id"])
            if r["dataset"] == "Rice210" and r["family"] == "LIN-GT"]




def _lingt_sample():
    """First two models plus the first of each weight pattern: both components used, G weight zero,
    and both weights zero (the stack then returns its intercept for every line)."""
    rows = _lingt_rows()
    picked, seen = rows[:2], set()
    for row in rows:
        with np.load(resolve(registry.get_card(row["id"])["bundle_path"]), allow_pickle=False) as z:
            wT, wG = float(z["wT"]), float(z["wG"])
        kind = "both" if wT > 0 and wG > 0 else "T_only" if wT > 0 else "G_only" if wG > 0 else "intercept_only"
        if kind not in seen:
            seen.add(kind)
            picked.append(row)
    return list({r["id"]: r for r in picked}.values())


def test_rice210_lingt_models_are_all_registered_deployable_and_load():
    rows = _lingt_rows()
    assert len(rows) == 440 and all(r["deployable"] for r in rows)
    reference = ms.datasets()["Rice210"]["files"]["LINGT"]
    ids = ms.model_feature_ids("Rice210")
    assert ids["G"].shape == (1619,) and ids["T"].shape == (24994,)
    assert len(set(ids["G"].tolist())) == 1619 and len(set(ids["T"].tolist())) == 24994
    for row in rows:
        card = registry.get_card(row["id"])
        assert card["deployable"] is True and "undeployable_reason" not in card
        assert card["input_layers"] == ["G", "T"] and card["selected_family"] == "LIN-GT"
        assert reference in card["dependencies"] and card["bundle_sha256"] == row["bundle_sha256"]
    for row in _lingt_sample():
        card = registry.get_card(row["id"])
        registry.verify_dependencies(card)
        bundle = registry.load_bundle(card)
        assert {"wT", "wG", "b0", "component_G", "component_T", "interval"} <= set(bundle)
        assert bundle["component_G"]["alpha"].shape == (210,) and bundle["component_T"]["dual"].shape == (210,)
        assert np.isfinite(bundle["component_G"]["alpha"]).all() and np.isfinite(bundle["component_T"]["dual"]).all()
        assert float(bundle["wT"]) >= 0 and float(bundle["wG"]) >= 0 and float(bundle["component_T"]["frac"]) > 0
        assert float(bundle["interval"]["level"]) == 0.9
        assert float(bundle["interval"]["q90"]) == pytest.approx(card["conformal"]["q90"], rel=1e-12)






def test_rice210_lingt_wrong_feature_order_is_rejected(tmp_path):
    row = _lingt_sample()[0]
    card = registry.get_card(row["id"])
    state, ids = ms.dataset_state("Rice210"), ms.model_feature_ids("Rice210")
    G, T = state["G"][:3], state["T"][:3]
    swapped_t = ids["T"].copy()
    swapped_t[[0, 1]] = swapped_t[[1, 0]]
    reversed_g = ids["G"][::-1].copy()
    renamed_t = ids["T"].copy()
    renamed_t[7] = "not_a_probe_at"
    for bad, text in ((dict(T=swapped_t), "order"), (dict(G=reversed_g), "order"), (dict(T=renamed_t), "index"),
                      (dict(T=ids["T"][:-1]), "count")):
        with pytest.raises(ValueError, match=text):
            predictor.predict_arrays(card, T=T, G=G, mode="G+T", feature_ids=bad)
    with pytest.raises(ValueError, match="24994"):
        predictor.predict_arrays(card, T=T[:, :-1], G=G, mode="G+T")
    with pytest.raises(ValueError, match="1619"):
        predictor.predict_arrays(card, T=T, G=G[:, ::-1][:, :100], mode="G+T")
    # through the public tool: columns and identifiers both permuted -> refused, nothing written
    order = np.arange(T.shape[1])
    order[[0, 1]] = order[[1, 0]]
    path = _npz(tmp_path, "shuffled", G=G, T=T[:, order], g_ids=ids["G"], t_ids=ids["T"][order], species="rice",
                tissue="flag leaf", dataset="Rice210", t_platform="rice210_affymetrix_24994probe")
    out = tmp_path / "no.csv"
    refused = tools.predict(str(path), row["id"], out=str(out))
    assert refused["status"] == "REFUSE" and "order" in refused["message"] and not out.exists()
    assert tools.check_applicability(str(path), row["id"])["status"] == "REFUSE"
    # the same identifier check protects the other Rice210 models
    enet = registry.get_card(_first("Rice210", "ENET")["id"])
    with pytest.raises(ValueError, match="order"):
        predictor.predict_arrays(enet, T=T, G=G, mode="G+T", feature_ids=dict(T=swapped_t))
    assert predictor.predict_arrays(card, T=T, G=G, mode="G+T", feature_ids=dict(G=ids["G"], T=ids["T"]))["deployable"]


# ------------------------------------------------------------------ models that are not predictable
# Since PlantMPA v1.0: not predictable = random-split cross-validated R2 <= 0 (182 final models, 152 Rice210 G-only backup models).
NO_SIGNAL_EXPECTED = {("HZAU_grain", "ENET"): 3, ("HZAU_grain", "KRR"): 66, ("HZAU_leaf", "ENET"): 3, ("HZAU_leaf", "KRR"): 33,
                      ("IPK", "KRR"): 5, ("IPK", "LIN-GT"): 5, ("RIPR_leaf", "ENET"): 1, ("RIPR_leaf", "LIN-GT"): 1,
                      ("Rice210", "ENET"): 1, ("Rice210", "KRR"): 12, ("Rice210", "LIN-GT"): 50, ("Rice210", "WK"): 2}
CONSTANT_EXPECTED = {"Rice210": 19, "HZAU_leaf": 3, "HZAU_grain": 2, "IPK": 2}


def _no_signal_rows():
    return [r for species in ("rice", "canola") for r in sorted(ms.summaries(species), key=lambda r: r["id"])
            if r.get("no_predictive_signal")]


def _no_signal_sample():
    picked = {}
    for row in _no_signal_rows():
        picked.setdefault(row["dataset"], row)
    return list(picked.values())


def test_models_without_predictive_signal_are_marked_and_counted():
    rows = _no_signal_rows()
    counts, n_fallback = {}, 0
    for row in rows:
        if row["is_fallback"]:
            n_fallback += 1
            continue
        counts[(row["dataset"], row["family"])] = counts.get((row["dataset"], row["family"]), 0) + 1
    assert counts == NO_SIGNAL_EXPECTED and sum(counts.values()) == 182 and n_fallback == 152
    primary = [r for species in ("rice", "canola") for r in ms.summaries(species) if not r["is_fallback"]]
    assert len(primary) == 2528 and len([r for r in primary if not r.get("no_predictive_signal")]) == 2346
    assert ms.list_models("rice", predictive_signal=False)["total"] == 322
    assert ms.list_models("canola", predictive_signal=False)["total"] == 12
    constant = {}
    for species in ("rice", "canola"):
        for card in registry.list_cards(species):
            check = card["signal_check"]
            assert check["statistic"] == "cv_metrics.random.R2" and check["threshold"] == 0.0
            assert check["value"] == card["cv_metrics"]["random"]["R2"]
            assert card["no_predictive_signal"] is (card["cv_metrics"]["random"]["R2"] <= 0)
            is_constant = check["constant_prediction_check"]["is_constant"]
            if card["no_predictive_signal"]:
                detail = card["no_predictive_signal_detail"]
                assert detail["flag"] == ms.NO_SIGNAL_FLAG and np.isfinite(detail["training_mean"])
                assert detail["constant_prediction"] is is_constant
                if is_constant:
                    constant[card["dataset"]] = constant.get(card["dataset"], 0) + 1
            else:
                assert "no_predictive_signal_detail" not in card and not is_constant
    # every model whose output does not vary with the input is also flagged by the cross-validation rule
    assert constant == CONSTANT_EXPECTED


@pytest.mark.parametrize("row", _no_signal_sample(), ids=lambda r: r["id"])
def test_model_without_predictive_signal_returns_training_mean_with_flag(row):
    card = registry.get_card(row["id"])
    d = ms.datasets()[row["dataset"]]
    state = ms.dataset_state(row["dataset"])
    layers = card["input_layers"]
    mode = "G+T" if "T" in layers else "G"
    G, T = state["G"][::7], state["T"][::7] if "T" in layers else None
    result = predictor.predict_arrays(card, T=T, G=G, mode=mode)
    mean = card["no_predictive_signal_detail"]["training_mean"]
    assert result["no_predictive_signal"] is True and result["flag"] == "not_predictable_from_provided_layers"
    assert "not predictable" in result["message"].lower() and result["component_names"] == ["training_mean"]
    assert result["prediction"].shape == (len(G),) and np.all(result["prediction"] == mean)
    if d["kind"] == "rice":
        with np.load(resolve(d["files"]["data"]["path"]), allow_pickle=True) as z:
            y = z["Y"][:, [str(x) for x in z["targets"]].index(row["target"])]
        assert abs(mean - float(np.nanmean(y))) <= 1e-9 * max(1.0, abs(mean))
    # with the mark switched off the fitted model is used; a model flagged as constant gives one value for every line
    fitted = predictor.predict_arrays(dict(card, no_predictive_signal=False), T=T, G=G, mode=mode)
    assert fitted["no_predictive_signal"] is False and np.isfinite(fitted["prediction"]).all()
    if card["no_predictive_signal_detail"]["constant_prediction"]:
        assert np.ptp(fitted["prediction"]) <= 1e-6 * max(1.0, abs(mean))
    # input checks still apply
    with pytest.raises(ValueError):
        predictor.predict_arrays(card, T=T, G=G[:, :-1], mode=mode)
    checked = applicability.check_prepared(_prep(row["dataset"]), card)
    assert checked["status"] == "WARN" and _codes(checked)["no_predictive_signal"] == "WARN"
    assert checked["no_predictive_signal"] is True and checked["prediction_flag"] == ms.NO_SIGNAL_FLAG


def test_tool_output_flags_model_without_predictive_signal(tmp_path):
    row = next(r for r in _no_signal_rows() if r["dataset"] == "Rice210")
    card = registry.get_card(row["id"])
    state, ids = ms.dataset_state("Rice210"), ms.model_feature_ids("Rice210")
    path = _npz(tmp_path, "rice210_flat", G=state["G"][:4], T=state["T"][:4], g_ids=ids["G"], t_ids=ids["T"],
                samples=np.array(["a", "b", "c", "d"]), species="rice", tissue="flag leaf", dataset="Rice210",
                t_platform="rice210_affymetrix_24994probe")
    out = tmp_path / "flat.csv"
    result = tools.predict(str(path), row["id"], out=str(out))
    assert result["status"] == "WARN" and result["predictive_signal"] is False, result
    assert result["prediction_flag"] == "not_predictable_from_provided_layers"
    assert "not predictable" in result["message"].lower() and "training-population mean" in result["message"]
    assert any("not predictable" in w.lower() for w in result["warnings"])
    table = pd.read_csv(out, encoding="utf-8-sig")
    mean = card["no_predictive_signal_detail"]["training_mean"]
    assert (table.prediction_flag == "not_predictable_from_provided_layers").all()
    assert np.allclose(table.prediction, mean, atol=1e-6) and table.prediction.nunique() == 1
    assert np.allclose(table.upper_90 - table.lower_90, 2 * card["conformal"]["q90"], atol=1e-5)
    provenance = json.loads(Path(result["provenance_path"]).read_text(encoding="utf-8"))
    assert provenance["predictive_signal"] is False and provenance["prediction_flag"] == result["prediction_flag"]
    # a model with signal carries no such flag
    good = next(r for r in _lingt_rows() if not r.get("no_predictive_signal"))
    normal = tools.predict(str(path), good["id"], out=str(tmp_path / "good.csv"))
    assert normal["status"] == "OK" and "predictive_signal" not in normal and "prediction_flag" not in normal
    assert "prediction_flag" not in pd.read_csv(tmp_path / "good.csv", encoding="utf-8-sig").columns


# ------------------------------------------------------------------ recognition fixtures
def _npz(tmp_path, name, **arrays):
    path = tmp_path / f"{name}.npz"
    np.savez(path, **{k: np.asarray(v) for k, v in arrays.items()})
    return path


RECOGNITION = [
    ("rice_hzau_G", dict(G=(2, 63582)), "rice_hzau_geno529_63582snp", "rice", None),
    ("rice_hzau_G_declared", dict(G=(2, 63582), dataset="HZAU_leaf"), "rice_hzau_geno529_63582snp", "rice", "HZAU_leaf"),
    ("rice210_G", dict(G=(2, 1619)), "rice210_ril_1619marker_grid", "rice", "Rice210"),
    ("rice210_T", dict(T=(2, 24994)), "rice210_affymetrix_24994probe", "rice", "Rice210"),
    ("rice210_GT", dict(G=(2, 1619), T=(2, 24994)), "rice210_ril_1619marker_grid+rice210_affymetrix_24994probe", "rice", "Rice210"),
    ("ipk_G", dict(G=(2, 12546)), "ipk_array_12546snp", "canola", "IPK"),
    ("ipk_T", dict(T=(2, 19479)), "ipk_transcript_19479", "canola", "IPK"),
    ("ripr_T", dict(T=(2, 116098)), "ripr_darmor_cab_116098gene", "canola", "RIPR_leaf"),
    ("ripr_rnaseq_G", dict(G=(2, 353955), g_source=ms.RNASEQ_SOURCE), "ripr_rnaseq_353955snp", "canola", "RIPR_leaf"),
]


@pytest.mark.parametrize("name,spec,input_type,species,dataset", RECOGNITION, ids=[r[0] for r in RECOGNITION])
def test_new_input_types_are_recognised(tmp_path, name, spec, input_type, species, dataset):
    arrays = {k: np.zeros(v) if isinstance(v, tuple) else v for k, v in spec.items()}
    result = tools.inspect_file(str(_npz(tmp_path, name, **arrays)))
    assert result["tool"] == "inspect_file" and result["status"] == "OK" and result["recognized"]
    assert result["input_type"] == input_type and result["species"] == species and result["dataset"] == dataset
    assert result["id_verified"] is False and result["n_samples"] == 2
    if name == "rice_hzau_G":
        assert result["dataset_candidates"] == ["HZAU_grain", "HZAU_leaf"]
    if name == "ripr_rnaseq_G":
        assert result["genotype_source"] == "rnaseq_snp_calls"


def test_recognition_flags_undeclared_ripr_genotype_and_mixed_or_foreign_files(tmp_path):
    undeclared = ms.recognize_input(_npz(tmp_path, "ripr_plain", G=np.zeros((2, 353955))))
    assert undeclared["genotype_source"] == "genotype_source_undeclared"
    mixed = ms.recognize_input(_npz(tmp_path, "mixed", G=np.zeros((2, 1619)), T=np.zeros((2, 19479))))
    assert mixed["status"] == "REFUSE" and not mixed["recognized"]
    assert ms.recognize_input(_npz(tmp_path, "other", G=np.zeros((2, 100)))) is None


# ------------------------------------------------------------------ input checks
def _codes(result):
    return {d["code"]: d["status"] for d in result["decisions"]}


def _prep(dataset, n=3, **override):
    state, d = ms.dataset_state(dataset), ms.datasets()[dataset]
    prepared = dict(species=d["species"], tissue=d["tissue"], tissue_explicit=True, G=state["G"][:n], coverage_g=1.0,
                    samples=[f"s{i}" for i in range(n)], warnings=[])
    if "T" in d["layers"]:
        prepared.update(T=state["T"][:n], coverage_t=1.0, t_platform=d["platform"]["T"])
    if d.get("g_source_required"):
        prepared["g_source"] = d["g_source_required"]
    prepared.update(override)
    return prepared


@pytest.mark.parametrize("dataset,family", [("Rice210", "ENET"), ("HZAU_leaf", "LIN-G"), ("HZAU_grain", "KRR"),
                                            ("IPK", "LIN-GT"), ("RIPR_leaf", "LIN-GT")])
def test_training_lines_with_declared_matching_inputs_pass(dataset, family):
    card = registry.get_card(_first(dataset, family)["id"])
    result = applicability.check_prepared(_prep(dataset), card)
    assert result["status"] == "OK", result["reasons"]
    assert result["statistics"]["G"]["relatedness"]["outside_count"] == 0


@pytest.mark.parametrize("coverage,status", [(0.89, "REFUSE"), (0.90, "WARN"), (0.979, "WARN"), (0.98, "OK")])
def test_genotype_coverage_rule(coverage, status):
    card = registry.get_card(_first("HZAU_leaf", "LIN-G")["id"])
    result = applicability.check_prepared(_prep("HZAU_leaf", coverage_g=coverage), card)
    assert _codes(result)["coverage_G"] == status and result["status"] == status


@pytest.mark.parametrize("override,code", [
    (dict(coverage_t=0.89), "coverage_T"),
    (dict(t_platform="rice_rnaseq_msu7"), "platform_mismatch_T"),
    (dict(t_platform=None), "platform_mismatch_T"),
    (dict(tissue="grain"), "tissue_mismatch"),
    (dict(tissue=None, tissue_explicit=False), "tissue_undeclared_T"),
    (dict(T=None), "missing_T"),
])
def test_transcriptome_rules_refuse_and_offer_explicit_genotype_fallback(override, code):
    row = _first("Rice210", "ENET")
    result = applicability.check_prepared(_prep("Rice210", **override), registry.get_card(row["id"]))
    assert result["status"] == "REFUSE" and _codes(result)[code] == "REFUSE"
    fallback = result["recommended_fallback"]
    assert fallback["model_id"] == row["id"] + "_G_only" and fallback["requires_explicit_selection"] is True
    checked = applicability.check_prepared(_prep("Rice210", T=None), registry.get_card(fallback["model_id"]))
    assert checked["status"] == "WARN" and "genotype_only_fallback" in _codes(checked)


def test_transcriptome_refusal_without_usable_genotype_has_no_fallback():
    card = registry.get_card(_first("Rice210", "ENET")["id"])
    for override in (dict(coverage_t=0.5, G=None), dict(coverage_t=0.5, coverage_g=0.5)):
        result = applicability.check_prepared(_prep("Rice210", **override), card)
        assert result["status"] == "REFUSE" and "recommended_fallback" not in result
        assert result["fallback_unavailable_reason"]


def test_canola_transcriptome_refusal_reports_that_no_genotype_only_model_exists():
    card = registry.get_card(_first("IPK", "WK")["id"])
    result = applicability.check_prepared(_prep("IPK", coverage_t=0.5), card)
    assert result["status"] == "REFUSE" and "recommended_fallback" not in result
    assert "genotype-only" in result["fallback_unavailable_reason"]


@pytest.mark.parametrize("source,refused", [(None, True), ("snp_array", True), (ms.RNASEQ_SOURCE, False)])
def test_ripr_genotype_requires_rnaseq_calls_on_the_same_snp_set(source, refused):
    card = registry.get_card(_first("RIPR_leaf", "LIN-GT")["id"])
    result = applicability.check_prepared(_prep("RIPR_leaf", g_source=source), card)
    assert ("g_source_not_rnaseq" in _codes(result)) == refused
    assert (result["status"] == "REFUSE") == refused


def test_line_outside_training_population_is_flagged():
    card = registry.get_card(_first("HZAU_leaf", "LIN-G")["id"])
    state = ms.dataset_state("HZAU_leaf")
    outsider = np.random.default_rng(20261117).integers(0, 3, size=(1, state["G"].shape[1])).astype(float)
    result = applicability.check_prepared(_prep("HZAU_leaf", n=1, G=outsider, tissue=None, tissue_explicit=False), card)
    codes = _codes(result)
    assert result["status"] == "WARN" and codes["outside_training_population"] == "WARN"
    assert codes["tissue_unconfirmed"] == "WARN"
    assert result["statistics"]["G"]["relatedness"]["outside_count"] == 1


def test_species_mismatch_is_refused():
    card = registry.get_card(_first("HZAU_leaf", "LIN-G")["id"])
    for species in ("maize", "Brassica napus"):
        result = applicability.check_prepared(_prep("HZAU_leaf", species=species), card)
        assert result["status"] == "REFUSE" and _codes(result)["species_mismatch"] == "REFUSE"


# ------------------------------------------------------------------ public tools end to end
def test_tools_predict_writes_intervals_and_refuses_bad_transcriptome(tmp_path):
    row = _first("HZAU_grain", "LIN-G")
    card = registry.get_card(row["id"])
    state = ms.dataset_state("HZAU_grain")
    G = state["G"][:3]
    path = _npz(tmp_path, "grain", G=G, g_present=np.ones(G.shape[1], bool), samples=np.array(["a", "b", "c"]),
                species="rice", tissue="grain", dataset="HZAU_grain")
    assert tools.check_applicability(str(path), row["id"])["status"] == "OK"
    out = tmp_path / "pred.csv"
    result = tools.predict(str(path), row["id"], out=str(out))
    assert result["status"] == "OK" and result["interval_status"] == "available", result
    table = pd.read_csv(out, encoding="utf-8-sig")
    want = predictor.predict_arrays(card, G=G, mode="G")["prediction"]
    assert np.allclose(table.prediction, want, atol=1e-6)
    assert np.allclose(table.upper_90 - table.lower_90, 2 * card["conformal"]["q90"], atol=1e-5)

    enet = _first("Rice210", "ENET")
    state = ms.dataset_state("Rice210")
    bad = _npz(tmp_path, "rice210", G=state["G"][:2], T=state["T"][:2], species="rice", tissue="leaf", dataset="Rice210",
               t_platform="rice210_affymetrix_24994probe")
    refused = tools.predict(str(bad), enet["id"], out=str(tmp_path / "no.csv"))
    assert refused["status"] == "REFUSE" and not (tmp_path / "no.csv").exists()
    assert refused["recommended_fallback"]["model_id"] == enet["id"] + "_G_only"
    g_only = _npz(tmp_path, "rice210_g", G=state["G"][:2], species="rice", tissue="flag leaf", dataset="Rice210")
    fallback = tools.predict(str(g_only), enet["id"] + "_G_only", out=str(tmp_path / "fallback.csv"))
    # PlantMPA v1.0: G-only fallbacks have their own cross-validated accuracy and 90% interval
    assert fallback["status"] == "WARN" and fallback["interval_status"] == "available", fallback


# ------------------------------------------------------------------ interval coverage


# ------------------------------------------------------------------ predict-all (PlantMPA v1.0)
def test_predict_all_equals_single_model_exports(tmp_path):
    state, ids = ms.dataset_state("Rice210"), ms.model_feature_ids("Rice210")
    path = _npz(tmp_path, "rice210_all", G=state["G"][:5], T=state["T"][:5], g_ids=ids["G"], t_ids=ids["T"],
                samples=np.array(["a", "b", "c", "d", "e"]), species="rice", tissue="flag leaf", dataset="Rice210",
                t_platform="rice210_affymetrix_24994probe")
    res = tools.predict_all(str(path), "Rice210", out=str(tmp_path / "all"))
    assert res["status"] == "WARN" and res["n_models"] == 683 and res["n_predicted"] == 683 and res["n_refused"] == 0, res
    assert res["n_no_predictive_signal"] == 65 and any("not predictable" in w for w in res["warnings"])
    again = tools.predict_all(str(path), "Rice210", out=str(tmp_path / "all"))   # an existing export is never overwritten
    assert again["status"] == "REFUSE" and "already holds" in again["message"], again
    missing = tools.predict_all(str(tmp_path / "no_such_input.npz"), "Rice210", out=str(tmp_path / "missing"))
    assert missing["status"] == "REFUSE" and not (tmp_path / "missing").exists(), missing   # nothing written for a missing input
    as_dir = tools.predict_all(str(tmp_path), "Rice210", out=str(tmp_path / "from_dir"))            # a folder is not an input file
    assert as_dir["status"] == "REFUSE" and not (tmp_path / "from_dir").exists(), as_dir
    (tmp_path / "set.bed").write_bytes(b"x")                                                          # PLINK set without .bim/.fam
    assert tools._missing_inputs([str(tmp_path / "set.bed")]) == [str(tmp_path / "set.bim"), str(tmp_path / "set.fam")]
    assert tools._model_family({"bundle_type": "kernel"}) == "stack of GBLUP and Gaussian-kernel regression"
    assert tools._model_family({"bundle_type": "kernel_fe"}).endswith("lead-marker fixed effects")
    assert tools._model_family({"bundle_type": "leaf_panel", "selected_family": None, "model_label": "Default G+T model"}) == "Default G+T model"
    tables = {k: pd.read_csv(res["paths"][k], index_col=0, encoding="utf-8-sig") for k in ("predictions", "lower_90", "upper_90")}
    models = pd.read_csv(res["paths"]["models"], encoding="utf-8-sig")
    assert res["n_warn"] == int((models.status == "WARN").sum())
    assert tables["predictions"].shape == (5, 683) and list(tables["predictions"].index) == ["a", "b", "c", "d", "e"]
    assert int(models.no_predictive_signal.sum()) == 65 and (models.interval_status == "available").all()
    assert models.selected_family.notna().all()
    picked = list(models.groupby("selected_family").model_id.first()) + [models.loc[models.no_predictive_signal, "model_id"].iloc[0]]
    for mid in picked:
        single = tools.predict(str(path), mid, out=str(tmp_path / f"{mid}.csv"))
        table = pd.read_csv(single["result_path"], encoding="utf-8-sig")
        for k, col in (("predictions", "prediction"), ("lower_90", "lower_90"), ("upper_90", "upper_90")):
            assert np.allclose(tables[k][mid].to_numpy(float), table[col].to_numpy(float), rtol=0, atol=2e-6), (mid, k)
    with_fallbacks = tools.predict_all(str(path), "Rice210", out=str(tmp_path / "all_fb"), include_fallbacks=True)
    assert with_fallbacks["n_models"] == 683 + 642 and with_fallbacks["n_predicted"] == 683 + 642
