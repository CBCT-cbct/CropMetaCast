"""Regression against the deployed tool layer (PlantMPA v1.0).

tests/data/expected_predictions.npz holds predictions for all 104 maize cards and up to three rice/canola
models of every dataset x family x fallback x no-signal stratum of the final model set, each for the first 12
training lines. They were computed with the code of the initial tool layer on the same fitted models (the
next development build gives the same values; maximum difference recorded in RERUN_CHECKS), except the one
fixed-effect kernel model (bundle type kernel_fe, added after the initial development build), whose values are the in-sample
predictions stored in its own bundle. Inputs are rebuilt here from the models record, so the test checks
both the parameter files and the code path.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from cropmetacast import multispecies as ms, predictor, registry
from cropmetacast.config import MODELS_DIR, REGISTRY_DIR

EXPECTED = Path(__file__).parent / "data" / "expected_predictions.npz"
N_LINES = 12
TOL = 1e-9


@pytest.fixture(scope="module")
def expected():
    with np.load(EXPECTED) as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def maize_inputs():
    with np.load(MODELS_DIR / "models/maize/kernel/shared_G.npz") as z:
        gk = z["G"][:N_LINES].astype(float)
        gk[gk == float(z["missing_code"])] = np.nan
    with np.load(MODELS_DIR / "models/maize/leaf_shared/shared_G_training.npz") as z:
        gl = z["G"][:N_LINES].astype(float)
    with np.load(MODELS_DIR / "models/maize/leaf_shared/shared_T_training.npz") as z:
        keep = z["keep"]
        t = np.tile(z["mean"], (N_LINES, 1)).astype(float)
        t[:, keep] = z["X"][:N_LINES].astype(float) * z["scale"][keep] + z["mean"][keep]
    return dict(Gk=gk, Gl=gl, T=t)


def _predict(card, maize):
    if card["bundle_type"] in ("kernel", "kernel_fe"):
        return predictor.predict_arrays(card, G=maize["Gk"], mode="G")["prediction"]
    if card["bundle_type"] == "production":
        state = ms.dataset_state(card["dataset"])
        layers = card["input_layers"]
        mode = "T" if layers == ["T"] else ("G+T" if "T" in layers else "G")
        return predictor.predict_arrays(card, T=state["T"][:N_LINES] if "T" in layers else None,
                                        G=state["G"][:N_LINES] if "G" in layers else None, mode=mode)["prediction"]
    if card.get("is_fallback"):
        return predictor.predict_arrays(card, T=maize["T"], mode="T")["prediction"]
    return predictor.predict_arrays(card, T=maize["T"], G=maize["Gl"], mode="G+T")["prediction"]


def test_registry_counts_match_the_manuscript():
    index = pd.read_csv(REGISTRY_DIR / "model_index.csv")
    assert len(index) == 3274 and index.model_id.is_unique
    counts = index.groupby(["species", "is_fallback"]).size().to_dict()
    assert counts == {("canola", False): 168, ("maize", False): 81, ("maize", True): 23,
                      ("rice", False): 2360, ("rice", True): 642}
    assert int(index.interval_q90.notna().sum()) == 3251
    assert int(index.no_predictive_signal.astype(bool).sum()) == 182 + 152
    assert len(registry.list_cards("maize")) == 104
    assert len(ms.summaries("rice")) == 3002 and len(ms.summaries("canola")) == 168


def test_expected_sample_covers_every_stratum(expected):
    assert len(expected) == 188
    cards = [registry.get_card(m) for m in expected]
    assert sum(c["bundle_type"] != "production" for c in cards) == 104
    strata = {(c["dataset"], c["selected_family"], bool(c.get("is_fallback")), bool(c.get("no_predictive_signal")))
              for c in cards if c["bundle_type"] == "production"}
    assert len(strata) == 31


def test_predictions_equal_the_original_deployment(expected, maize_inputs):
    worst = 0.0
    for model_id, want in expected.items():
        got = np.asarray(_predict(registry.get_card(model_id), maize_inputs), float)
        assert got.shape == want.shape and np.isfinite(got).all(), model_id
        worst = max(worst, float(np.max(np.abs(got - want))))
    assert worst <= TOL, worst
