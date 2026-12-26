"""Per-line reliability for models of the released models record (needs CROPMETACAST_MODELS)."""
import os
import numpy as np
import pytest

pytest.importorskip("sklearn")
pytestmark = pytest.mark.skipif(not os.environ.get("CROPMETACAST_MODELS"), reason="models record not configured")


def _random_lines(n, m, seed=0):
    return np.where(np.random.default_rng(seed).random((n, m)) < 0.5, 0.0, 2.0)


def test_rice_reliability_exact_and_proxy():
    from cropmetacast import multispecies as ms
    from cropmetacast.train.reliability import reliability_for_card
    st = ms.dataset_state("HZAU_leaf")
    G = np.vstack([st["G"][:4], _random_lines(3, st["G"].shape[1])])
    seen = set()
    for card in ms.list_cards("rice"):
        if card["dataset"] != "HZAU_leaf" or card["selected_family"] in seen or card.get("no_predictive_signal"):
            continue
        seen.add(card["selected_family"])
        out = reliability_for_card(card, G)
        rel = out["reliability"]
        assert rel is not None and np.all((rel >= 0) & (rel <= 1))
        assert rel[:4].min() > rel[4:].max()                       # training lines above unrelated lines
        assert out["outside_training_population"][4:].all() and not out["outside_training_population"][:4].any()
        assert out["reliability_basis"] == ("exact (model kernel)" if card["selected_family"] == "LIN-G" else "GBLUP proxy")
        if len(seen) == 3:
            break


def test_canola_lingt_delta_recovered():
    from cropmetacast import multispecies as ms
    from cropmetacast.train.reliability import reliability_for_card
    card = next(c for c in ms.list_cards("canola") if c["dataset"] == "IPK" and c["selected_family"] == "LIN-GT")
    st = ms.dataset_state("IPK")
    out = reliability_for_card(card, st["G"][:3], st["T"][:3])
    assert out["reliability_basis"] == "GBLUP component of the model"
    assert out["delta_recovery_residual"] < 1e-8
