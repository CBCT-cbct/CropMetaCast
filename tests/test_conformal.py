"""Calibration on cross-validation residuals, plus explicitly synthetic order-statistic checks."""
import numpy as np
import pandas as pd
import pytest
from cropmetacast.conformal import calibrate,finite_sample_quantile,get_calibration,intervals
from cropmetacast.registry import list_cards


def test_finite_sample_rank_not_interpolated_quantile():
    # Labelled synthetic software check, never a biological result.
    assert finite_sample_quantile(np.arange(1,11))==10


def test_fold_exclusion_and_inner_rows_do_not_leak():
    # Labelled synthetic check: the last fold has the largest residuals.
    frame=pd.DataFrame(dict(line=[f"s{i}" for i in range(10)],outer_fold=[0]*5+[1]*5,
        role=["test"]*10,pred=np.zeros(10),y_eval=np.arange(1,11)))
    c=calibrate(frame,"synthetic unit test")
    assert c["folds"][1]["q90"]==5
    assert c["folds"][1]["coverage"]==0
    inner=frame.copy();inner.role="inner";inner.y_eval=10000
    assert calibrate(pd.concat([frame,inner]),"synthetic unit test")==c


def test_duplicate_outer_test_lines_rejected():
    frame=pd.DataFrame(dict(line=["a","a"],outer_fold=[0,1],role=["test","test"],pred=[0,0],y_eval=[1,2]))
    with pytest.raises(ValueError,match="unique"):
        calibrate(frame,"synthetic")


def test_all_real_models_have_crossfitted_coverage():
    for card in list_cards():
        c=get_calibration(card)
        if card.get("is_fallback"):
            assert c is None and "no prediction interval" in card["interval_unavailable_reason"].lower()
            continue
        assert c["n"]>=300 and len(c["folds"])==5
        assert sum(f["n_test"] for f in c["folds"])==c["n"]
        weighted=sum(f["n_test"]*f["coverage"] for f in c["folds"])/c["n"]
        assert weighted==pytest.approx(c["coverage"],abs=1e-15)
        assert 0.85<=c["coverage"]<=0.95
        assert "relatedness-based" in c["limitation"]
        lo,hi=intervals(np.array([1.0,2.0]),card)
        assert np.allclose(hi-lo,2*c["q90"])
