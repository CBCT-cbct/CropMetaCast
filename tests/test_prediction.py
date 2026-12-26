"""Full real-cohort wrapper versus maize-ml frozen-loader artifacts."""
import json
import numpy as np
import pytest
from cropmetacast.registry import list_cards,sha256
from cropmetacast.predictor import predict_arrays






def test_incomplete_arrays_rejected_before_prediction():
    leaf=next(c for c in list_cards() if c["bundle_type"]=="leaf_panel")
    with pytest.raises(ValueError,match="39756"):
        predict_arrays(leaf,np.ones((2,3)),np.ones((2,3)))
    with pytest.raises(ValueError,match="(?i)input mode"):
        predict_arrays(leaf,mode="invented")


