"""Small tests of the pieces added when train and prepare were merged into the core (release 1.0)."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))


def test_train_reads_tables_with_the_core_reader(tmp_path):
    from cropmetacast.train.io import TrainInputError, read_genotypes, read_table
    ids = [f"L{i}" for i in range(6)]
    names = [f"m{j}" for j in range(5)]
    X = np.arange(30, dtype=float).reshape(6, 5)
    frame = pd.DataFrame(X, index=pd.Index(ids, name="line"), columns=names).astype(object)
    frame.iloc[1, 2], frame.iloc[3, 0], frame.iloc[4, 4] = "NA", ".", ""
    frame["empty"] = ""                                       # a column without any value is dropped
    frame.to_csv(tmp_path / "t.tsv", sep="\t")
    frame.to_excel(tmp_path / "t.xlsx")
    want = X.copy()
    want[1, 2] = want[3, 0] = want[4, 4] = np.nan
    for name in ("t.tsv", "t.xlsx"):
        got_ids, got_names, got, _ = read_table(tmp_path / name, "Metabolites")
        assert got_ids == ids and got_names == names
        assert np.array_equal(np.isnan(got), np.isnan(want)) and np.allclose(got[~np.isnan(got)], want[~np.isnan(want)])
    G = np.array([[0, 1, 2, 2], [2, 2, 0, np.nan], [1, 0, 0, 2]])
    pd.DataFrame(G.T, index=pd.Index(["1_10", "1_20", "2_5", "2_9"], name="marker"),
                 columns=["A", "B", "C"]).to_csv(tmp_path / "markers_by_lines.csv")
    g_ids, markers, got, _ = read_genotypes(tmp_path / "markers_by_lines.csv", orientation="markers_by_lines")
    assert g_ids == ["A", "B", "C"] and markers == ["1_10", "1_20", "2_5", "2_9"]
    assert np.array_equal(np.isnan(got), np.isnan(G)) and np.allclose(got[~np.isnan(got)], G[~np.isnan(G)])
    frame.iloc[2, 1] = "x"
    frame.to_csv(tmp_path / "bad.csv")
    with pytest.raises(TrainInputError, match="column m1"):
        read_table(tmp_path / "bad.csv", "Metabolites")


def test_wide_table_is_read_quickly(tmp_path):
    from cropmetacast.train.io import read_table
    rng = np.random.default_rng(1)
    X = rng.random((3, 60000))
    pd.DataFrame(X, index=pd.Index(["a", "b", "c"], name="line"),
                 columns=[f"g{j}" for j in range(X.shape[1])]).to_csv(tmp_path / "wide.tsv", sep="\t")
    t0 = time.time()
    ids, names, got, _ = read_table(tmp_path / "wide.tsv", "Transcriptome")
    assert time.time() - t0 < 30 and got.shape == (3, 60000) and np.allclose(got, X)


def test_grid_end_column():
    from cropmetacast.train import _production as rl
    from cropmetacast.train.pipeline import grid_ends
    C = rl.GRID_CONFIGS["v1.3b"]
    assert grid_ends("KRR", {"KRR": {"gamma_mult": C["krr_gamma_mult"][0], "alpha": 1.0}}, "v1.3b") == \
        ["KRR gamma multiplier at the lower end of the grid"]
    lo = 10.0 ** C["reml_log_delta"][0]
    assert grid_ends("LIN-G", {"LIN-G": {"delta": lo}}, "v1.3b") == ["LIN-G REML delta at the lower end of the grid"]
    assert grid_ends("LIN-G", {"LIN-G": {"delta": 1.0}}, "v1.3b") == []
    assert grid_ends("WK", {"WK": {"w": 1.0, "delta": 1.0}}, "v1.3b") == []          # weights are bounded


def test_prepare_qc_rules():
    from cropmetacast.prepare import catalog
    assert catalog.expected_agreement(0) == pytest.approx(0.9985) and catalog.expected_agreement(1) == pytest.approx(0.9504)
    low = catalog.qc_warnings({"depth1_share": 0.35, "het_rate": 0.001}, "HZAU")
    assert len(low) == 1 and "low sequencing depth" in low[0]
    assert catalog.qc_warnings({"depth1_share": 0.2, "het_rate": 0.03}, "HZAU")[0].startswith("heterozygous calls 3.0%")
    assert catalog.qc_warnings({"depth1_share": 0.2, "het_rate": 0.03}, "RIPR") == []        # not an inbred marker set
    assert catalog.qc_warnings({"depth1_share": 0.2, "het_rate": 0.03}, None, inbred=True)
    assert "82%" in catalog.RIPR_EXPERIMENTAL


def test_models_dir_accepts_a_train_output_folder(tmp_path):
    from cropmetacast import config
    before = os.environ.get("CROPMETACAST_MODELS")
    try:
        (tmp_path / "out/models/registry").mkdir(parents=True)
        assert config.set_models_dir(tmp_path / "out") == (tmp_path / "out/models").resolve()
        assert config.set_models_dir(tmp_path / "out/models") == (tmp_path / "out/models").resolve()
    finally:
        if before is None:
            os.environ.pop("CROPMETACAST_MODELS", None)
        else:
            os.environ["CROPMETACAST_MODELS"] = before


def test_sample_sheets_of_raw_data_go_to_prepare(tmp_path):
    from cropmetacast.oneclick import is_sample_sheet
    (tmp_path / "a_R1.fastq.gz").write_bytes(b"")
    (tmp_path / "a_R2.fastq.gz").write_bytes(b"")
    (tmp_path / "sheet.tsv").write_text("sample\tr1\tr2\nA\ta_R1.fastq.gz\ta_R2.fastq.gz\n")
    (tmp_path / "acc.csv").write_text("line,run\nB,SRR1234567\n")
    (tmp_path / "geno.csv").write_text("line,1_100,1_200\nA,0,2\n")
    assert is_sample_sheet(tmp_path / "sheet.tsv") and is_sample_sheet(tmp_path / "acc.csv")
    assert not is_sample_sheet(tmp_path / "geno.csv")


def test_maize_models_have_no_line_reliability():
    if not os.environ.get("CROPMETACAST_MODELS"):
        pytest.skip("models record not configured")
    from cropmetacast.train import line_reliability
    out = line_reliability("CUBIC_leaf", ["a"], G=np.zeros((1, 5)), model_ids=[])
    assert out == {} and "maize" in out.note
