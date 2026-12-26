"""cropmetacast.prepare expression on simulated RNA-seq: kallisto TPM must follow the simulated abundances."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from _prepare_sim import random_seq, simulate_transcript_reads, write_fasta  # noqa: E402

from cropmetacast.prepare import expression  # noqa: E402
from cropmetacast.prepare._util import tool_path  # noqa: E402
from cropmetacast.prepare.expression import rpkm_from_counts  # noqa: E402


def test_rpkm_formula():
    counts = pd.Series({"a": 100.0, "b": 300.0})
    lengths = pd.Series({"a": 1000.0, "b": 3000.0})
    r = rpkm_from_counts(counts, lengths)
    assert r["a"] == pytest.approx(100 * 1e9 / (1000 * 400))
    assert r["a"] == pytest.approx(r["b"])


def test_matrix_passes_through(tmp_path):
    m = tmp_path / "tpm.tsv"
    m.write_text("feature_id\ts1\nZm00001eb000010_T001\t1.5\n")
    res = expression(str(m), "maize", out_dir=tmp_path / "o")
    assert Path(res) == m and res.value_type is None


@pytest.mark.skipif(any(tool_path(t, required=False) is None for t in ("kallisto", "bgzip")),
                    reason="kallisto not installed")
def test_kallisto_tpm_follows_truth(tmp_path):
    rng = np.random.default_rng(7)
    tx = {f"tx{i:02d}": random_seq(rng, int(rng.integers(600, 2500))) for i in range(40)}
    tx_fa = tmp_path / "tx.fa"
    write_fasta(tx_fa, tx)
    rows = []
    truths = {}
    for s in ("s1", "s2"):
        tpm = {k: float(v) for k, v in zip(tx, rng.lognormal(3, 1.5, len(tx)))}
        tot = sum(tpm.values())
        truths[s] = {k: v * 1e6 / tot for k, v in tpm.items()}
        r1, r2 = tmp_path / f"{s}_1.fq.gz", tmp_path / f"{s}_2.fq.gz"
        simulate_transcript_reads(rng, tx, truths[s], 60000, r1, r2)
        rows.append(f"{s}\t{r1}\t{r2}")
    sheet = tmp_path / "rna.tsv"
    sheet.write_text("\n".join(rows) + "\n")
    out = expression(str(sheet), "maize", tissue="leaf", out_dir=tmp_path / "o", threads=2, transcripts=str(tx_fa),
                     cache_dir=tmp_path / "cache", max_reads=50000)
    assert out.value_type == "log1p TPM" and Path(out) == out.path and out.path.name == "expression_log1p_tpm.tsv"
    lg = pd.read_csv(out, sep="\t", index_col=0)                     # lines x features
    assert list(lg.index) == ["s1", "s2"]
    mat = pd.read_csv(tmp_path / "o" / "expression_tpm.tsv", sep="\t", index_col=0).T
    assert np.allclose(np.log1p(mat.T), lg, atol=1e-6)
    for s in ("s1", "s2"):
        truth = pd.Series(truths[s]).reindex(mat.index)
        r = np.corrcoef(np.log1p(mat[s]), np.log1p(truth))[0, 1]
        assert r > 0.98, (s, r)
    side = json.loads(out.sidecar.read_text())
    assert side["value_type"] == "log1p TPM" and side["max_reads"] == 50000
    qc = pd.read_csv(tmp_path / "o" / "qc" / "expression_qc.tsv", sep="\t", index_col=0)
    assert int(qc.loc["s1", "reads_processed"]) == 50000
    # log2(RPKM+1) from the same quantification
    out2 = expression(str(sheet), "maize", out_dir=tmp_path / "o", threads=2, transcripts=str(tx_fa),
                      cache_dir=tmp_path / "cache", max_reads=50000, value="rpkm")
    assert out2.value_type == "log2(RPKM+1)"
    rp = pd.read_csv(out2, sep="\t", index_col=0).T
    assert np.corrcoef(rp["s1"], np.log2(mat["s1"] + 1))[0, 1] > 0.99


@pytest.mark.skipif(any(tool_path(t, required=False) is None for t in ("kallisto", "minimap2", "samtools", "bgzip")),
                    reason="kallisto/minimap2/samtools not installed")
def test_rpkm_by_alignment_matches_kallisto(tmp_path):
    rng = np.random.default_rng(11)
    tx = {f"Bna{i:02d}": random_seq(rng, int(rng.integers(800, 2500))) for i in range(30)}
    tx_fa = tmp_path / "tx.fa"
    write_fasta(tx_fa, tx)
    tpm = {k: float(v) for k, v in zip(tx, rng.lognormal(3, 1.2, len(tx)))}
    r1, r2 = tmp_path / "a_1.fq.gz", tmp_path / "a_2.fq.gz"
    simulate_transcript_reads(rng, tx, tpm, 40000, r1, r2)
    (tmp_path / "rna.tsv").write_text(f"lineA\t{r1}\t{r2}\n")
    common = dict(out_dir=tmp_path / "o", threads=2, transcripts=str(tx_fa), cache_dir=tmp_path / "cache", value="rpkm")
    al = expression(str(tmp_path / "rna.tsv"), "canola", dataset="RIPR_leaf", **common)   # alignment is the canola default
    ka = expression(str(tmp_path / "rna.tsv"), "canola", dataset="RIPR_leaf", rpkm_method="kallisto", **common)
    a = pd.read_csv(al, sep="\t", index_col=0).loc["lineA"]
    k = pd.read_csv(ka, sep="\t", index_col=0).loc["lineA"].reindex(a.index)
    assert al.value_type == "log2(RPKM+1)" and np.corrcoef(a, k)[0, 1] > 0.98


@pytest.mark.skipif(tool_path("kallisto", required=False) is None, reason="kallisto not installed")
def test_kallisto_index_leaves_the_working_directory_alone(tmp_path, monkeypatch):
    """kallisto index keeps its temporary files in ./tmp and removes that folder afterwards unless -T is given. The
    index must build from a read-only working directory (found when the suite ran inside the Apptainer image, where
    the working directory /opt/CropMetaCast is read-only) and must leave a folder named tmp there untouched."""
    import os
    from cropmetacast.prepare.references import kallisto_index
    rng = np.random.default_rng(3)
    fasta = tmp_path / "tx.fa"
    write_fasta(fasta, {f"t{i}": random_seq(rng, 1500) for i in range(4)})
    readonly = tmp_path / "readonly"
    readonly.mkdir()
    readonly.chmod(0o555)
    monkeypatch.chdir(readonly)
    try:
        if not os.access(readonly, os.W_OK):           # (running as root, a read-only folder stays writable)
            assert kallisto_index(fasta, 1, tmp_path / "cache1").is_file()
        assert list(readonly.iterdir()) == []
    finally:
        readonly.chmod(0o755)
    user = tmp_path / "user"
    (user / "tmp").mkdir(parents=True)
    monkeypatch.chdir(user)
    assert kallisto_index(fasta, 1, tmp_path / "cache2").is_file()
    assert (user / "tmp").is_dir() and sorted(p.name for p in user.iterdir()) == ["tmp"]
