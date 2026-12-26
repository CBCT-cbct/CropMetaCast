"""End-to-end tests of release 1.0 after merging train and prepare into the core:

* VCF -> cropmetacast train -> cropmetacast predict --models-dir <train output> (models of kind "trained");
* one-command prediction of rice HZAU lines fills the reliability column of the lines sheet (cropmetacast.train);
* simulated reads -> cropmetacast train (prepare --sites all inside) -> simulated reads of new lines ->
  cropmetacast predict --models-dir <train output> (prepare at the training markers inside).

The first test needs scikit-learn only; the second needs the models record (CROPMETACAST_MODELS); the third needs
the raw-data tools of cropmetacast.prepare (minimap2, samtools, bcftools, htslib) and is skipped without them."""
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
pytest.importorskip("sklearn")

import train_simdata as S  # noqa: E402
from cropmetacast import __main__ as cli  # noqa: E402
from cropmetacast import multispecies as ms  # noqa: E402
from cropmetacast import oneclick  # noqa: E402

GT = {0: "0/0", 1: "0/1", 2: "1/1"}


@pytest.fixture
def restore_models_dir():
    before = os.environ.get("CROPMETACAST_MODELS")
    yield
    if before is None:
        os.environ.pop("CROPMETACAST_MODELS", None)
    else:
        os.environ["CROPMETACAST_MODELS"] = before


def _write_vcf(path, ids, markers, G, alleles):
    with open(path, "w") as fh:
        fh.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(ids) + "\n")
        for k, m in enumerate(markers):
            chrom, pos = m.rsplit("_", 1)
            ref, alt = alleles[k]
            calls = ["./." if not np.isfinite(v) else GT[int(v)] for v in G[:, k]]
            fh.write(f"chr{chrom}\t{pos}\t{m}\t{ref}\t{alt}\t.\tPASS\t.\tGT\t" + "\t".join(calls) + "\n")


def _main(argv, capsys):
    code = cli.main(argv)
    out = json.loads(capsys.readouterr().out)
    return code, out


# ------------------------------------------------------------------ VCF -> train -> predict
def test_vcf_train_then_predict_with_the_trained_models(tmp_path, capsys, restore_models_dir):
    ids, markers, G, Y, T, new = S.simulate(n=90, n_new=15, m=400, q=5, seed=11)
    G = np.where(np.isfinite(G), np.clip(np.round(G), 0, 2), np.nan)
    rng = np.random.default_rng(5)
    alleles = [tuple(rng.choice(list("ACGT"), 2, replace=False)) for _ in markers]
    _write_vcf(tmp_path / "all_lines.vcf", ids, markers, G, alleles)
    mets = [f"met{j + 1}" for j in range(Y.shape[1])]
    train_rows = [i for i in range(len(ids)) if i not in set(new)]
    pd.DataFrame(Y[train_rows], index=pd.Index([ids[i] for i in train_rows], name="line"), columns=mets).to_csv(
        tmp_path / "metabolites.csv")
    code, res = _main(["train", "--genotypes", str(tmp_path / "all_lines.vcf"), "--metabolites",
                       str(tmp_path / "metabolites.csv"), "--out", str(tmp_path / "trained"), "--dataset", "SIMRICE",
                       "--species", "rice", "--tissue", "leaf", "--n-jobs", "1"], capsys)
    assert code == 0 and res["status"] == "OK" and res["n_metabolites"] == 5
    pf = pd.read_csv(tmp_path / "trained/predictability.csv")
    assert "hyperparameter_at_grid_end" in pf.columns
    trained_pred = pd.read_csv(tmp_path / "trained/predictions.csv", index_col=0)
    trained_rel = pd.read_csv(tmp_path / "trained/line_relatedness.csv", index_col=0)
    # new lines in a second VCF: markers in another order, REF/ALT swapped at every fifth marker (dosage flipped)
    new_ids = [ids[i] for i in new]
    order = rng.permutation(len(markers))
    Gn = G[np.ix_(new, order)].copy()
    al = [alleles[k] for k in order]
    for j in range(0, len(order), 5):
        Gn[:, j] = 2 - Gn[:, j]
        al[j] = al[j][::-1]
    _write_vcf(tmp_path / "new_lines.vcf", new_ids, [markers[k] for k in order], Gn, al)
    code, res = _main(["--models-dir", str(tmp_path / "trained"), "predict", "--genotype", str(tmp_path / "new_lines.vcf"),
                       "--out", str(tmp_path / "pred")], capsys)
    assert code == 0 and res["status"] in ("OK", "WARN"), res
    assert res["datasets_used"] == ["SIMRICE"] and res["n_lines"] == 15
    book = pd.ExcelFile(tmp_path / "pred/cropmetacast_results.xlsx")
    assert book.sheet_names == ["predictions", "lower_90", "upper_90", "metabolites", "lines", "readme"]
    pred = pd.read_csv(tmp_path / "pred/predictions.csv", index_col=0)
    for met in mets:
        assert np.allclose(pred.loc[new_ids, met].to_numpy(float), trained_pred.loc[new_ids, met].to_numpy(float),
                           atol=2e-6), met
    lines = pd.read_csv(tmp_path / "pred/lines.csv").set_index("line")
    assert np.allclose(lines.loc[new_ids, "reliability"].to_numpy(float),
                       trained_rel.loc[new_ids, "mean_reliability_predictable_metabolites"].to_numpy(float), atol=2e-6)
    assert (lines.genotype_coverage > 0.95).all()          # the simulated genotypes have 1% missing calls
    readme = pd.read_csv(tmp_path / "pred/readme.csv").set_index("item")
    assert "reliability SIMRICE" in readme.index
    # the same with --species rice (trained datasets of that species are used)
    code, res = _main(["--models-dir", str(tmp_path / "trained"), "predict", "--species", "rice", "--genotype",
                       str(tmp_path / "new_lines.vcf"), "--out", str(tmp_path / "pred2")], capsys)
    assert code == 0 and res["datasets_used"] == ["SIMRICE"]


# ------------------------------------------------------------------ one command, rice HZAU: reliability column
@pytest.mark.skipif(not os.environ.get("CROPMETACAST_MODELS"), reason="models record not configured")
def test_rice_hzau_one_command_fills_the_reliability_column(tmp_path):
    from cropmetacast import readers
    from cropmetacast.config import MODELS_DIR
    st = ms.dataset_state("HZAU_leaf")
    with np.load(MODELS_DIR / "models/rice/training_data/HZAU_leaf.npz", allow_pickle=True) as z:
        ids = [str(x) for x in z["ids"][:3]]
    G = np.vstack([st["G"][:3], np.where(np.random.default_rng(0).random((1, st["G"].shape[1])) < 0.5, 0.0, 2.0)])
    names = ids + ["unrelated"]
    sites = readers.hzau_snps()
    with gzip.open(tmp_path / "hzau.vcf.gz", "wt") as fh:
        fh.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(names) + "\n")
        for k in range(len(sites["ref"])):
            fh.write(f"chr{int(sites['chrom'][k]):02d}\t{sites['pos'][k]}\t.\t{sites['ref'][k]}\t{sites['alt'][k]}\t.\t"
                     "PASS\t.\tGT\t" + "\t".join(GT[int(x)] if np.isfinite(x) else "./." for x in G[:, k]) + "\n")
    res = oneclick.run(species="rice", genotype=[str(tmp_path / "hzau.vcf.gz")], population="HZAU", tissue="leaf",
                       out=str(tmp_path / "o"))
    assert res["datasets_used"] == ["HZAU_leaf"]
    lines = pd.read_csv(tmp_path / "o/lines.csv").set_index("line")
    rel = lines["reliability"].to_numpy(float)
    assert np.isfinite(rel).all() and ((rel > 0) & (rel < 1)).all()
    assert lines.loc[ids, "reliability"].min() > 0.5 > lines.loc["unrelated", "reliability"]
    readme = pd.read_csv(tmp_path / "o/readme.csv").set_index("item")
    note = readme.loc["reliability HZAU_leaf", "explanation"]
    assert "GBLUP proxy" in note and "exact" in note
    prov = json.loads((tmp_path / "o/run_provenance.json").read_text(encoding="utf-8"))
    assert prov["reliability_function"] == "cropmetacast.train.line_reliability"


# ------------------------------------------------------------------ simulated reads -> train -> predict
def _dosages(vcf):
    """{sample: {(chromosome without 'chr', position): ALT dosage}} of the called genotypes of a VCF."""
    out = {}
    with gzip.open(vcf, "rt") as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            f = line.rstrip("\n").split("\t")
            if line.startswith("#CHROM"):
                names = f[9:]
                out = {n: {} for n in names}
                continue
            key = (f[0].removeprefix("chr"), int(f[1]))
            gi = f[8].split(":").index("GT")
            for n, cell in zip(names, f[9:]):
                gt = cell.split(":")[gi].replace("|", "/")
                if "." not in gt:
                    out[n][key] = sum(int(a) > 0 for a in gt.split("/"))
    return out


def _tools_missing():
    try:
        from cropmetacast.prepare._util import tool_path
    except ImportError:
        return True
    return any(tool_path(t, required=False) is None for t in ("minimap2", "samtools", "bcftools", "bgzip", "tabix"))


@pytest.mark.skipif(_tools_missing(), reason="raw-data tools (minimap2, samtools, bcftools, htslib) not installed")
def test_simulated_reads_train_and_predict_new_lines_from_reads(tmp_path, capsys, monkeypatch, restore_models_dir):
    from _prepare_sim import haplotypes, make_genome, make_sites, simulate_pe, write_fasta
    monkeypatch.setenv("CROPMETACAST_CACHE", str(tmp_path / "cache"))
    rng = np.random.default_rng(20261216)
    genome = make_genome(rng, sizes={"chr01": 50000, "chr02": 30000})
    write_fasta(tmp_path / "ref.fa", genome)
    sites = make_sites(rng, genome, per_chrom=90, spacing=250)
    founders = rng.integers(0, 2, size=(6, len(sites))) * 2
    n_train, n_new = 32, 4
    lines = [f"L{i:02d}" for i in range(n_train + n_new)]
    dosage = np.empty((len(lines), len(sites)))
    for i in range(len(lines)):
        a, b = rng.choice(6, 2, replace=False)
        cut = rng.integers(10, len(sites) - 10)
        dosage[i] = np.concatenate([founders[a, :cut], founders[b, cut:]])
    sheet = []
    for i, name in enumerate(lines):
        haps = haplotypes(genome, sites, {s[0]: int(dosage[i, k]) for k, s in enumerate(sites)})
        r1, r2 = tmp_path / f"{name}_R1.fastq.gz", tmp_path / f"{name}_R2.fastq.gz"
        simulate_pe(rng, haps, 8, r1, r2, prefix=name)
        sheet.append((name, r1.name, r2.name))
    pd.DataFrame(sheet[:n_train] + sheet[n_train:], columns=["sample", "r1", "r2"]).to_csv(
        tmp_path / "all_reads.tsv", sep="\t", index=False)
    pd.DataFrame(sheet[n_train:], columns=["sample", "r1", "r2"]).to_csv(tmp_path / "new_reads.tsv", sep="\t", index=False)
    Z = dosage - dosage.mean(0)
    Y = np.empty((len(lines), 3))
    for j, h2 in enumerate((0.8, 0.6, 0.4)):
        g = Z @ (rng.normal(size=len(sites)) * (rng.random(len(sites)) < 0.2))
        g = (g - g.mean()) / g.std()
        Y[:, j] = np.sqrt(h2) * g + np.sqrt(1 - h2) * rng.normal(size=len(lines)) + 3
    pd.DataFrame(Y[:n_train], index=pd.Index(lines[:n_train], name="line"), columns=["mA", "mB", "mC"]).to_csv(
        tmp_path / "met.csv")
    code, res = _main(["train", "--genotypes", str(tmp_path / "all_reads.tsv"), "--species", "rice",
                       "--reference-fasta", str(tmp_path / "ref.fa"), "--metabolites", str(tmp_path / "met.csv"),
                       "--out", str(tmp_path / "trained"), "--dataset", "SIMREADS", "--candidates", "LIN-G",
                       "--n-jobs", "2"], capsys)
    assert code == 0 and res["status"] == "OK", res
    wg = tmp_path / "trained/prepared/genotypes_wholegenome.vcf.gz"
    assert wg.exists() and (tmp_path / "trained/prepared/qc/genotype_qc.tsv").exists()
    qc = pd.read_csv(tmp_path / "trained/prepared/qc/genotype_qc.tsv", sep="\t", index_col=0)
    assert {"depth1_share", "expected_agreement", "het_rate"} <= set(qc.columns)
    d = json.loads((tmp_path / "trained/models/registry/datasets.json").read_text())["SIMREADS"]
    assert d["kind"] == "trained" and d["genotype_source"]["kind"] == "cropmetacast.prepare --sites all"
    trained_pred = pd.read_csv(tmp_path / "trained/predictions.csv", index_col=0)
    new = lines[n_train:]
    # new lines again from their reads: prepare genotypes them at the training markers, then the trained models
    code, res = _main(["--models-dir", str(tmp_path / "trained"), "predict", "--genotype", str(tmp_path / "new_reads.tsv"),
                       "--threads", "2", "--out", str(tmp_path / "pred")], capsys)
    assert code == 0 and res["status"] in ("OK", "WARN"), res
    called = tmp_path / "pred/prepared/genotypes/genotypes.vcf.gz"
    assert called.exists()
    calls, wg_calls = _dosages(called), _dosages(wg)
    agree = [calls[n][k] == wg_calls[n][k] for n in new for k in calls[n] if k in wg_calls[n]]
    assert len(agree) > 100 and np.mean(agree) > 0.98
    pred = pd.read_csv(tmp_path / "pred/predictions.csv", index_col=0)
    a = pred.loc[new, ["mA", "mB", "mC"]].to_numpy(float).ravel()
    b = trained_pred.loc[new, ["mA", "mB", "mC"]].to_numpy(float).ravel()
    assert np.isfinite(a).all() and np.corrcoef(a, b)[0, 1] > 0.98
    lines_sheet = pd.read_csv(tmp_path / "pred/lines.csv").set_index("line")
    assert (lines_sheet.loc[new, "genotype_coverage"] >= 0.9).all() and np.isfinite(lines_sheet.loc[new, "reliability"]).all()
