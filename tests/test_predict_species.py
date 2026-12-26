"""cropmetacast predict --species (release 1.0): genotype files of every kind (VCF split over several files, BCF, RIPR
VCF and nucleotide tables), expression scales recognised from the values, raw data handed to cropmetacast.prepare,
the optional train and prepare commands, the per-line reliability column and the Excel workbook. Input files are
written from the training matrices of the models record, so every prediction can be compared with the model called
directly on the same lines."""
import gzip
import json
import os
import sys
import types

import numpy as np
import openpyxl
import pandas as pd
import pytest

from cropmetacast import __main__ as cli, multispecies as ms, oneclick, predictor, readers, registry, tools
from cropmetacast.config import MODELS_DIR
from cropmetacast.inspector import InputError
from test_tools import validate

N = 3


@pytest.fixture(scope="module")
def hzau():
    G = np.array(ms.dataset_state("HZAU_leaf")["G"][:N], float)
    with np.load(MODELS_DIR / "models/rice/training_data/HZAU_leaf.npz", allow_pickle=True) as z:
        ids = [str(x) for x in z["ids"][:N]]
    return dict(G=G, ids=ids, sites=readers.hzau_snps())


def _write_vcf(path, G, ids, sites, chromosomes=None):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt") as fh:
        fh.write("##fileformat=VCFv4.2\n##reference=IRGSP-1.0\n")
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(ids) + "\n")
        for k in range(len(sites["ref"])):
            c = int(sites["chrom"][k])
            if chromosomes is not None and c not in chromosomes:
                continue
            gts = ["./." if np.isnan(x) else ("0/0", "0/1", "1/1")[int(x)] for x in G[:, k]]
            fh.write(f"Chr{c}\t{sites['pos'][k]}\t.\t{sites['ref'][k]}\t{sites['alt'][k]}\t.\tPASS\t.\tGT\t"
                     + "\t".join(gts) + "\n")


def _ripr(layer, n=2):
    """First training lines of RIPR (read directly; dataset_state would also build the kernels)."""
    files = ms.datasets()["RIPR_leaf"]["files"]
    return np.array(ms._numeric(ms._verify(files[f"shared_{layer}"]), [layer])[layer][:n], float)


def _same(a, b):
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])


# ------------------------------------------------------------------ input types
def test_classify_inputs():
    assert readers.classify_input("SRR1234567") == "accession" and readers.classify_input("ERR000111") == "accession"
    assert readers.classify_input("DRR012345") == "accession"
    for name in ("a_R1.fastq.gz", "a.fq", "genome.fa.gz", "x.bam", "x.cram", "asm.fasta"):
        assert readers.classify_input(name) == "raw", name
    assert readers.classify_input("x.vcf.gz") == "vcf" and readers.classify_input("x.bcf") == "bcf"
    assert readers.classify_input("x.bed") == "plink" and readers.classify_input("x.hmp.txt") == "hapmap"
    assert readers.classify_input("x.csv") == "table" and readers.classify_input("x.xlsx") == "table"
    assert readers.classify_input("x.npz") == "npz"


def test_population_option():
    assert oneclick._population_datasets("rice", "auto") == ["HZAU_leaf", "HZAU_grain", "Rice210"]
    assert oneclick._population_datasets("rice", "hzau") == ["HZAU_leaf", "HZAU_grain"]
    assert oneclick._population_datasets("rice", "Rice210, HZAU_grain") == ["Rice210", "HZAU_grain"]
    assert oneclick._population_datasets("maize", "CUBIC") == ["CUBIC_kernel", "CUBIC_leaf"]
    with pytest.raises(InputError):
        oneclick._population_datasets("rice", "CUBIC")
    with pytest.raises(InputError):
        oneclick._population_datasets("canola", "Westar")


def test_hzau_vcf_split_by_chromosome_or_by_line_is_joined(hzau, tmp_path):
    G, ids, sites = hzau["G"], hzau["ids"], hzau["sites"]
    _write_vcf(tmp_path / "all.vcf.gz", G, ids, sites)
    _write_vcf(tmp_path / "chr1-6.vcf", G, ids, sites, chromosomes=range(1, 7))
    _write_vcf(tmp_path / "chr7-12.vcf.gz", G, ids, sites, chromosomes=range(7, 13))
    _write_vcf(tmp_path / "line1.vcf", G[:1], ids[:1], sites)
    _write_vcf(tmp_path / "lines23.vcf", G[1:], ids[1:], sites)
    one = readers.hzau_genotypes(tmp_path / "all.vcf.gz")
    assert one[0] == ids and _same(one[1], G)
    for names in (("chr1-6.vcf", "chr7-12.vcf.gz"), ("line1.vcf", "lines23.vcf")):
        samples, merged, info, warnings = oneclick._read_genotypes([(str(tmp_path / n), None) for n in names],
                                                                    "HZAU_leaf", {}, {})
        assert samples == ids and _same(merged, G)
        assert any("files were joined" in w for w in warnings)


def test_conflicting_values_in_two_files_become_missing(hzau, tmp_path):
    G, ids, sites = hzau["G"], hzau["ids"], hzau["sites"]
    other = G.copy()
    k = int(np.flatnonzero(np.isfinite(G[0]) & (G[0] == 0))[0])
    other[0, k] = 2.0
    _write_vcf(tmp_path / "a.vcf", G, ids, sites, chromosomes=[int(sites["chrom"][k])])
    _write_vcf(tmp_path / "b.vcf", other, ids, sites, chromosomes=[int(sites["chrom"][k])])
    samples, merged, info, warnings = oneclick._read_genotypes([(str(tmp_path / "a.vcf"), None),
                                                                 (str(tmp_path / "b.vcf"), None)], "HZAU_leaf", {}, {})
    assert np.isnan(merged[0, k]) and any("differed between files" in w for w in warnings)


def test_bcf_is_read_through_bcftools(hzau, tmp_path, monkeypatch):
    G, ids, sites = hzau["G"], hzau["ids"], hzau["sites"]
    vcf = tmp_path / "source.vcf.gz"
    _write_vcf(vcf, G, ids, sites)
    bcf = tmp_path / "lines.bcf"
    bcf.write_bytes(b"BCF\x02\x02")                    # content is not read by the stand-in bcftools below
    tool = tmp_path / "bin"
    tool.mkdir()
    if os.name == "nt":
        # shutil.which uses PATHEXT on Windows. Copy the same VCF fixture as the POSIX stand-in.
        (tool / "bcftools.cmd").write_text(
            '@echo off\n'
            'if not "%~1"=="view" exit /b 2\n'
            'if not "%~2"=="-Oz" exit /b 2\n'
            'if not "%~3"=="-o" exit /b 2\n'
            'copy /b /y "%~dp0..\\source.vcf.gz" "%~4" >nul\n',
            encoding="ascii",
        )
    else:
        (tool / "bcftools").write_text(f'#!/bin/sh\n# stand-in: bcftools view -Oz -o OUT IN\ncp "{vcf}" "$4"\n')
        (tool / "bcftools").chmod(0o755)
    monkeypatch.setitem(sys.modules, "pysam", None)
    monkeypatch.setenv("PATH", str(tool) + os.pathsep + os.environ.get("PATH", ""))
    notes = []
    files = oneclick.resolve_inputs([str(bcf)], "G", "rice", None, tmp_path / "work", 1, notes)
    assert files[0][0].endswith("lines.vcf.gz") and any("BCF" in n for n in notes)
    samples, matrix, _, _ = readers.hzau_genotypes(files[0][0])
    assert samples == ids and _same(matrix, G)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(InputError, match="bcftools"):
        oneclick.resolve_inputs([str(bcf)], "G", "rice", None, tmp_path / "work2", 1, [])


def test_ripr_genotypes_from_vcf_and_nucleotide_table(tmp_path):
    G = _ripr("G")
    s = readers.ripr_snps()
    m = 4000
    other = {b: next(x for x in "ACGT" if x != b) for b in "ACGT"}
    iupac = {frozenset(v): k for k, v in readers._BASES.items()}
    with open(tmp_path / "ripr.vcf", "w") as fh:
        fh.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tacc1\tacc2\n")
        for k in range(m):
            gts = ["./." if np.isnan(x) else ("0/0", "0/1", "1/1")[int(x)] for x in G[:, k]]
            fh.write(f"{s['gene'][k]}\t{s['pos'][k]}\t.\t{s['ref'][k]}\t{other[s['ref'][k]]}\t.\tPASS\t.\tGT\t"
                     + "\t".join(gts) + "\n")
        fh.write(f"{s['gene'][m]}\t{s['pos'][m]}\t.\t{other[s['ref'][m]]}\t{s['ref'][m]}\t.\tPASS\t.\tGT\t0/1\t0/1\n")
    samples, R, info, warnings = readers.ripr_genotypes(tmp_path / "ripr.vcf")
    assert samples == ["acc1", "acc2"] and R.shape == (2, 353955)
    assert _same(R[:, :m], G[:, :m]) and np.isnan(R[:, m:]).all() and info["allele_mismatch"] == 1

    def call(x, ref):
        if np.isnan(x):
            return "N"
        return {0: ref, 1: iupac[frozenset((ref, other[ref]))], 2: other[ref]}[int(x)]
    table = pd.DataFrame([[call(G[i, k], s["ref"][k]) for k in range(m)] for i in range(2)],
                         index=["acc1", "acc2"], columns=s["ids"][:m])
    table.to_csv(tmp_path / "ripr_calls.tsv", sep="\t", index_label="line")
    samples, R, info, warnings = readers.ripr_genotypes(tmp_path / "ripr_calls.tsv")
    assert _same(R[:, :m], G[:, :m]) and info["orientation"] == "lines in rows"


# ------------------------------------------------------------------ expression scales
@pytest.fixture(scope="module")
def maize_leaf():
    with np.load(MODELS_DIR / "models/maize/leaf_shared/shared_T_training.npz") as z:
        keep, names = z["keep"], z["gene_names"][z["keep"]].astype(str)
        logt = z["X"][:3].astype(float) * z["scale"][keep] + z["mean"][keep]
        ids = [str(x) for x in z["ids"][:3]]
    tpm = np.maximum(np.expm1(logt), 0)
    tpm = tpm / tpm.sum(axis=1, keepdims=True) * 1e6          # TPM over the supplied transcripts
    return dict(tpm=tpm, names=names, ids=ids)


@pytest.mark.parametrize("scale", ["TPM", "log1p TPM", "log2(TPM+1)", "FPKM declared"])
def test_maize_expression_scale_is_recognised_in_either_orientation(maize_leaf, tmp_path, scale):
    tpm, names, ids = maize_leaf["tpm"], maize_leaf["names"], maize_leaf["ids"]
    values = {"TPM": tpm, "log1p TPM": np.log1p(tpm), "log2(TPM+1)": np.log2(tpm + 1),
              "FPKM declared": tpm * np.array([[0.7], [1.3], [2.0]])}[scale]
    path = tmp_path / "expr.csv"
    if scale in ("TPM", "FPKM declared"):
        pd.DataFrame(values.T, index=names, columns=ids).to_csv(path, index_label="gene_id", float_format="%.17g")
    else:
        pd.DataFrame(values, index=ids, columns=names).to_csv(path, index_label="line", float_format="%.17g")
    options = dict(work_dir=str(tmp_path / "work"), value_type="FPKM" if scale == "FPKM declared" else None)
    samples, T, info, notes = oneclick._read_expression([(str(path), None)], "CUBIC_leaf", options)
    want = np.log1p(tpm)
    mask = info["T_feature_mask"]
    assert samples == ids and np.allclose(T[:, mask], want, rtol=0, atol=1e-9)
    if scale == "FPKM declared":
        assert any("FPKM" in n for n in notes)
    else:
        assert any(f"recognised as {scale}" in n for n in notes), notes


def test_maize_counts_need_lengths_and_unclear_scales_are_refused(maize_leaf, tmp_path):
    tpm, names, ids = maize_leaf["tpm"], maize_leaf["names"], maize_leaf["ids"]
    pd.DataFrame(np.round(tpm * 37).T, index=names, columns=ids).to_csv(tmp_path / "counts.csv", index_label="gene")
    with pytest.raises(InputError, match="length"):
        oneclick._read_expression([(str(tmp_path / "counts.csv"), None)], "CUBIC_leaf", {"work_dir": str(tmp_path)})
    found = readers.detect_scale(np.array([[-1.0, 2.0, 5.0, 7.5]]), "maize", np.ones(4), np.ones(4))
    assert found["scale"] == "log2TPM" and found["certain"]
    found = readers.detect_scale(np.array([[0.0, 2.0, 5.0, 7.5]]), "canola", np.zeros(4), np.ones(4))
    assert found["scale"] in ("log2(RPKM+1)", "ln(RPKM+1)", "log10(RPKM+1)") and "pseudocount" in found["evidence"]


def test_ripr_expression_rpkm_and_log_scale_give_the_training_values(tmp_path):
    T = _ripr("T")
    ids = ms.model_feature_ids("RIPR_leaf")["T"]
    pd.DataFrame((2.0 ** T - 1).T, index=ids, columns=["a1", "a2"]).to_csv(tmp_path / "rpkm.tsv", sep="\t",
                                                                          index_label="gene", float_format="%.17g")
    pd.DataFrame(T, index=["a1", "a2"], columns=ids).to_csv(tmp_path / "log2.csv", index_label="line", float_format="%.17g")
    for name, scale in (("rpkm.tsv", "RPKM"), ("log2.csv", "log2(RPKM+1)")):
        samples, got, info, notes = oneclick._read_expression([(str(tmp_path / name), None)], "RIPR_leaf", {})
        assert samples == ["a1", "a2"] and np.allclose(got, T, rtol=0, atol=1e-9), name
        assert any(f"recognised as {scale}" in n for n in notes), notes
    with pytest.raises(InputError, match="TPM cannot be turned into RPKM"):
        oneclick._read_expression([(str(tmp_path / "rpkm.tsv"), None)], "RIPR_leaf", {"value_type": "TPM"})


# ------------------------------------------------------------------ one command, end to end
@pytest.fixture(scope="module")
def cli_run(hzau, tmp_path_factory):
    folder = tmp_path_factory.mktemp("cli")
    _write_vcf(folder / "lines.vcf.gz", hzau["G"], hzau["ids"], hzau["sites"])
    out = folder / "results"
    code = cli.main(["predict", "--species", "rice", "--genotype", str(folder / "lines.vcf.gz"), "--population", "HZAU",
                     "--tissue", "leaf", "--out", str(out)])
    return code, out


def test_cli_predict_species_end_to_end(cli_run, hzau, capsys):
    code, out = cli_run
    assert code == 0
    met = pd.read_csv(out / "metabolites.csv", keep_default_na=False)
    pred = pd.read_excel(out / "cropmetacast_results.xlsx", sheet_name="predictions", index_col=0)
    low = pd.read_excel(out / "cropmetacast_results.xlsx", sheet_name="lower_90", index_col=0)
    assert list(pred.index) == hzau["ids"] and pred.shape == (N, 840) and set(met.dataset) == {"HZAU_leaf"}
    for _, row in met.groupby(["model_type", "predictable"]).head(5).iterrows():
        card = registry.get_card(row.model_id)
        want = predictor.predict_arrays(card, G=hzau["G"], mode="G")["prediction"]
        assert np.allclose(pred[row.column].to_numpy(float), want, rtol=0, atol=5e-7), row.model_id
        assert np.allclose(low[row.column].to_numpy(float), want - card["conformal"]["q90"], rtol=0, atol=5e-7)


def test_excel_workbook_layout(cli_run):
    code, out = cli_run
    book = openpyxl.load_workbook(out / "cropmetacast_results.xlsx", read_only=True)
    assert book.sheetnames == ["predictions", "lower_90", "upper_90", "metabolites", "lines", "readme"]
    pred = pd.read_excel(out / "cropmetacast_results.xlsx", sheet_name="predictions", index_col=0)
    index = pd.read_csv(MODELS_DIR / "registry/model_index.csv", keep_default_na=False).set_index("model_id")
    met = pd.read_excel(out / "cropmetacast_results.xlsx", sheet_name="metabolites", keep_default_na=False)
    named = met[met.metabolite_name != ""]
    assert len(named) == 278 and set(named.column) <= set(pred.columns)
    assert (met[met.metabolite_name == ""].column == met[met.metabolite_name == ""].target).all()
    assert (met.metabolite_name == index.loc[met.model_id, "metabolite_name"].to_numpy()).all()
    for col in ("model_id", "model_type", "r_cv_random", "R2_cv_random", "r_cv_relatedness", "R2_cv_relatedness",
                "interval_halfwidth_90", "predictable", "data_layers"):
        assert col in met.columns
    assert set(met.predictable) == {"yes", "not predictable"}
    lines = pd.read_excel(out / "cropmetacast_results.xlsx", sheet_name="lines", keep_default_na=False)
    assert list(lines.columns) == ["line", "dataset", "population", "genotype_coverage", "expression_coverage",
                                   "max_relatedness_to_training", "relatedness_5th_percentile_of_training",
                                   "within_training_population", "reliability", "predicted", "status", "warnings"]
    readme = pd.read_excel(out / "cropmetacast_results.xlsx", sheet_name="readme")
    text = " ".join(readme.explanation.astype(str))
    assert "relative levels, not absolute concentrations" in text
    csv = pd.read_csv(out / "predictions.csv", index_col=0)
    assert list(csv.columns) == list(pred.columns) and np.allclose(csv.to_numpy(), pred.to_numpy(), atol=5e-7)


def test_cli_predict_with_model_still_predicts_one_model(hzau, tmp_path):
    npz = tmp_path / "lines.npz"
    np.savez(npz, G=hzau["G"], samples=np.array(hzau["ids"]), dataset="HZAU_leaf", species="rice", tissue="leaf",
             g_ids=hzau["sites"]["ids"].astype(str))
    assert cli.main(["predict", str(npz), "--model", "HZAU_leaf_mr1002", "--out", str(tmp_path / "one.csv")]) == 0
    one = pd.read_csv(tmp_path / "one.csv")
    want = predictor.predict_arrays(registry.get_card("HZAU_leaf_mr1002"), G=hzau["G"], mode="G")["prediction"]
    assert np.allclose(one.prediction.to_numpy(float), want, atol=5e-7)
    assert cli.main(["predict", "--out", str(tmp_path / "x")]) == 2


def test_cli_positional_expression_table_is_recognised(maize_leaf, tmp_path, capsys):
    pd.DataFrame(maize_leaf["tpm"].T, index=maize_leaf["names"], columns=maize_leaf["ids"]).to_csv(
        tmp_path / "leaf_tpm.csv", index_label="gene_id", float_format="%.17g")
    code = cli.main(["predict", "--species", "maize", str(tmp_path / "leaf_tpm.csv"), "--tissue", "leaf",
                     "--out", str(tmp_path / "o")])
    printed = json.loads(capsys.readouterr().out)
    assert code == 0 and printed["datasets_used"] == ["CUBIC_leaf"] and printed["n_metabolites_predicted"] == 23
    met = pd.read_csv(tmp_path / "o" / "metabolites.csv", keep_default_na=False)
    assert set(met.model_role) == {"backup model"} and set(met.data_layers) == {"T"}


# ------------------------------------------------------------------ raw data, optional modules, reliability
def test_raw_data_without_prepare_gives_install_hint(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cropmetacast.prepare", None)
    (tmp_path / "s_R1.fastq.gz").write_bytes(b"")
    for genotype in (["SRR0000001"], [str(tmp_path / "s_R1.fastq.gz")]):
        result = validate(tools.run(species="rice", genotype=genotype, out=str(tmp_path / "o")))
        assert result["status"] == "REFUSE" and "cropmetacast.prepare" in result["message"]
        assert "VCF" in result["message"] and "install" in result["message"].lower()


def test_raw_data_go_to_prepare_and_lines_get_reliability(hzau, tmp_path, monkeypatch):
    calls = {}

    def genotypes(inputs, species, sites, out_dir, threads):
        calls["genotypes"] = dict(inputs=list(inputs), species=species, sites=sites, out_dir=out_dir, threads=threads)
        path = os.path.join(out_dir, "called.vcf.gz")
        _write_vcf(path, hzau["G"], hzau["ids"], hzau["sites"])
        return path

    prepare = types.ModuleType("cropmetacast.prepare")
    prepare.genotypes = genotypes
    train = types.ModuleType("cropmetacast.train")
    train.line_reliability = lambda dataset, lines, G=None, T=None, model_ids=None: {x: 0.5 + i for i, x in enumerate(lines)}
    monkeypatch.setitem(sys.modules, "cropmetacast.prepare", prepare)
    monkeypatch.setitem(sys.modules, "cropmetacast.train", train)
    (tmp_path / "s_R1.fastq.gz").write_bytes(b"")
    (tmp_path / "s_R2.fastq.gz").write_bytes(b"")
    raw = ["SRR1234567", str(tmp_path / "s_R1.fastq.gz"), str(tmp_path / "s_R2.fastq.gz")]
    result = validate(tools.run(species="rice", genotype=raw, population="HZAU", tissue="leaf", threads=2,
                                out=str(tmp_path / "o")))
    assert result["status"] in ("OK", "WARN") and result["n_lines"] == N
    got = calls["genotypes"]
    assert got["inputs"] == raw and got["species"] == "rice" and got["threads"] == 2
    assert os.path.dirname(got["out_dir"]) == str(tmp_path / "o" / "prepared")
    sites = pd.read_csv(got["sites"])
    assert list(sites.columns[:5]) == ["chrom", "pos", "id", "ref", "alt"] and len(sites) == 63582
    lines = pd.read_csv(tmp_path / "o" / "lines.csv").set_index("line")
    assert np.allclose(lines.loc[hzau["ids"], "reliability"].to_numpy(float), [0.5, 1.5, 2.5])
    prov = json.loads((tmp_path / "o" / "run_provenance.json").read_text(encoding="utf-8"))
    assert prov["reliability_function"].endswith("line_reliability") and prov["inputs"]["genotype"] == raw


def test_raw_expression_goes_to_prepare(maize_leaf, tmp_path, monkeypatch):
    calls = {}

    def expression(inputs, species, tissue, out_dir, threads):
        calls.update(inputs=list(inputs), species=species, tissue=tissue, out_dir=out_dir, threads=threads)
        path = os.path.join(out_dir, "tpm.tsv")
        pd.DataFrame(maize_leaf["tpm"].T, index=maize_leaf["names"], columns=maize_leaf["ids"]).to_csv(
            path, sep="\t", index_label="target_id", float_format="%.17g")
        return {"path": path, "value_type": "TPM"}

    prepare = types.ModuleType("cropmetacast.prepare")
    prepare.expression = expression
    monkeypatch.setitem(sys.modules, "cropmetacast.prepare", prepare)
    monkeypatch.setitem(sys.modules, "cropmetacast.train", None)
    result = validate(tools.run(species="maize", expression=["SRR7654321"], tissue="leaf", out=str(tmp_path / "o")))
    assert result["n_metabolites_predicted"] == 23 and calls["tissue"] == "leaf" and calls["species"] == "maize"
    lines = pd.read_csv(tmp_path / "o" / "lines.csv", keep_default_na=False)
    assert (lines.reliability == "").all()


def test_optional_commands_explain_how_to_install(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "cropmetacast.train", None)
    monkeypatch.setitem(sys.modules, "cropmetacast.prepare", None)
    for name in ("train", "prepare"):
        assert cli.main([name]) == 2
        printed = json.loads(capsys.readouterr().out)
        assert printed["status"] == "REFUSE" and f"cropmetacast.{name}" in printed["message"]
        assert "pip install" in printed["message"]


@pytest.mark.parametrize("key", ["_handler", "_run"])
def test_optional_commands_are_registered_when_installed(monkeypatch, capsys, key):
    train = types.ModuleType("cropmetacast.train")

    def register_cli(subparsers):
        parser = subparsers.add_parser("train", help="train")
        parser.add_argument("--species")
        parser.set_defaults(**{key: lambda args: {"status": "OK", "message": f"trained {args.species}", "warnings": []}})
    train.register_cli = register_cli
    monkeypatch.setitem(sys.modules, "cropmetacast.train", train)
    monkeypatch.setitem(sys.modules, "cropmetacast.prepare", None)
    assert cli.main(["train", "--species", "rice"]) == 0
    assert json.loads(capsys.readouterr().out)["message"] == "trained rice"
