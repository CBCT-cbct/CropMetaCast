"""cropmetacast run, the same as predict --species (release 1.0): genotype files read by position or identifier, every usable model of a species,
per-line checks and the Excel workbook. Input files are written here from the training matrices of the models record,
so every prediction can be compared with the model called directly on the same lines."""
import gzip
import json

import numpy as np
import openpyxl
import pandas as pd
import pytest

from cropmetacast import __main__ as cli, multispecies as ms, predictor, readers, registry, tools
from cropmetacast.config import MODELS_DIR
from test_tools import validate

N = 6


def _training_g(dataset, n=N):
    state = ms.dataset_state(dataset)
    return np.array(state["G"][:n], float)


def _hzau_ids(n=N):
    with np.load(MODELS_DIR / "models/rice/training_data/HZAU_leaf.npz", allow_pickle=True) as z:
        return [str(x) for x in z["ids"][:n]]


@pytest.fixture(scope="module")
def hzau_files(tmp_path_factory):
    """VCF.gz (mixed chromosome names, REF/ALT swaps, multi-allelic records, an indel and extra sites), PLINK and a
    table of the first N HZAU leaf training accessions."""
    folder = tmp_path_factory.mktemp("hzau")
    G, ids, sites = _training_g("HZAU_leaf"), _hzau_ids(), readers.hzau_snps()
    rng = np.random.default_rng(7)
    swap = rng.random(len(sites["ref"])) < 0.1
    style = ["chr{}", "Chr{:02d}", "{}"]
    vcf = folder / "lines.vcf.gz"
    with gzip.open(vcf, "wt") as fh:
        fh.write("##fileformat=VCFv4.2\n##reference=IRGSP-1.0\n")
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(ids) + "\n")
        for k in range(len(sites["ref"])):
            c = style[k % 3].format(int(sites["chrom"][k]))
            p, r, a = int(sites["pos"][k]), sites["ref"][k], sites["alt"][k]
            if k % 7000 == 0:
                fh.write(f"{c}\t{p}\t.\t{r}TT\t{r}\t.\tPASS\t.\tGT\t" + "\t".join(["0/0"] * N) + "\n")
                fh.write(f"{c}\t{p + 1}\t.\tA\tC\t.\tPASS\t.\tGT\t" + "\t".join(["1/1"] * N) + "\n")
            other = next(b for b in "ACGT" if b not in (r, a))
            if swap[k]:
                ref, alts, code = a, [r], {0: "1/1", 1: "1|0", 2: "0/0"}
            elif k % 11 == 0:
                ref, alts, code = r, [other, a], {0: "0/0", 1: "0/2", 2: "2/2"}
            else:
                ref, alts, code = r, [a], {0: "0/0", 1: "0/1", 2: "1|1"}
            gts = ["./." if np.isnan(x) else code[int(x)] for x in G[:, k]]
            fh.write(f"{c}\t{p}\t{sites['ids'][k]}\t{ref}\t{','.join(alts)}\t.\tPASS\t.\tGT:DP\t"
                     + "\t".join(g + ":12" for g in gts) + "\n")
    # PLINK: A1 is the ALT allele for half of the SNPs and the REF allele for the other half
    n_snp = len(sites["ref"])
    a1_is_alt = np.arange(n_snp) % 2 == 0
    count_a1 = np.where(a1_is_alt[None, :], G, 2 - G)
    code = np.where(np.isnan(count_a1), 1, np.select([count_a1 == 2, count_a1 == 1], [0, 2], 3)).astype(np.uint8)
    bps = (N + 3) // 4
    packed = np.zeros((n_snp, bps), np.uint8)
    for i in range(N):
        packed[:, i // 4] |= code[i] << (2 * (i % 4))
    (folder / "lines.bed").write_bytes(b"\x6c\x1b\x01" + packed.tobytes())
    pd.DataFrame({0: [f"chr{c:02d}" for c in sites["chrom"]], 1: sites["ids"], 2: 0, 3: sites["pos"],
                  4: np.where(a1_is_alt, sites["alt"], sites["ref"]), 5: np.where(a1_is_alt, sites["ref"], sites["alt"])}
                 ).to_csv(folder / "lines.bim", sep="\t", header=False, index=False)
    pd.DataFrame({0: ids, 1: ids, 2: 0, 3: 0, 4: 0, 5: -9}).to_csv(folder / "lines.fam", sep=" ", header=False, index=False)
    # table: SNPs in rows (RiceVarMap IDs for half, chr_pos for the rest), lines in columns, shuffled
    labels = [sites["ids"][k] if k % 2 else f"chr{sites['chrom'][k]:02d}_{sites['pos'][k]}" for k in range(n_snp)]
    table = pd.DataFrame(G.T, index=labels, columns=ids).sample(frac=1.0, random_state=3)
    table.to_csv(folder / "lines.csv", index_label="snp", na_rep="NA")
    return dict(folder=folder, G=G, ids=ids, swapped=int(swap.sum()))


def _same(a, b):
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])


@pytest.mark.parametrize("name", ["lines.vcf.gz", "lines.bed", "lines.csv"])
def test_hzau_genotype_files_are_aligned_and_oriented(hzau_files, name):
    samples, G, info, warnings = readers.hzau_genotypes(hzau_files["folder"] / name)
    assert samples == hzau_files["ids"]
    assert G.shape == (N, 63582) and _same(G, hzau_files["G"])
    assert info["sites_matched"] == 63582
    if name.endswith(".vcf.gz"):
        assert info["flipped"] == hzau_files["swapped"] and info["not_snp"] > 0
        assert any("other way round" in w for w in warnings)
    if name == "lines.bed":
        assert info["flipped"] == 63582 // 2


def test_hzau_vcf_with_wrong_reference_alleles_is_missing_not_guessed(tmp_path):
    sites = readers.hzau_snps()
    path = tmp_path / "bad.vcf"
    other = {b: next(x for x in "ACGT" if x not in (sites["ref"][0], sites["alt"][0], b)) for b in "ACGT"}
    path.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tL1\n"
                    f"chr1\t{sites['pos'][0]}\t.\t{other['A']}\tA\t.\t.\t.\tGT\t0/1\n", encoding="utf-8")
    samples, G, info, warnings = readers.hzau_genotypes(path)
    assert samples == ["L1"] and np.isnan(G).all() and info["allele_mismatch"] == 1


@pytest.fixture(scope="module")
def rice_run(hzau_files, tmp_path_factory):
    out = tmp_path_factory.mktemp("rice_run") / "results"
    result = validate(tools.run(species="rice", genotype=str(hzau_files["folder"] / "lines.vcf.gz"), out=str(out)))
    return result, out


def test_run_rice_vcf_predicts_every_hzau_model_like_the_model_itself(rice_run, hzau_files):
    result, out = rice_run
    assert result["status"] == "WARN" and result["datasets_used"] == ["HZAU_leaf", "HZAU_grain"]
    assert "Rice210" in result["datasets_not_used"] and "bins" in result["datasets_not_used"]["Rice210"]
    assert result["n_lines"] == N and result["n_metabolites_predicted"] == 840 + 837
    met = pd.read_csv(out / "metabolites.csv", keep_default_na=False)
    pred = pd.read_excel(out / "cropmetacast_results.xlsx", sheet_name="predictions", index_col=0)
    assert list(pred.index) == hzau_files["ids"] and pred.shape == (N, 1677)
    worst = 0.0
    sample = met.groupby(["dataset", "model_type", "predictable"]).head(8)      # every model type and status
    assert len(sample) >= 40
    for _, row in sample.iterrows():
        card = registry.get_card(row.model_id)
        G = hzau_files["G"]
        want = predictor.predict_arrays(card, G=G, mode="G")["prediction"]
        worst = max(worst, float(np.max(np.abs(pred[row.column].to_numpy(float) - want))))
    assert worst <= 1e-12, worst


def test_run_output_matches_single_model_predict(rice_run, hzau_files, tmp_path):
    result, out = rice_run
    npz = tmp_path / "lines.npz"
    np.savez(npz, G=hzau_files["G"], samples=np.array(hzau_files["ids"]), dataset="HZAU_leaf", species="rice",
             tissue="leaf", g_ids=readers.hzau_snps()["ids"].astype(str))
    single = tools.predict(str(npz), "HZAU_leaf_mr1002", out=str(tmp_path / "one.csv"))
    one = pd.read_csv(single["result_path"])
    met = pd.read_csv(out / "metabolites.csv", keep_default_na=False).set_index("model_id")
    col = met.loc["HZAU_leaf_mr1002", "column"]
    for sheet, field in (("predictions", "prediction"), ("lower_90", "lower_90"), ("upper_90", "upper_90")):
        table = pd.read_excel(out / "cropmetacast_results.xlsx", sheet_name=sheet, index_col=0)
        assert np.allclose(table[col].to_numpy(float), one[field].to_numpy(float), rtol=0, atol=5e-7)


def test_run_workbook_sheets_names_and_readme(rice_run):
    result, out = rice_run
    book = openpyxl.load_workbook(out / "cropmetacast_results.xlsx", read_only=True)
    assert book.sheetnames == ["predictions", "lower_90", "upper_90", "metabolites", "lines", "readme"]
    met = pd.read_excel(out / "cropmetacast_results.xlsx", sheet_name="metabolites", keep_default_na=False)
    index = pd.read_csv(MODELS_DIR / "registry/model_index.csv", keep_default_na=False).set_index("model_id")
    for _, row in met.iterrows():
        name = index.loc[row.model_id, "metabolite_name"]
        assert row.metabolite_name == name
        assert row.column.split(" [")[0] == (name or row.target)
    assert (met.predictable == "not predictable").sum() == 36 + 69
    assert set(met.data_layers) == {"G"} and set(met.model_role) == {"final model"}
    for col in ("r_cv_random", "R2_cv_random", "interval_halfwidth_90", "interval_coverage_cv"):
        assert met[col].notna().all()
    lines = pd.read_excel(out / "cropmetacast_results.xlsx", sheet_name="lines", keep_default_na=False)
    assert len(lines) == 2 * N and set(lines.within_training_population) == {"yes"}
    readme = pd.read_excel(out / "cropmetacast_results.xlsx", sheet_name="readme")
    text = " ".join(readme.explanation.astype(str))
    assert "not absolute" in text and "lower_90" in " ".join(readme["item"].astype(str))
    for name in ("predictions", "lower_90", "upper_90", "metabolites", "lines", "readme"):
        assert (out / f"{name}.csv").is_file()
    prov = json.loads((out / "run_provenance.json").read_text(encoding="utf-8"))
    assert prov["tool_version"] == "1.0.0" and prov["n_metabolites_predicted"] == 1677


def test_run_refuses_an_existing_output_folder(rice_run, hzau_files):
    result, out = rice_run
    again = validate(tools.run(species="rice", genotype=str(hzau_files["folder"] / "lines.vcf.gz"), out=str(out)))
    assert again["status"] == "REFUSE" and "already holds" in again["message"]


def test_run_flags_a_line_outside_the_training_population(hzau_files, tmp_path):
    sites = readers.hzau_snps()
    rng = np.random.default_rng(11)
    G = np.vstack([hzau_files["G"][:2], rng.integers(0, 3, (1, 63582)).astype(float)])
    table = pd.DataFrame(G, index=["A", "B", "RANDOM"], columns=sites["ids"])
    table.to_csv(tmp_path / "g.csv", index_label="line")
    result = validate(tools.run(species="rice", genotype=str(tmp_path / "g.csv"), tissue="leaf", out=str(tmp_path / "o")))
    assert result["datasets_used"] == ["HZAU_leaf"]
    lines = pd.read_csv(tmp_path / "o" / "lines.csv", keep_default_na=False).set_index("line")
    assert lines.loc["RANDOM", "within_training_population"] == "no" and "outside the training population" in lines.loc["RANDOM", "warnings"]
    assert lines.loc["A", "within_training_population"] == "yes"


def test_run_rice210_bins_use_backup_models(tmp_path):
    G = _training_g("Rice210", 4)
    ids = ms.model_feature_ids("Rice210")["G"]
    rng = np.random.default_rng(5)
    order = rng.permutation(len(ids))
    pd.DataFrame(G[:, order].T, index=np.asarray(ids)[order], columns=[f"RIL{i}" for i in range(4)]).to_csv(
        tmp_path / "bins.tsv", sep="\t", index_label="bin")
    result = validate(tools.run(species="rice", genotype=str(tmp_path / "bins.tsv"), out=str(tmp_path / "o"),
                                expression=str(tmp_path / "bins.tsv"), tissue="flag_leaf"))
    assert result["datasets_used"] == ["Rice210"] and result["n_metabolites_predicted"] == 683
    met = pd.read_csv(tmp_path / "o" / "metabolites.csv", keep_default_na=False)
    assert (met.model_role == "backup model").sum() == 642 and set(met.data_layers) == {"G"}
    pred = pd.read_csv(tmp_path / "o" / "predictions.csv", index_col=0)
    for _, row in met.sample(25, random_state=1).iterrows():
        want = predictor.predict_arrays(registry.get_card(row.model_id), G=G, mode="G")["prediction"]
        assert np.allclose(pred[row.column].to_numpy(float), want, rtol=0, atol=5e-7)
    readme = pd.read_csv(tmp_path / "o" / "readme.csv")
    assert readme.explanation.str.contains("cannot be reproduced").any()


def test_run_canola_ipk_uses_only_genotype_models_and_ripr_needs_both_layers(tmp_path):
    state = ms.dataset_state("IPK")
    G = np.array(state["G"][:3], float)
    pd.DataFrame(G, index=["P1", "P2", "P3"], columns=ms.model_feature_ids("IPK")["G"]).to_csv(tmp_path / "ipk.csv")
    result = validate(tools.run(species="canola", genotype=str(tmp_path / "ipk.csv"), out=str(tmp_path / "o")))
    assert result["datasets_used"] == ["IPK"] and result["n_metabolites_predicted"] == 9
    assert "RIPR_leaf" in result["datasets_not_used"]
    met = pd.read_csv(tmp_path / "o" / "metabolites.csv", keep_default_na=False)
    assert (met.predicted == "yes").sum() == 9 and (met.predicted == "no").sum() == 145
    assert met[met.predicted == "no"].note.str.contains("cannot be reproduced").all()


def test_run_ripr_with_rnaseq_genotypes_and_expression(tmp_path):
    files = ms.datasets()["RIPR_leaf"]["files"]       # first two training lines, read without building the kernels
    G = np.array(ms._numeric(ms._verify(files["shared_G"]), ["G"])["G"][:2], float)
    T = np.array(ms._numeric(ms._verify(files["shared_T"]), ["T"])["T"][:2], float)
    ids = ms.model_feature_ids("RIPR_leaf")
    pd.DataFrame(G.T, index=ids["G"], columns=["acc1", "acc2"]).to_csv(tmp_path / "g.csv.gz", index_label="snp", na_rep="NA")
    pd.DataFrame(T, index=["acc1", "acc2"], columns=ids["T"]).to_csv(tmp_path / "t.csv", index_label="line")
    result = validate(tools.run(species="canola", genotype=str(tmp_path / "g.csv.gz"), expression=str(tmp_path / "t.csv"),
                                tissue="leaf", out=str(tmp_path / "o")))
    assert result["datasets_used"] == ["RIPR_leaf"] and result["n_metabolites_predicted"] == 14
    met = pd.read_csv(tmp_path / "o" / "metabolites.csv", keep_default_na=False)
    pred = pd.read_csv(tmp_path / "o" / "predictions.csv", index_col=0)
    for _, row in met.iterrows():
        want = predictor.predict_arrays(registry.get_card(row.model_id), G=G, T=T, mode="G+T")["prediction"]
        assert np.allclose(pred[row.column].to_numpy(float), want, rtol=0, atol=5e-7)


@pytest.fixture(scope="module")
def maize_files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("maize")
    with np.load(MODELS_DIR / "models/maize/kernel/shared_G.npz") as z:
        G = z["G"][:4].astype(float)
        G[G == float(z["missing_code"])] = np.nan
        ids, pos = [str(x) for x in z["ids"][:4]], z["chrom_pos"]
    with np.load(MODELS_DIR / "registry/references/grid_alleles.npz") as z:
        ref, alt = z["ref"].astype(str), z["alt"].astype(str)
    with gzip.open(folder / "kernel.vcf.gz", "wt") as fh:
        fh.write("##fileformat=VCFv4.2\n##reference=B73 AGPv3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
                 + "\t".join(ids) + "\n")
        for k in range(G.shape[1]):
            gts = ["./." if np.isnan(x) else ("0/0", "0/1", "1/1")[int(x)] for x in G[:, k]]
            fh.write(f"{pos[k, 0]}\t{pos[k, 1]}\t.\t{ref[k]}\t{alt[k]}\t.\tPASS\t.\tGT\t" + "\t".join(gts) + "\n")
    return dict(folder=folder, G=G, ids=ids)


def test_run_maize_kernel_vcf(maize_files, tmp_path):
    result = validate(tools.run(species="maize", genotype=str(maize_files["folder"] / "kernel.vcf.gz"), tissue="kernel",
                                out=str(tmp_path / "o")))
    assert result["datasets_used"] == ["CUBIC_kernel"] and result["n_metabolites_predicted"] == 58
    met = pd.read_csv(tmp_path / "o" / "metabolites.csv", keep_default_na=False)
    pred = pd.read_csv(tmp_path / "o" / "predictions.csv", index_col=0)
    assert list(pred.index) == maize_files["ids"]
    for _, row in met.iterrows():
        want = predictor.predict_arrays(registry.get_card(row.model_id), G=maize_files["G"], mode="G")["prediction"]
        assert np.allclose(pred[row.column].to_numpy(float), want, rtol=0, atol=5e-7), row.model_id
    lines = pd.read_csv(tmp_path / "o" / "lines.csv", keep_default_na=False)
    assert set(lines.within_training_population) == {"yes"} and lines.genotype_coverage.min() > 0.9


def test_run_maize_leaf_expression_without_genotype_uses_transcriptome_backups(tmp_path):
    with np.load(MODELS_DIR / "models/maize/leaf_shared/shared_T_training.npz") as z:
        keep, names = z["keep"], z["gene_names"][z["keep"]].astype(str)
        logt = z["X"][:3].astype(float) * z["scale"][keep] + z["mean"][keep]
        ids = [str(x) for x in z["ids"][:3]]
    tpm = np.maximum(np.expm1(logt), 0)
    pd.DataFrame(tpm.T, index=names, columns=ids).to_csv(tmp_path / "tpm.csv", index_label="gene_id", float_format="%.17g")
    result = validate(tools.run(species="maize", expression=str(tmp_path / "tpm.csv"), tissue="leaf", value_type="TPM",
                                out=str(tmp_path / "o")))
    assert result["datasets_used"] == ["CUBIC_leaf"] and result["n_metabolites_predicted"] == 23
    met = pd.read_csv(tmp_path / "o" / "metabolites.csv", keep_default_na=False)
    assert set(met.model_role) == {"backup model"} and set(met.data_layers) == {"T"}
    assert pd.read_csv(tmp_path / "o" / "lower_90.csv", index_col=0).isna().all().all()


def test_run_needs_a_tissue_with_expression_and_a_known_species(tmp_path):
    assert validate(tools.run(species="rice", expression="x.csv", out=str(tmp_path / "o")))["status"] == "REFUSE"
    assert validate(tools.run(species="wheat", genotype="x.vcf", out=str(tmp_path / "o")))["status"] == "REFUSE"


def test_cli_run_and_backup_alias(hzau_files, tmp_path, capsys):
    code = cli.main(["run", "--species", "rice", "--genotype", str(hzau_files["folder"] / "lines.csv"),
                     "--dataset", "HZAU_grain", "--out", str(tmp_path / "o")])
    printed = json.loads(capsys.readouterr().out)
    assert code == 0 and printed["tool"] == "run" and printed["datasets_used"] == ["HZAU_grain"]
    with pytest.raises(SystemExit):
        cli.main(["predict-all", "--help"])
    assert "--include-backup" in capsys.readouterr().out
