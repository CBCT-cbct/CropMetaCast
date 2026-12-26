"""cropmetacast.prepare genotyping on simulated data: known SNPs must be called back from reads, BAM and assemblies."""
import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from _prepare_sim import (haplotypes, make_genome, make_sites, read_vcf_gt, simulate_pe,  # noqa: E402
                          write_fasta)

from cropmetacast.prepare import genotypes  # noqa: E402
from cropmetacast.prepare._util import tool_path  # noqa: E402

TOOLS = ["minimap2", "samtools", "bcftools", "bgzip", "tabix"]
pytestmark = pytest.mark.skipif(any(tool_path(t, required=False) is None for t in TOOLS),
                                reason="raw-data tools (minimap2, samtools, bcftools, htslib) not installed")


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    root = tmp_path_factory.mktemp("geno_sim")
    rng = np.random.default_rng(20261216)
    genome = make_genome(rng)
    write_fasta(root / "ref.fa", genome)
    sites = make_sites(rng, genome)
    with open(root / "sites.tsv", "w") as fh:
        fh.write("chrom\tpos\tref\talt\tid\n")
        for sid, c, p, r, a in sites:
            fh.write(f"{c}\t{p}\t{r}\t{a}\t{sid}\n")
    truth = {
        "lineA": {s[0]: 0 for s in sites},
        "lineB": {s[0]: int(rng.choice([0, 2])) for s in sites},
        "lineC": {s[0]: int(rng.choice([0, 1, 2], p=[0.4, 0.2, 0.4])) for s in sites},
    }
    rows = []
    for i, (name, dos) in enumerate(truth.items()):
        haps = haplotypes(genome, sites, dos)
        r1, r2 = root / f"{name}_R1.fastq.gz", root / f"{name}_R2.fastq.gz"
        simulate_pe(rng, haps, 20, r1, r2, prefix=f"{name}_")
        rows.append(f"{name}\t{r1.name}\t{r2.name}")
        if name == "lineB":
            write_fasta(root / "lineB_assembly.fa", {c: s for c, s in haps[0].items()})
    (root / "samples.tsv").write_text("sample\tfastq_1\tfastq_2\n" + "\n".join(rows) + "\n")
    return {"root": root, "sites": sites, "truth": truth}


def _concordance(calls, truth):
    agree = total = called = 0
    for sid, d in truth.items():
        total += 1
        c = calls.get(sid)
        if c is None:
            continue
        called += 1
        agree += int(c == d)
    return agree / max(called, 1), called / total


def test_reads_to_vcf_recovers_known_snps(sim, tmp_path):
    out = tmp_path / "out"
    vcf = genotypes(str(sim["root"] / "samples.tsv"), "rice", sites=str(sim["root"] / "sites.tsv"),
                    reference_fasta=str(sim["root"] / "ref.fa"), out_dir=out, threads=2,
                    cache_dir=tmp_path / "cache", chunk_reads=4000)
    calls, records = read_vcf_gt(vcf)
    assert list(calls) == ["lineA", "lineB", "lineC"]          # names from the sample sheet
    assert len(records) == len(sim["sites"])                    # every site is written, in order
    for name, truth in sim["truth"].items():
        conc, rate = _concordance(calls[name], truth)
        assert rate > 0.97, (name, rate)
        assert conc > 0.98, (name, conc)
    qc = (out / "qc" / "genotype_qc.tsv").read_text()
    assert "site_coverage" in qc and "lineC" in qc
    # a second run re-uses every finished step and gives the same file
    first = gzip.open(vcf, "rt").read().split("\n", 3)[3]
    vcf2 = genotypes(str(sim["root"] / "samples.tsv"), "rice", sites=str(sim["root"] / "sites.tsv"),
                     reference_fasta=str(sim["root"] / "ref.fa"), out_dir=out, threads=2,
                     cache_dir=tmp_path / "cache", chunk_reads=4000)
    assert gzip.open(vcf2, "rt").read().split("\n", 3)[3] == first


def test_bam_and_assembly_inputs(sim, tmp_path):
    out = tmp_path / "bam_run"
    genotypes(str(sim["root"] / "samples.tsv"), "rice", sites=str(sim["root"] / "sites.tsv"),
              reference_fasta=str(sim["root"] / "ref.fa"), out_dir=out, threads=2, cache_dir=tmp_path / "cache",
              keep_bam=True)
    bam = out / "bam" / "lineC.bam"
    assert bam.exists()
    vcf = genotypes([str(bam)], "rice", sites=str(sim["root"] / "sites.tsv"),
                    reference_fasta=str(sim["root"] / "ref.fa"), out_dir=tmp_path / "from_bam", threads=2,
                    cache_dir=tmp_path / "cache")
    calls, _ = read_vcf_gt(vcf)
    conc, rate = _concordance(calls["lineC"], sim["truth"]["lineC"])
    assert conc > 0.98 and rate > 0.97
    # one haplotype of lineB as a genome assembly: haploid calls 0/0 or 1/1
    vcf = genotypes([str(sim["root"] / "lineB_assembly.fa")], "rice", sites=str(sim["root"] / "sites.tsv"),
                    reference_fasta=str(sim["root"] / "ref.fa"), out_dir=tmp_path / "from_asm", threads=2,
                    cache_dir=tmp_path / "cache")
    calls, _ = read_vcf_gt(vcf)
    conc, rate = _concordance(calls["lineB_assembly"], sim["truth"]["lineB"])
    assert rate > 0.95 and conc > 0.99


def test_vcf_passes_through(sim, tmp_path):
    vcf = tmp_path / "given.vcf"
    vcf.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tx\nchr01\t5\t.\tA\tC\t.\t.\t.\tGT\t0/1\n")
    assert genotypes(str(vcf), "rice", out_dir=tmp_path / "o") == vcf


def test_whole_genome_calling(sim, tmp_path):
    vcf = genotypes(str(sim["root"] / "samples.tsv"), "rice", sites="all", reference_fasta=str(sim["root"] / "ref.fa"),
                    out_dir=tmp_path / "wg", threads=2, cache_dir=tmp_path / "cache")
    calls, records = read_vcf_gt(vcf)
    truth_pos = {(c, p): (r, a) for _, c, p, r, a in sim["sites"]}
    found = {(r[0], int(r[1])) for r in records}
    # every simulated SNP that is not REF in all three lines is found, and few others are reported
    poly = {(c, p) for sid, c, p, r, a in sim["sites"] if any(sim["truth"][n][sid] > 0 for n in sim["truth"])}
    assert len(poly & found) / len(poly) > 0.97
    assert len(found - set(truth_pos)) <= 3
