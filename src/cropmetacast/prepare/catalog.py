"""Species, reference sequences and model marker sets used by cropmetacast.prepare.

Every reference is pinned to the assembly that the model markers were called on, so that positions and
reference alleles agree with the training data:

* rice   - IRGSP-1.0 (Nipponbare). HZAU markers (RiceVarMap v2) are on IRGSP-1.0, named chr01..chr12.
* maize  - B73 AGPv3 (Ensembl Plants release 31, the last release with AGPv3; AGPv3.25 = same sequence).
           CUBIC markers are AGPv3 positions. BAM/CRAM files aligned to B73 v4 or v5 are accepted:
           the marker positions are then carried to that assembly with the chain files of the models record.
* canola - Darmor-bzh (Chalhoub et al. 2014, GCA_000751015.1, Ensembl Plants AST_PRJEB5043_v1).
           The canola models do not use genome positions: IPK markers are SNP-array names and RIPR markers
           are positions on transcript models (see docs/raw_inputs.md).
"""
from __future__ import annotations

ENSEMBL_PLANTS = "https://ftp.ebi.ac.uk/ensemblgenomes/pub/plants"

SPECIES = {
    "rice": {
        "latin": "Oryza sativa",
        "genome": {
            "assembly": "IRGSP-1.0",
            "urls": [f"{ENSEMBL_PLANTS}/release-63/fasta/oryza_sativa/dna/Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz",
                     "https://rapdb.dna.affrc.go.jp/download/archive/irgsp1/IRGSP-1.0_genome.fasta.gz"],
            "checksums": f"{ENSEMBL_PLANTS}/release-63/fasta/oryza_sativa/dna/CHECKSUMS",
            "approx_bytes": 380_000_000,
            # model chromosome name -> Ensembl name; RAP-DB uses the model names already
            "aliases": {f"chr{i:02d}": str(i) for i in range(1, 13)},
        },
        "transcripts": {
            "name": "IRGSP-1.0 cDNA (Ensembl Plants release 63, RAP-DB gene models)",
            "urls": [f"{ENSEMBL_PLANTS}/release-63/fasta/oryza_sativa/cdna/Oryza_sativa.IRGSP-1.0.cdna.all.fa.gz"],
            "checksums": f"{ENSEMBL_PLANTS}/release-63/fasta/oryza_sativa/cdna/CHECKSUMS",
            "gene_key": "gene",
        },
        "datasets": {
            "HZAU_leaf": "HZAU", "HZAU_grain": "HZAU", "Rice210": "Rice210",
        },
        "default_marker_set": "HZAU",
    },
    "maize": {
        "latin": "Zea mays",
        "genome": {
            "assembly": "B73 AGPv3",
            "urls": [f"{ENSEMBL_PLANTS}/release-31/fasta/zea_mays/dna/Zea_mays.AGPv3.31.dna.toplevel.fa.gz"],
            "checksums": f"{ENSEMBL_PLANTS}/release-31/fasta/zea_mays/dna/CHECKSUMS",
            "approx_bytes": 2_100_000_000,
            "aliases": {str(i): str(i) for i in range(1, 11)},
        },
        "transcripts": {
            "name": "B73 RefGen_v5 representative transcripts (39,756; models record)",
            "models_record": "feature_ids/maize/B73v5_primaryT_39756.fa.gz",
            "sha256_uncompressed": "188d814c8b11f0e68fe9a6ecc288387745e16994c4d4bfd603be55715756a966",
            "gene_key": None,  # the leaf models use transcript IDs (..._T001)
        },
        "datasets": {"CUBIC_leaf": "CUBIC", "CUBIC_kernel": "CUBIC"},
        "default_marker_set": "CUBIC",
    },
    "canola": {
        "latin": "Brassica napus",
        "genome": {
            "assembly": "Darmor-bzh (AST_PRJEB5043_v1)",
            "urls": [f"{ENSEMBL_PLANTS}/release-63/fasta/brassica_napus/dna/Brassica_napus.AST_PRJEB5043_v1.dna.toplevel.fa.gz"],
            "checksums": f"{ENSEMBL_PLANTS}/release-63/fasta/brassica_napus/dna/CHECKSUMS",
            "approx_bytes": 850_000_000,
            "aliases": {},
        },
        "transcripts": {
            "name": "Darmor-bzh CDS (Ensembl Plants release 63; gene_symbol = BnaXnngNNNNND)",
            "urls": [f"{ENSEMBL_PLANTS}/release-63/fasta/brassica_napus/cds/Brassica_napus.AST_PRJEB5043_v1.cds.all.fa.gz"],
            "checksums": f"{ENSEMBL_PLANTS}/release-63/fasta/brassica_napus/cds/CHECKSUMS",
            "gene_key": "gene_symbol",
        },
        "datasets": {"IPK": "IPK", "RIPR_leaf": "RIPR"},
        "default_marker_set": "RIPR",
    },
}

# Quality-control rules of the genotype calls (release 1.0 defaults).
#  * Genotypes are called from a single read (--min-depth 1). Agreement with the training genotypes measured on two
#    HZAU accessions (C005, C008; first 3 million read pairs, about 1.4x; tests of 2026-12-16): 95.0% for calls from
#    one read (596 of 12,015 discordant) and 99.85% for calls from two or more reads (48 of 33,052). The expected
#    agreement of a sample is the mix of the two by its share of depth-1 calls; above 30% depth-1 calls the QC page
#    warns that the sequencing depth is low.
#  * Heterozygous calls are kept (dosage 1). In inbred populations (the HZAU and CUBIC marker sets; any set with
#    --inbred) a heterozygous rate above 2% is flagged (low depth, contamination or paralogous reads).
AGREEMENT_DEPTH1 = 0.9504
AGREEMENT_DEPTH2 = 0.9985
DEPTH1_WARN = 0.30
HET_WARN_INBRED = 0.02
INBRED_MARKER_SETS = ("HZAU", "CUBIC")
# RIPR from raw RNA-seq is experimental: genotype agreement with the RIPR training genotypes about 82% (one line,
# BnASSYST-001, 301,734 sites; docs/raw_inputs.md).
RIPR_EXPERIMENTAL = ("EXPERIMENTAL: RIPR genotypes and expression from raw leaf RNA-seq approximate the published "
                     "pipeline, whose read mapping and SNP coding are not public; genotype agreement with the RIPR "
                     "training genotypes was about 82% in the test of docs/raw_inputs.md. Treat RIPR predictions from "
                     "raw reads as provisional.")


def expected_agreement(depth1_share):
    """Expected agreement of a sample's calls with training-quality genotypes, from its share of depth-1 calls."""
    return AGREEMENT_DEPTH1 * depth1_share + AGREEMENT_DEPTH2 * (1 - depth1_share)


def qc_warnings(stats, marker_set=None, inbred=None):
    """Per-sample warnings from the genotype QC: low depth (depth-1 share above 30%) and heterozygous calls in
    inbred populations (above 2%)."""
    out = []
    share = stats.get("depth1_share")
    if share is not None and share > DEPTH1_WARN:
        out.append(f"low sequencing depth: {100 * share:.0f}% of the genotypes come from a single read (expected "
                   f"agreement with training genotypes {100 * expected_agreement(share):.1f}%)")
    is_inbred = inbred if inbred is not None else (marker_set in INBRED_MARKER_SETS)
    het = stats.get("het_rate")
    if is_inbred and het is not None and het > HET_WARN_INBRED:
        out.append(f"heterozygous calls {100 * het:.1f}% in an inbred population (above {100 * HET_WARN_INBRED:.0f}%): "
                   "check depth, contamination or paralogous reads (heterozygous calls are kept as dosage 1)")
    return out


# Marker sets of the released models and what raw data can reproduce them.
MARKER_SETS = {
    "HZAU": {"species": "rice", "file": "feature_ids/rice/HZAU_snps.csv", "kind": "genome",
             "n": 63582, "coordinates": "IRGSP-1.0", "from_reads": True},
    "CUBIC": {"species": "maize", "file": "feature_ids/maize/CUBIC_G_markers_AGPv3.csv", "kind": "genome",
              "alleles": "registry/references/grid_alleles.npz", "n": 90256, "coordinates": "B73 AGPv3",
              "from_reads": True},
    "RIPR": {"species": "canola", "file": "feature_ids/canola/RIPR_G_ids.txt", "kind": "transcript",
             "n": 353955, "coordinates": "RIPR pan-transcriptome gene models (Bna, Bo, Cab)", "from_reads": True,
             "needs": "the RIPR pan-transcriptome; rebuilt automatically from Ensembl Plants (Bna, Bo CDS) and the "
                      "York knowledgebase (Cab CDS), or given with --transcripts (sequence names = RIPR_T_ids)"},
    "IPK": {"species": "canola", "file": "feature_ids/canola/IPK_G_ids.txt", "kind": "array",
            "n": 12546, "coordinates": "Brassica 60K Infinium array SNP names", "from_reads": False,
            "needs": "a genotype table by array SNP name; raw reads need a name-to-position table (--sites)"},
    "Rice210": {"species": "rice", "file": "feature_ids/rice/Rice210_G_ids.txt", "kind": "bin",
                "n": 1619, "coordinates": "Zhenshan 97 x Minghui 63 parental bins", "from_reads": False,
                "needs": "a bin genotype table; raw reads cannot be turned into these bins without the parental SNPs"},
}

# Which raw expression data each released model can take.
EXPRESSION_COMPATIBILITY = {
    "CUBIC_leaf": ("compatible", "kallisto 0.50.1 TPM against B73v5_primaryT_39756 (the models' own pipeline; "
                   "the training libraries used the first 5.5 million read pairs, --max-reads 5500000)."),
    "RIPR_leaf": ("approximate", "the models use log2(RPKM+1) from leaf mRNA-seq reads aligned to the RIPR "
                  "pan-transcriptome; prepare rebuilds it from public sources (95.9% of the 116,098 gene models; "
                  "4,767 B. oleracea models are not public) and writes log2(RPKM+1) from the same alignment that gives "
                  "the RIPR genotypes (--dataset RIPR_leaf). Read mapping and counting rules of the original pipeline "
                  "are not documented in full, so values are close to, not identical with, the training values."),
    "IPK": ("not compatible", "expression on the authors' own assembled gene models (maker/augustus IDs); "
            "these models cannot be reproduced from public references. Use cropmetacast train on your own data."),
    "Rice210": ("not compatible", "Affymetrix rice array (GPL2025) probe sets; RNA-seq values are on a different scale. "
                "Use the genotype-only fallback models or cropmetacast train."),
    "HZAU_leaf": ("not used", "genotype-only models."),
    "HZAU_grain": ("not used", "genotype-only models."),
    "CUBIC_kernel": ("not used", "genotype-only models."),
}


def species_info(species: str) -> dict:
    key = str(species).lower()
    alias = {"oryza sativa": "rice", "zea mays": "maize", "brassica napus": "canola", "rapeseed": "canola",
             "oilseed rape": "canola"}
    key = alias.get(key, key)
    if key not in SPECIES:
        from ._util import PrepareError
        raise PrepareError(f"Unknown species '{species}'. Supported: rice, maize, canola.")
    return {"key": key, **SPECIES[key]}


def default_marker_set(species: str, dataset: str | None = None) -> str:
    info = species_info(species)
    if dataset:
        if dataset in MARKER_SETS:
            return dataset
        if dataset in info["datasets"]:
            return info["datasets"][dataset]
        from ._util import PrepareError
        raise PrepareError(f"Unknown dataset '{dataset}' for {info['key']}: {', '.join(info['datasets'])}.")
    return info["default_marker_set"]
