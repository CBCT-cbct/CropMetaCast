"""Command line of cropmetacast.prepare: `cropmetacast prepare ...` (via register_cli) or `python -m cropmetacast.prepare`."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from . import catalog
from ._util import PrepareError, log, setup_logging, tool_report

EXAMPLES = """examples:
  cropmetacast prepare --species rice --genotype-input reads/ --out prepared/ --threads 8
  cropmetacast prepare --species rice --genotype-input SRR1239605,SRR1239606 --max-reads 3000000 --out prepared/
  cropmetacast prepare --species maize --genotype-input samples.tsv --rna-input rna.tsv --out prepared/
  cropmetacast prepare --species maize --rna-input SRR10863304 --max-reads 5500000 --out prepared/
  cropmetacast prepare --species canola --dataset RIPR_leaf --rna-input rna/ --transcripts ripr_pantranscriptome.fa --out prepared/
  cropmetacast prepare --check-tools
"""


def add_arguments(p: argparse.ArgumentParser):
    p.add_argument("--species", choices=sorted(catalog.SPECIES), help="rice, maize or canola")
    p.add_argument("--genotype-input", nargs="+", metavar="INPUT",
                   help="directory, sample sheet (TSV/CSV), FASTQ/BAM/CRAM/genome FASTA files, run or project accessions "
                        "(SRR/ERR/DRR, PRJNA...), or a processed VCF (passed on unchanged)")
    p.add_argument("--rna-input", nargs="+", metavar="INPUT",
                   help="directory, sample sheet, FASTQ files, run accessions, kallisto abundance.tsv files, "
                        "or a processed matrix (passed on unchanged)")
    p.add_argument("--out", default="prepared", help="output folder (default: prepared)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--dataset", help="model dataset the inputs are for (e.g. HZAU_leaf, CUBIC_leaf, RIPR_leaf); "
                                     "chooses the marker set and checks expression compatibility")
    p.add_argument("--sites", default="model",
                   help="'model' (default: the model markers), a marker set (HZAU, CUBIC, RIPR), a site file "
                        "(VCF or chrom/pos/ref/alt table), or 'all' (whole-genome calling for training)")
    p.add_argument("--tissue", help="tissue of the RNA samples (recorded with the matrix; e.g. leaf)")
    p.add_argument("--value", default=None, choices=["tpm", "rpkm", "counts"],
                   help="tpm (default; writes log1p TPM and TPM), rpkm (writes log2(RPKM+1); canola default) or counts")
    p.add_argument("--aligner", default="minimap2", choices=["minimap2", "bwa-mem2"])
    p.add_argument("--max-reads", type=int, help="use only the first N reads (read pairs) of each sample; "
                                                 "accessions are then downloaded only in part")
    p.add_argument("--download", default="auto", choices=["auto", "ena", "sra"],
                   help="where reads of accessions come from: ENA FASTQ (default, with md5 checks) or NCBI sra-tools")
    p.add_argument("--connections", type=int, default=4, help="parallel connections per download (default 4)")
    p.add_argument("--name-by", default="sample_alias", choices=["sample_alias", "run_accession", "sample_accession"],
                   help="sample names for project/sample accessions (run accessions keep their own name)")
    p.add_argument("--reference-fasta", help="genome FASTA to use instead of the downloaded reference "
                                             "(must be the assembly of the model markers)")
    p.add_argument("--bam-reference", help="maize: FASTA of B73 v4 or v5 when BAM files are aligned to that assembly")
    p.add_argument("--bam-assembly", choices=["v3", "v4", "v5"], help="maize: assembly of the BAM files (else detected)")
    p.add_argument("--transcripts", help="transcript FASTA for expression (and for RIPR transcript SNPs)")
    p.add_argument("--models-dir", dest="prepare_models_dir", help="unpacked models record (default: $CROPMETACAST_MODELS)")
    p.add_argument("--cache-dir", help="reference cache (default: $CROPMETACAST_CACHE or ~/.cache/cropmetacast)")
    p.add_argument("--tmp-dir", help="temporary folder (default: OUT/tmp)")
    p.add_argument("--keep-tmp", action="store_true", help="keep the temporary folder")
    p.add_argument("--keep-bam", action="store_true", help="keep the alignments (OUT/bam)")
    p.add_argument("--keep-reads", action="store_true", help="keep downloaded reads")
    p.add_argument("--min-mapq", type=int, default=20)
    p.add_argument("--min-baseq", type=int, default=20)
    p.add_argument("--min-depth", type=int, default=1, help="genotypes from fewer reads are set missing (default 1; the "
                                                             "QC page reports the share of depth-1 calls)")
    p.add_argument("--inbred", action="store_true", default=None,
                   help="flag heterozygous rates above 2%% (default: on for the HZAU and CUBIC marker sets)")
    p.add_argument("--chunk-reads", type=int, default=10_000_000,
                   help="align in chunks of N reads (pairs); finished chunks are kept when a run is interrupted")
    p.add_argument("--fragment-length", type=float, default=200, help="single-end RNA-seq: mean fragment length")
    p.add_argument("--fragment-sd", type=float, default=20, help="single-end RNA-seq: fragment length SD")
    p.add_argument("--impute", choices=["beagle"], help="optional imputation of missing genotypes (needs beagle)")
    p.add_argument("--dry-run", action="store_true", help="list the samples and the plan without running")
    p.add_argument("--check-tools", action="store_true", help="report the external tools found and exit")
    p.add_argument("--verbose", action="store_true")
    return p


def register_cli(subparsers):
    """Attach `prepare` to the cropmetacast command line (subparsers of the main parser)."""
    p = subparsers.add_parser("prepare", help="Raw data (reads, BAM, assemblies, accessions) -> model inputs",
                              description="Turn raw sequencing data or accessions into the genotype VCF and expression "
                                          "matrix the models take.", epilog=EXAMPLES,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(p)
    p.set_defaults(_handler=run_args)  # main() calls _handler(namespace); an int return is the exit code
    return p


def _plan(args, parsed_g, parsed_r) -> dict:
    out = {}
    for label, parsed in (("genotype", parsed_g), ("expression", parsed_r)):
        if parsed is None:
            continue
        if parsed.passthrough is not None:
            out[label] = {"passthrough": str(parsed.passthrough)}
            continue
        rows = []
        for s in parsed.samples:
            size = 0
            for u in s.units:
                if u.kind == "accession" and u.meta:
                    size += sum(u.meta.get("fastq_bytes") or [])
                for f in u.files:
                    try:
                        size += Path(f).stat().st_size
                    except OSError:
                        pass
            rows.append({"sample": s.name, "inputs": [u.accession or [str(f) for f in u.files] for u in s.units],
                         "kind": sorted(s.kinds), "input_bytes": size or None})
        out[label] = {"samples": rows}
    return out


def run_args(args) -> int:
    a = vars(args) if not isinstance(args, dict) else dict(args)
    if a.get("check_tools"):
        print(json.dumps(tool_report(), indent=1))
        return 0
    if not a.get("species"):
        print("--species is required (rice, maize or canola)", file=sys.stderr)
        return 2
    if not a.get("genotype_input") and not a.get("rna_input"):
        print("give --genotype-input and/or --rna-input", file=sys.stderr)
        return 2
    out = Path(a.get("out") or "prepared").expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out, a.get("verbose", False))
    models_dir = a.get("prepare_models_dir") or a.get("models_dir")
    if models_dir:
        from ..config import set_models_dir
        set_models_dir(models_dir)
    from .expression import expression
    from .genotype import genotypes
    from .inputs import parse_inputs
    from .qc import write_summary
    from .references import cache_root
    result = {"status": "OK", "out": str(out)}
    try:
        cache = cache_root(a.get("cache_dir"))
        pg = parse_inputs(a["genotype_input"], "genotype", a.get("name_by", "sample_alias"), cache) if a.get("genotype_input") else None
        pr = parse_inputs(a["rna_input"], "expression", a.get("name_by", "sample_alias"), cache) if a.get("rna_input") else None
        dataset = a.get("dataset")
        ripr = (dataset == "RIPR_leaf") or (a.get("sites") == "RIPR")
        if ripr and pg is None and pr is not None and pr.passthrough is None:
            pg = pr  # RIPR genotypes are called from the same leaf RNA-seq reads as the expression values
        if a.get("dry_run"):
            result["plan"] = _plan(a, pg, pr)
            print(json.dumps(result, indent=1, default=str))
            return 0
        if ripr and not a.get("transcripts"):
            from .references import build_ripr_pantranscriptome
            a["transcripts"] = str(build_ripr_pantranscriptome(a.get("cache_dir"), models_dir, a.get("threads", 4))["fasta"])
        common = dict(out_dir=out, threads=a.get("threads", 4), models_dir=models_dir, cache_dir=a.get("cache_dir"),
                      max_reads=a.get("max_reads"), download=a.get("download", "auto"),
                      connections=a.get("connections", 4), tmp_dir=a.get("tmp_dir"), keep_reads=a.get("keep_reads", False),
                      name_by=a.get("name_by", "sample_alias"), dataset=dataset, transcripts=a.get("transcripts"))
        if pg is not None:
            sites = a.get("sites") or "model"
            if ripr and sites == "model":
                sites = "RIPR"
            result["genotypes"] = str(genotypes(pg.source, a["species"], sites=sites, aligner=a.get("aligner", "minimap2"),
                                                reference_fasta=a.get("reference_fasta"), min_mapq=a.get("min_mapq", 20),
                                                min_baseq=a.get("min_baseq", 20), min_depth=a.get("min_depth", 1),
                                                chunk_reads=a.get("chunk_reads"), keep_bam=a.get("keep_bam") or ripr,
                                                impute=a.get("impute"), bam_assembly_hint=a.get("bam_assembly"),
                                                inbred=a.get("inbred"),
                                                bam_reference=a.get("bam_reference"), _parsed=pg, **common))
        if pr is not None:
            value = a.get("value") or ("rpkm" if (ripr or (a["species"] == "canola" and dataset != "IPK")) else "tpm")
            method = "alignment" if (value == "rpkm" and a["species"] == "canola" and dataset != "IPK") else "kallisto"
            em = expression(pr.source, a["species"], tissue=a.get("tissue"), value=value,
                            fragment_length=a.get("fragment_length", 200), fragment_sd=a.get("fragment_sd", 20),
                            rpkm_method=method, bam_dir=out / "bam" if (method == "alignment" and (out / "bam").exists()) else None,
                            chunk_reads=a.get("chunk_reads"),
                            _parsed=pr, **common)
            result["expression"] = str(em.path)
            result["expression_value_type"] = em.value_type
            if em.sidecar and Path(em.sidecar).exists():
                result["expression_files"] = json.loads(Path(em.sidecar).read_text()).get("files")
        result["qc_summary"] = str(write_summary(out))
        if not a.get("keep_tmp") and not a.get("tmp_dir"):
            shutil.rmtree(out / "tmp", ignore_errors=True)
    except PrepareError as exc:
        log.error("%s", exc)
        result = {"status": "ERROR", "message": str(exc), "out": str(out)}
        print(json.dumps(result, indent=1, ensure_ascii=False))
        return 1
    print(json.dumps(result, indent=1, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="cropmetacast prepare", description="Raw data -> CropMetaCast model inputs",
                                epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(p)
    return run_args(p.parse_args(argv))
