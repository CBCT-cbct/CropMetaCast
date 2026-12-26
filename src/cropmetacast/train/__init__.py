"""cropmetacast.train -- train, evaluate and apply per-metabolite models for a new population with the
procedure of the article, in one call.

    from cropmetacast.train import train
    res = train("genotypes.vcf.gz", "metabolites.csv", transcriptome=None, out="my_run",
                species="rice", tissue="leaf", n_jobs=4)

Command line (registered by the core command-line module through register_cli):

    cropmetacast train --genotypes genotypes.vcf.gz --metabolites metabolites.csv --out my_run --species rice --tissue leaf
    cropmetacast train --genotypes reads/ --species rice --metabolites metabolites.csv --out my_run   # raw reads

Raw genotype data (FASTQ, BAM/CRAM, a sample sheet, a folder of reads, or SRR/ERR/DRR accessions) are first
genotyped over the whole genome by cropmetacast.prepare (--sites all); raw RNA-seq reads given as the transcriptome
are quantified by cropmetacast.prepare (ln(TPM + 1)). The models written to OUT/models can be used later with
`cropmetacast predict --models-dir OUT --genotype new_lines.vcf.gz --out results/`.

Model algebra: cropmetacast/train/_production.py is analysis/11_production_models/rice_production_lib.py
unchanged (SHA-256 df2c694664f846fcbf0335f1dceb1433a9161323c64c6e1ad86b7e75b53960fb). Expectation:
analysis/02_expectation_ED_A1 definitions (expectation.py). Per-line reliability: reliability.py.
Requires scikit-learn (elastic net and RBF kernels), as the analysis code does.
"""
from __future__ import annotations

from pathlib import Path

from .io import TrainingData, TrainInputError, assemble
from .pipeline import CANDIDATE_ORDER, DEFAULT_GRID, BASE_SEED, run
from .reliability import LineReliability, gblup_reliability, line_reliability, relatedness_indices, reliability_for_card

PRODUCTION_LIB_SHA256 = "df2c694664f846fcbf0335f1dceb1433a9161323c64c6e1ad86b7e75b53960fb"

__all__ = ["train", "train_arrays", "register_cli", "run_cli", "gblup_reliability", "relatedness_indices",
           "reliability_for_card", "line_reliability", "LineReliability", "TrainingData", "TrainInputError",
           "CANDIDATE_ORDER"]


def train_arrays(data, out=None, dataset="trained", species="", tissue="", population="", candidates=None, n_folds=5,
                 n_repeats=2, seed=BASE_SEED, n_jobs=1, grid=DEFAULT_GRID, grm="standardized", interval="rank",
                 n_clusters=None, folds=None, r_threshold=0.3, ed_threshold=0.20, write_models=True, log=print, **kw):
    """Run the procedure on a TrainingData object; write the report, record and model files to `out`."""
    result = run(data, candidates=candidates, n_folds=n_folds, n_repeats=n_repeats, seed=seed, n_jobs=n_jobs, grid=grid,
                 grm_method=grm, interval=interval, n_clusters=n_clusters, folds=folds, log=log, **kw)
    files = {}
    if out is not None:
        from .bundle import write_models as _write_models
        from .report import write_outputs
        out = Path(out)
        cards = None
        if write_models:
            cards = _write_models(result, data, out / "models", dataset, species=species, tissue=tissue,
                                  population=population or dataset)
            files["models"] = str(out / "models")
        files.update(write_outputs(result, data, out, cards=cards, r_thr=r_threshold, ed_thr=ed_threshold))
        log(f"Report: {files['report']}")
    result["files"] = files
    return result


def _items(value):
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [str(value)]
    return [str(v) for v in value]


def _is_processed(item, purpose):
    """True for a processed genotype or expression file that train reads itself; False for raw data (reads, BAM/CRAM,
    folders, sample sheets, accessions), which go to cropmetacast.prepare first."""
    from ..readers import classify_input
    kind = classify_input(item)
    if kind in ("vcf", "plink", "hapmap", "npz", "bcf"):
        return True
    if kind == "table" and Path(item).is_file():
        try:
            from ..prepare.inputs import _looks_like_sheet
        except ImportError:
            return True
        import re
        rows = []
        if Path(item).suffix.lower() in (".tsv", ".txt", ".csv"):
            with open(item, encoding="utf-8-sig", errors="replace") as fh:
                for i, line in enumerate(fh):
                    if i > 60:
                        break
                    if line.strip() and not line.startswith("#"):
                        rows.append(re.split(r"\t|,", line.rstrip("\r\n")))
        return not _looks_like_sheet(rows, Path(item).parent)
    return False


def _prepare_module():
    try:
        from .. import prepare
    except ImportError as exc:
        raise TrainInputError("Raw data need the module cropmetacast.prepare (pip install \"cropmetacast[prepare]\" and "
                              f"the tools of environment.yml), or give a processed file ({exc}).") from exc
    return prepare


def _prefilter_vcf(vcf, log):
    """Loose pre-filter of a whole-genome VCF before it is read (memory): sites with more than 50% missing calls or a
    minor allele frequency below 0.01 over all samples are dropped with bcftools. Marker quality control of train
    (call rate >= 0.9, MAF >= 0.05 over the lines used) is stricter and decides which markers are used."""
    import subprocess
    from ..prepare._util import tool_path
    bcftools = tool_path("bcftools", required=False)
    if not bcftools:
        return vcf
    out = Path(str(vcf).replace(".vcf.gz", ".prefiltered.vcf.gz"))
    if not out.exists():
        subprocess.run([bcftools, "view", "-i", "F_MISSING<=0.5 && MAF>=0.01", "-Oz", "-o", str(out) + ".tmp", str(vcf)],
                       check=True, capture_output=True)
        Path(str(out) + ".tmp").rename(out)
    log(f"Whole-genome VCF pre-filtered for reading (call rate >= 0.5, MAF >= 0.01): {out.name}")
    return out


def prepare_genotypes(genotypes, species, out, threads=4, log=print, **options):
    """Processed genotype file for train: a processed file is returned as given (BCF converted to VCF.gz); raw data
    are genotyped over the whole genome by cropmetacast.prepare (sites='all') into OUT/prepared/. Returns
    (path, source record)."""
    items = _items(genotypes)
    if len(items) == 1 and _is_processed(items[0], "genotype"):
        path = items[0]
        if path.lower().endswith(".bcf"):
            from ..readers import bcf_to_vcf
            path = str(bcf_to_vcf(path, Path(out) / "prepared"))
        return path, dict(kind="processed file", file=Path(items[0]).name)
    if not species:
        raise TrainInputError("Raw genotype data need --species (rice, maize or canola): it chooses the reference "
                              "genome for alignment and variant calling.")
    prepare = _prepare_module()
    folder = Path(out) / "prepared"
    log(f"Raw genotype data: whole-genome variant calling with cropmetacast.prepare into {folder}")
    vcf = prepare.genotypes(items, species, sites="all", out_dir=str(folder), threads=threads,
                            **{k: v for k, v in options.items() if v is not None})
    vcf = Path(vcf)
    source = dict(kind="cropmetacast.prepare --sites all", species=species, vcf=vcf.name)
    manifest = folder / "prepare_manifest.json"
    if manifest.exists():
        import json
        ref = (json.loads(manifest.read_text()).get("genotype") or {}).get("reference") or {}
        source.update(reference_fasta=ref.get("fasta"), assembly=ref.get("assembly"), reference_source=ref.get("source"))
    if vcf.name.startswith("genotypes_wholegenome"):
        vcf = _prefilter_vcf(vcf, log)
    return str(vcf), source


def prepare_expression(transcriptome, species, tissue, out, threads=4, log=print, **options):
    """Processed expression file for train: raw RNA-seq data are quantified by cropmetacast.prepare (the NPZ of the
    main matrix, ln(TPM + 1), or log2(RPKM + 1) for canola, is used)."""
    items = _items(transcriptome)
    if not items:
        return None
    if len(items) == 1 and _is_processed(items[0], "expression"):
        return items[0]
    if not species:
        raise TrainInputError("Raw RNA-seq data need --species (rice, maize or canola).")
    prepare = _prepare_module()
    folder = Path(out) / "prepared"
    log(f"Raw RNA-seq data: quantification with cropmetacast.prepare into {folder}")
    res = prepare.expression(items, species, tissue or None, str(folder), threads,
                             **{k: v for k, v in options.items() if v is not None})
    path = Path(getattr(res, "path", res))
    npz = path.with_suffix(".npz")
    return str(npz if npz.exists() else path)


def train(genotypes, metabolites, transcriptome=None, out="cropmetacast_train", dataset="trained", species="",
          tissue="", population="", genotype_coding="0/1/2", genotype_orientation="lines_by_markers",
          metabolite_transform="none", call_rate=0.9, maf=0.05, max_reads=None, reference_fasta=None, **kw):
    """One call from files to report: read and align the inputs, train, evaluate and predict. Genotypes and
    transcriptome can be processed files or raw data (cropmetacast.prepare; max_reads and reference_fasta are passed
    to it)."""
    log = kw.pop("log", print)
    threads = max(1, int(kw.get("n_jobs") or 1))
    raw_opts = dict(max_reads=max_reads, reference_fasta=reference_fasta)
    gpath, gsource = prepare_genotypes(genotypes, species, out, threads, log, **raw_opts)
    tpath = prepare_expression(transcriptome, species, tissue, out, threads, log, max_reads=max_reads)
    data = assemble(gpath, metabolites, tpath, genotype_coding=genotype_coding,
                    genotype_orientation=genotype_orientation, metabolite_transform=metabolite_transform,
                    call_min=call_rate, maf_min=maf, species=species, tissue=tissue, dataset=dataset, log=log)
    data.info["genotype_source"] = gsource
    return train_arrays(data, out=out, dataset=dataset, species=species, tissue=tissue, population=population, log=log, **kw)


# ------------------------------------------------------------------------------------------ command line
def register_cli(subparsers):
    """Add the `train` sub-command to the cropmetacast command-line parser."""
    p = subparsers.add_parser("train", help="Train per-metabolite models for a new population (procedure of the article) "
                                            "and predict the lines without metabolite values")
    p.add_argument("--genotypes", required=True, nargs="+",
                   help="all lines: VCF, BCF, PLINK, HapMap, CSV/TSV/XLSX (lines x markers) or NPZ; or raw data (FASTQ, "
                        "BAM/CRAM, a folder of reads, a sample sheet, SRR/ERR/DRR accessions), genotyped over the whole "
                        "genome by cropmetacast.prepare (needs --species)")
    p.add_argument("--metabolites", required=True, help="lines x metabolites (CSV/TSV/XLSX/NPZ); empty = not measured")
    p.add_argument("--transcriptome", nargs="+",
                   help="optional, lines x transcripts, same lines (values on the scale to model, e.g. ln(TPM+1)); or "
                        "RNA-seq reads, quantified by cropmetacast.prepare")
    p.add_argument("--max-reads", type=int, help="raw data: use only the first N reads (pairs) of each sample")
    p.add_argument("--reference-fasta", help="raw data: genome FASTA to align to instead of the reference that "
                                             "cropmetacast.prepare downloads for --species")
    p.add_argument("--out", required=True, help="output folder (report, tables, record, model files)")
    p.add_argument("--dataset", default="trained", help="name of the training population (model IDs start with it)")
    p.add_argument("--species", default="")
    p.add_argument("--tissue", default="")
    p.add_argument("--candidates", help="comma-separated subset of " + ",".join(CANDIDATE_ORDER) + " (default: all available)")
    p.add_argument("--folds", type=int, default=5, dest="n_folds")
    p.add_argument("--repeats", type=int, default=2, dest="n_repeats")
    p.add_argument("--seed", type=int, default=BASE_SEED)
    p.add_argument("--n-jobs", type=int, default=1, dest="n_jobs")
    p.add_argument("--grm", choices=("standardized", "vanraden1"), default="standardized",
                   help="relationship matrix: standardized VanRaden with Gower scaling (default; E_D analysis, Rice210) "
                        "or vanraden1 (VanRaden method 1, as the released HZAU models)")
    p.add_argument("--interval", choices=("rank", "interpolated"), default="rank",
                   help="90%% interval: finite-sample rank ceil((n+1) x 0.9) (default) or the interpolated quantile "
                        "of the released rice cards")
    p.add_argument("--grid", default=DEFAULT_GRID, help="hyperparameter grid configuration (v1.0 ... v1.3b; default the "
                                                        "released grid v1.3b, not extended automatically)")
    p.add_argument("--metabolite-transform", choices=("none", "log2", "log2p1"), default="none")
    p.add_argument("--genotype-coding", choices=("0/1/2", "-1/0/1"), default="0/1/2")
    p.add_argument("--genotype-orientation", choices=("lines_by_markers", "markers_by_lines"), default="lines_by_markers")
    p.add_argument("--maf", type=float, default=0.05)
    p.add_argument("--call-rate", type=float, default=0.9)
    p.add_argument("--r-threshold", type=float, default=0.3,
                   help="recommendation 'predict' needs cross-validated r >= this (default 0.3)")
    p.add_argument("--ed-threshold", type=float, default=0.20,
                   help="... and E_D >= this (default 0.20); below it: 'predict, confirm on a subset'")
    p.set_defaults(_run=run_cli)
    return p


def _stderr(*parts):
    import sys
    print(*parts, file=sys.stderr, flush=True)


def run_cli(args):
    """Execute the `train` sub-command from parsed arguments (dict or argparse.Namespace); returns a status dict."""
    a = dict(vars(args)) if not isinstance(args, dict) else dict(args)
    a.pop("_run", None)
    a.pop("command", None)
    cand = a.pop("candidates", None)
    if cand:
        a["candidates"] = [c.strip() for c in cand.split(",") if c.strip()]
    for k in ("models_dir",):
        a.pop(k, None)
    genotypes = a.pop("genotypes")
    transcriptome = a.pop("transcriptome", None)
    if isinstance(genotypes, (list, tuple)) and len(genotypes) == 1:
        genotypes = genotypes[0]
    if isinstance(transcriptome, (list, tuple)) and len(transcriptome) == 1:
        transcriptome = transcriptome[0]
    a.setdefault("log", _stderr)          # the command prints its result as JSON on stdout; progress goes to stderr
    try:
        res = train(genotypes, a.pop("metabolites"), transcriptome,
                    out=a.pop("out"), r_threshold=a.pop("r_threshold"), ed_threshold=a.pop("ed_threshold"),
                    call_rate=a.pop("call_rate"), maf=a.pop("maf"), **a)
    except (TrainInputError, ValueError) as exc:
        return dict(status="REFUSE", message=str(exc))
    except Exception as exc:                 # e.g. cropmetacast.prepare could not process raw data
        if type(exc).__name__ != "PrepareError":
            raise
        return dict(status="REFUSE", message=str(exc))
    pf = res["files"]["predictability"]
    return dict(status="OK", report=res["files"]["report"], record=res["files"]["record"],
                models=res["files"].get("models"), n_metabolites=int(len(pf)),
                n_predictive=int((pf.predictive_ability == "yes").sum()),
                recommendation_counts={k: int(v) for k, v in pf.recommendation.value_counts().items()})
