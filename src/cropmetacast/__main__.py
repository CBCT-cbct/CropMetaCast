"""Offline command-line entry point: python -m cropmetacast (or the cropmetacast command).

Optional modules (cropmetacast.train, cropmetacast.prepare) add their own sub-commands: each exposes
register_cli(subparsers), which adds its parser(s) and sets a handler with parser.set_defaults(_handler=function)
(or _run=function). The handler receives the parsed arguments (argparse.Namespace) and returns a result dict (printed
as JSON like the other commands) or an exit code. When a module is not installed, its command explains how to install it.
"""
from __future__ import annotations
import argparse
import importlib
import json
import sys

OPTIONAL_MODULES = {
    "train": ("cropmetacast.train", "Train per-metabolite models on your own population with the method of the article "
                                    "and predict new lines"),
    "prepare": ("cropmetacast.prepare", "Process raw data: sequencing reads or SRA runs to SNP genotypes, RNA-seq reads "
                                        "to an expression matrix"),
}
INSTALL_HINT = ("The command '{name}' needs the module {module}, which is not installed in this copy of CropMetaCast "
                "({reason}). Install it with pip install \"cropmetacast[{name}]\" and run the command again.")


def _input_options(parser):
    parser.add_argument("--genotype-path", help="genotype file when PATH holds the expression (maize)")
    parser.add_argument("--value-type", help="expression scale, e.g. TPM, FPKM, counts, 'log1p TPM', 'log2(TPM+1)', "
                                             "'log2(RPKM+1)' (default: recognised from the values)")
    parser.add_argument("--tissue", help="tissue of the samples (leaf, kernel, grain, flag_leaf, shoot)")
    parser.add_argument("--species", help="maize, rice or canola")
    parser.add_argument("--lengths-path", help="transcript lengths, needed to turn counts into TPM")
    parser.add_argument("--coordinate-reference", help="genome assembly of the maize coordinates (AGPv3, B73 v4 or B73 v5)")
    parser.add_argument("--genotype-coding", help="genotype coding if not 0/1/2 (for example -1/0/1)")
    parser.add_argument("--no-panel-lookup", action="store_false", dest="allow_panel_lookup", default=True,
                        help="do not look up CUBIC lines by line ID")


def _species_options(parser, positional=True):
    """Options of the one-command prediction (predict --species ..., and its alias run)."""
    if positional:
        parser.add_argument("inputs", nargs="*", metavar="INPUT",
                            help="input files or run accessions; with --model, the one input file of that model")
    parser.add_argument("--genotype", nargs="+", metavar="G",
                        help="genotype data: VCF/VCF.gz/BCF, PLINK .bed, HapMap, CSV/TSV/XLSX table or NPZ; or raw data "
                             "(FASTQ, FASTA, BAM, CRAM, SRR/ERR/DRR accessions), processed by cropmetacast.prepare; "
                             "several files can be given")
    parser.add_argument("--expression", nargs="+", metavar="T",
                        help="expression matrix with gene or transcript IDs (lines in rows or columns; TPM, FPKM, "
                             "counts or log values), or RNA-seq reads / accessions; several can be given")
    parser.add_argument("--population", default="auto",
                        help="training population(s) to use: auto (all of the species, default), CUBIC, HZAU, Rice210, "
                             "IPK, RIPR or a dataset name; several separated by commas")
    parser.add_argument("--dataset", action="append", dest="datasets",
                        help="restrict to a dataset (CUBIC_kernel, CUBIC_leaf, HZAU_leaf, HZAU_grain, Rice210, IPK, "
                             "RIPR_leaf); can be repeated")
    parser.add_argument("--threads", type=int, help="threads for raw-data processing (default: up to 8)")
    parser.add_argument("--max-reads", type=int, help="raw data: use only the first N reads (read pairs) of each "
                                                      "sample (accessions are then downloaded only in part)")
    parser.add_argument("--chunk-reads", type=int, help="raw data: align in chunks of N read pairs (default 10 million); "
                                                        "running the same command again after an interruption keeps "
                                                        "the finished chunks")


def _optional_modules(sub):
    for name, (module_name, help_text) in OPTIONAL_MODULES.items():
        try:
            module = importlib.import_module(module_name)
            register = getattr(module, "register_cli")
        except Exception as exc:          # not installed, or installed without a working register_cli
            if isinstance(exc, ModuleNotFoundError) and exc.name not in (module_name, "cropmetacast"):
                reason = f"it needs the package {exc.name}"
            elif isinstance(exc, AttributeError):
                reason = "it has no register_cli"
            else:
                reason = "not found" if isinstance(exc, ModuleNotFoundError) else f"{type(exc).__name__}: {exc}"[:200]
            stub = sub.add_parser(name, help=f"{help_text} (not installed)", add_help=True)
            stub.add_argument("rest", nargs=argparse.REMAINDER)
            message = INSTALL_HINT.format(name=name, module=module_name, reason=reason)
            stub.set_defaults(_handler=lambda args, message=message, name=name: {
                "status": "REFUSE", "message": message, "warnings": [], "tool": name, "schema_version": "1.0"})
            continue
        register(sub)


def main(argv=None):
    from . import tools
    parser = argparse.ArgumentParser(
        prog="cropmetacast",
        description="CropMetaCast: per-metabolite prediction of crop metabolite levels from genotype and transcriptome "
                    "(offline). Quick start: cropmetacast predict --species rice --genotype my.vcf.gz --out results/")
    parser.add_argument("--models-dir", help="unpacked PlantMPA models folder, or the output folder of cropmetacast "
                                             "train to predict with the models trained there (default: "
                                             "$CROPMETACAST_MODELS, then PlantMPA_models_v1.0 in the "
                                             "current and home folders)")
    sub = parser.add_subparsers(dest="command", required=True)
    predict = sub.add_parser(
        "predict", help="Predict metabolite levels. With --species: every usable model of the species from genotype "
                        "(and expression) data, one Excel workbook; with --model: one model, one table",
        description="One command: cropmetacast predict --species rice --genotype my.vcf.gz --out results/ reads the "
                    "data (processed or raw; line names from the files), chooses every model that the supplied layers "
                    "and tissue allow, checks every line and writes predictions, 90% interval bounds, accuracies and "
                    "line checks to OUT/cropmetacast_results.xlsx and CSV files. One model: cropmetacast predict FILE "
                    "--model MODEL_ID --out table.csv (input in model order).")
    _species_options(predict)
    predict.add_argument("--model", dest="model_id", help="predict with this model only (single-model table)")
    predict.add_argument("--out", required=True, help="output folder (--species) or table file (--model)")
    _input_options(predict)
    run = sub.add_parser("run", help="Same as predict --species (one command for every usable model of a species)")
    _species_options(run, positional=False)
    run.add_argument("--species", required=True, choices=["maize", "rice", "canola"])
    run.add_argument("--tissue", help="tissue of the expression data, or of the models to run (leaf, kernel, grain, "
                                      "flag_leaf, shoot); default: all tissues for which the supplied layers suffice")
    run.add_argument("--out", required=True, help="output folder (must not already hold results)")
    run.add_argument("--value-type", help="expression scale (default: recognised from the values): maize TPM, FPKM, "
                                          "counts, 'log1p TPM', 'log2(TPM+1)'; RIPR RPKM, FPKM or 'log2(RPKM+1)'")
    run.add_argument("--lengths-path", help="maize transcript lengths, needed to turn counts into TPM")
    run.add_argument("--coordinate-reference", help="maize genotype assembly: AGPv3 (default), B73 v4 or B73 v5")
    run.add_argument("--genotype-coding", help="maize genotype coding if not 0/1/2 (for example -1/0/1)")
    models = sub.add_parser("models", help="Model repository (model index)")
    model_sub = models.add_subparsers(dest="action", required=True)
    listing = model_sub.add_parser("list", help="List maize models")
    listing.add_argument("--tissue")
    listing.add_argument("--target")
    listing.add_argument("--offset", type=int, default=0)
    listing.add_argument("--limit", type=int, default=20)
    registration = model_sub.add_parser("register", help="Add a validated model card to the local model index")
    registration.add_argument("card")
    inspect = sub.add_parser("inspect", help="Report what the tool recognises in an input file")
    inspect.add_argument("path")
    explain = sub.add_parser("explain", help="Show a model card: population, inputs, accuracy, interval, limitations")
    explain.add_argument("model_id")
    export = sub.add_parser("export", help="Convert a prediction table (CSV/XLSX) and keep its provenance record")
    export.add_argument("path")
    export.add_argument("--out", required=True)
    batch = sub.add_parser("predict-all", help="Predict every metabolite model of one dataset from inputs in model order")
    batch.add_argument("path")
    batch.add_argument("--dataset", required=True, help="CUBIC_kernel, CUBIC_leaf, Rice210, HZAU_leaf, HZAU_grain, IPK or RIPR_leaf")
    batch.add_argument("--out", required=True, help="output folder")
    batch.add_argument("--include-fallbacks", "--include-backup", action="store_true", dest="include_fallbacks",
                       help="also predict with the backup models (Rice210 genotype-only, maize leaf transcriptome-only)")
    _input_options(batch)
    check = sub.add_parser("check", help="Input check of one model (coverage, tissue, relatedness to the training lines)")
    check.add_argument("path")
    check.add_argument("--model", dest="model_id", required=True)
    _input_options(check)
    _optional_modules(sub)
    namespace = parser.parse_args(argv)
    handler = getattr(namespace, "_handler", None) or getattr(namespace, "_run", None)
    args = {k: v for k, v in vars(namespace).items() if k not in ("_handler", "_run")}
    models_dir = args.pop("models_dir", None)
    if models_dir:
        from .config import set_models_dir
        set_models_dir(models_dir)
    command = args.pop("command")
    if handler is not None:
        result = handler(namespace)
        if not isinstance(result, dict):
            return int(result or 0)
    elif command == "models":
        action = args.pop("action")
        if action == "list":
            result = tools.list_models(**args)
        else:
            try:
                from .registry import register_bundle
                value = register_bundle(args["card"])
                result = {"status": "OK", "message": "Model card validated and added to the model index.", "result": value}
            except Exception as exc:
                result = {"status": "REFUSE", "message": "The card could not be added; please check the card and its files.",
                          "error_type": type(exc).__name__}
    elif command in ("predict", "run"):
        result = _predict(tools, command, args)
    else:
        function = {"inspect": tools.inspect_file, "check": tools.check_applicability,
                    "predict-all": tools.predict_all, "explain": tools.explain_model,
                    "export": tools.export_results}[command]
        result = function(**args)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 2 if result.get("status") == "REFUSE" else 0


def _predict(tools, command, args):
    """predict --model: one model; predict --species and run: every usable model."""
    inputs = args.pop("inputs", None) or []
    if command == "predict" and args.get("model_id"):
        if args.get("genotype") or args.get("expression"):
            return {"status": "REFUSE", "tool": "predict", "schema_version": "1.0", "warnings": [],
                    "message": "With --model give the input file as PATH (and a maize genotype file with "
                               "--genotype-path); --genotype and --expression belong to predict --species."}
        if len(inputs) != 1:
            return {"status": "REFUSE", "tool": "predict", "schema_version": "1.0", "warnings": [],
                    "message": "With --model give exactly one input file."}
        keep = ("model_id", "out", "genotype_path", "value_type", "tissue", "species", "lengths_path",
                "coordinate_reference", "genotype_coding", "allow_panel_lookup")
        return tools.predict(path=inputs[0], **{k: args.get(k) for k in keep if k in args})
    if not args.get("species"):
        from .oneclick import trained_datasets
        if not trained_datasets():
            return {"status": "REFUSE", "tool": "predict", "schema_version": "1.0", "warnings": [],
                    "message": "Give --species (maize, rice or canola) to predict every usable model, or --model "
                               "MODEL_ID to predict with one model (--species can be left out with --models-dir set "
                               "to the output folder of cropmetacast train)."}
    genotype = list(args.get("genotype") or [])
    expression = list(args.get("expression") or [])
    if args.get("genotype_path"):
        genotype.append(args["genotype_path"])
    if inputs:
        from .readers import classify_input, looks_like_expression
        for item in inputs:
            kind = classify_input(item)
            if kind in ("raw", "accession"):
                return {"status": "REFUSE", "tool": "predict", "schema_version": "1.0", "warnings": [],
                        "message": f"Say whether {item} holds genotype or expression data: give raw data with "
                                   "--genotype (DNA reads) or --expression (RNA-seq reads)."}
            (expression if kind == "table" and looks_like_expression(item) else genotype).append(item)
    return tools.run(species=args["species"], out=args["out"], genotype=genotype or None, expression=expression or None,
                     tissue=args.get("tissue"), datasets=args.get("datasets"), population=args.get("population"),
                     value_type=args.get("value_type"), lengths_path=args.get("lengths_path"),
                     coordinate_reference=args.get("coordinate_reference"), genotype_coding=args.get("genotype_coding"),
                     threads=args.get("threads"), max_reads=args.get("max_reads"), chunk_reads=args.get("chunk_reads"))


if __name__ == "__main__":
    raise SystemExit(main())
