"""cropmetacast.prepare: raw sequencing data and accessions -> the genotype and expression inputs of the models.

    from cropmetacast import prepare
    vcf = prepare.genotypes("reads/", "rice", out_dir="prepared", threads=8)
    tpm = prepare.expression(["SRR10863304"], "maize", tissue="leaf", out_dir="prepared", max_reads=5_500_000)
    tpm.path, tpm.value_type      # the matrix and "TPM"; tpm itself also works as a path

Command line: `cropmetacast prepare ...` (registered in the main command line through register_cli) or
`python -m cropmetacast.prepare ...`. External tools (minimap2, bwa-mem2, samtools, bcftools, htslib, kallisto,
sra-tools) come from environment.yml or the container files (Dockerfile, cropmetacast.def); see docs/raw_inputs.md.
"""
from ._util import PrepareError, tool_report
from .catalog import EXPRESSION_COMPATIBILITY, MARKER_SETS, SPECIES
from .cli import register_cli, run_args
from .expression import PreparedMatrix, expression
from .genotype import genotypes

__all__ = ["genotypes", "expression", "PreparedMatrix", "register_cli", "run_args", "PrepareError", "tool_report",
           "SPECIES", "MARKER_SETS", "EXPRESSION_COMPATIBILITY"]
