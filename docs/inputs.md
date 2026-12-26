# Input formats

`cropmetacast inspect <file>` reports what the tool recognises in a file (layer, identifier
namespace, value type, orientation) before any model is applied. Raw data (reads, BAM/CRAM, accessions) are described
in `docs/raw_inputs.md`; the inputs of `cropmetacast train` in `docs/train.md`.

## One command: `cropmetacast predict --species`

`--genotype` and `--expression` each take one or more inputs. Processed files are read directly; raw data are
processed first by `cropmetacast.prepare`.

| Input | Recognised by | Read as |
|---|---|---|
| VCF, VCF.gz | `.vcf`, `.vcf.gz`, `.vcf.bgz` | genotypes (GT field); sample names from the `#CHROM` line |
| BCF | `.bcf` | converted to VCF.gz with `pysam` or `bcftools view` (one of them must be installed) |
| PLINK | `.bed` (with `.bim` and `.fam`), SNP-major | genotypes; sample names from column 2 of `.fam` |
| HapMap | `.hmp`, `.hmp.txt` (optionally `.gz`) | genotypes; sample names from the header |
| Table | `.csv`, `.tsv`, `.txt` (optionally `.gz`), `.xlsx` | identifiers in the first column or in the header row (either orientation); line names from the other |
| NPZ | `.npz` | matrices in model order (as for `predict --model`, below) |
| Raw data | `.fastq`, `.fq`, `.fasta`, `.fa`, `.fna` (optionally `.gz`), `.bam`, `.cram`, `.sam`, a folder of such files, a sample sheet (TSV/CSV: `sample`, then files or run accessions; recognised because its second column names existing read files or accessions), or a run accession `SRR...`, `ERR...`, `DRR...` | handed to `cropmetacast.prepare.genotypes(inputs, species, sites, out_dir, threads)` (returns a VCF) or `cropmetacast.prepare.expression(inputs, species, tissue, out_dir, threads)` (returns an expression matrix); `sites` is a CSV of the model SNPs (chrom, pos, id, ref, alt, assembly, population); intermediate files go to `OUT/prepared/` |

**Models trained with `cropmetacast train`** (`--models-dir` set to the output folder of `train`): genotypes are read as
`train` reads them (VCF, PLINK, HapMap, table, NPZ) and matched to the training markers by marker ID (VCF, PLINK and
HapMap: chromosome_position); when the training genotypes came with alleles, swapped REF/ALT are turned round and other
alleles are missing. Expression values are matched by feature ID and used as given (on the scale used at training).
Raw reads are genotyped at the training markers (with the reference used at training).

Several genotype files (for example one per chromosome, or one per group of lines) are joined: the lines are the union
of the lines of all files, and a marker missing in one file is taken from another; a value that differs between two
files is set to missing, with a warning. Expression files are joined in the same way.

**Matching genotypes to the model markers.**

- Rice HZAU: chromosome and position on IRGSP-1.0, against `feature_ids/rice/HZAU_snps.csv` (columns chrom, pos, id,
  ref, alt; the dosage counts the alt allele). Chromosome names `1`, `01`, `chr1`, `Chr01` and `Os01` are read alike.
  A record whose REF is the model's alt allele is turned round (dosage 2 - d); a record whose alleles differ from the
  model SNP is treated as missing (check that the coordinates are on IRGSP-1.0); multi-allelic records are read for the
  two model alleles, and calls with another allele are missing; indels are skipped. Tables can be written with
  RiceVarMap SNP IDs (`vg0100001249`) or `chr01_1249`, as 0/1/2 or as nucleotide calls.
- Rice Rice210: a table of the 1,619 bins (`Bin1` ... `Bin1619`, 0/1/2). The bins are specific to the cross Zhenshan 97
  x Minghui 63; SNP files of other varieties cannot be turned into them.
- Canola IPK: a table of the 12,546 array SNPs by name (`feature_ids/canola/IPK_G_ids.txt`, 0/1/2 as in Data S1 of
  Knoch et al. 2021). The released data hold no genome positions and no alleles for these SNPs, so matching by
  position and checking the allele direction are not possible.
- Canola RIPR: the identifiers `gene:position:base` of `feature_ids/canola/RIPR_G_ids.txt` name the reference base of
  the RIPR gene model at that position, and the training genotypes count the non-reference alleles. A VCF must have
  CHROM = gene model, POS = position and REF = that base (records with another REF are missing); tables can hold 0/1/2
  or nucleotide calls (A, C, G, T, IUPAC heterozygotes such as R, or two letters such as A/G). The genotypes must be
  called from leaf mRNA-seq reads on the RIPR gene models.
- Maize CUBIC: as for `predict --model` (below).

Missing genotypes stay missing and each model fills them with the training mean of the marker, as at fitting. A line
with less than 90% of the markers of a population is not predicted with its models, and below 98% it gets a warning.

**Expression scale.** Without `--value-type`, the scale is recognised from the values: non-negative integers of 30 and
more are read counts; values above 50 are on a linear scale (TPM for maize, RPKM for canola); values below 0 are on a
log2 scale without a pseudocount; other values are on a log scale with a pseudocount of 1, and the base (e, 2 or 10) is
the one that brings the values of the expressed genes closest to those of the training lines (median |z| with the
training mean and standard deviation of each gene). The recognised scale and the evidence are written to the readme
sheet. Linear values are taken as TPM (maize) or RPKM (canola); FPKM given with `--value-type FPKM` is turned into TPM
over the supplied transcripts for maize (exact only when every transcript was quantified) and taken as RPKM for canola.
Maize read counts need transcript lengths (`--lengths-path`); canola read counts and TPM cannot be converted to the
RIPR scale. Rice210 and IPK expression data are not used (their platforms cannot be reproduced for new lines).

## Maize (CUBIC models)

These rules apply to all commands, including `predict --species maize`.

**Transcriptome (T).** The leaf models were trained on kallisto 0.50.1 TPM (k = 31, paired-end
defaults; the first 5.5 million read pairs per library) against 39,756 B73 RefGen_v5
representative transcripts (`feature_ids/maize/B73v5_primaryT_39756.fa.gz` in the models record,
SHA-256 `188d814c8b11f0e68fe9a6ecc288387745e16994c4d4bfd603be55715756a966` for the uncompressed FASTA):

```
kallisto index -i B73v5_primaryT_39756.idx -k 31 B73v5_primaryT_39756.fa
kallisto quant -i B73v5_primaryT_39756.idx -o OUT R1.fastq.gz R2.fastq.gz
```

Supply `abundance.tsv` (TPM) or a TPM matrix (genes x samples or samples x genes; CSV, TSV, TXT,
XLSX or NPZ). Values are converted internally to log1p(TPM). Coverage is computed over the 23,964
transcripts the leaf models use; supplying all of them gives 100%. Transcript IDs must match the
`_T` representative transcript; gene-level v5 IDs (`Zm00001eb...`) are accepted only when the
values come from that transcript; v4 IDs (`Zm00001d...`) are mapped to v5 with
`resources/maize/B73v4_to_B73v5.tsv` (one-to-many mappings are not duplicated). Raw counts need
transcript lengths (`--lengths-path`); FPKM is not accepted as TPM. Log-scale input must be
declared with `--value-type` (`log1p TPM`, `log2(TPM+1)` or `log2TPM`).

**Genotype (G).** 0/1/2 dosage at the 90,256 CUBIC grid markers on B73 AGPv3
(`feature_ids/maize/CUBIC_G_markers_AGPv3.csv`; dosage counts the second listed HapMap allele).
VCF/VCF.gz, HapMap, PLINK BED/BIM/FAM, `.raw`, CSV/TSV/XLSX and NPZ are read. When REF/ALT or
HapMap alleles are given, orientation is checked against the panel alleles and flipped if needed;
plain dosage without alleles gives a WARN. v4 or v5 coordinates are lifted to AGPv3 with the chain
files in `resources/maize/`; a different SNP in the same 20-kb window is never used in place of a
grid marker. Separate expression and genotype files: `--genotype-path`.

**Line IDs only.** A CSV with a `line_id` column of CUBIC line IDs (`MG_...`) makes the tool look
up the measured CUBIC data of those lines. This needs the public CUBIC panel matrices
(`geno/cubic_grid20kb.npz` and `results/cubic_T_log1pTPM_390lines.npz`) in the folder given by
the environment variable `CROPMETACAST_DATA`; these predictions are for training lines and are not
an external validation.

Leaf G+T models require both layers. With T only, the G+T model returns REFUSE and names its
transcriptome-only backup model (`..._T`), which `predict --model` runs only when selected explicitly
(`predict --species` chooses it automatically). Kernel models use G only.

## Rice and canola final models: `check`, `predict --model` and `predict-all`

These commands take an NPZ whose matrices are already in model feature order:

| Key | Content |
|---|---|
| `G` | samples x markers, 0/1/2 dosage, missing as NaN |
| `T` | samples x genes or probe sets, on the scale given in the card (`normalization`) |
| `samples` | sample IDs (fixed-length strings) |
| `dataset` | `HZAU_leaf`, `HZAU_grain`, `Rice210`, `IPK` or `RIPR_leaf` |
| `species` | `rice` or `canola` |
| `tissue` | required for models that use T, must match the model |
| `t_platform` | platform of T (see `registry/datasets.json`, `platform.T`) |
| `g_source` | RIPR only: `rnaseq_same_snp_set` (genotypes called from leaf RNA-seq on the same SNP set) |
| `g_ids`, `t_ids` | feature identifiers of the columns of `G` and `T` (recommended) |
| `g_present`, `t_present` | optional boolean vectors of measured features (coverage) |

Feature identifiers and their order are in `feature_ids/rice/` and `feature_ids/canola/` of the
models record and can be read with `cropmetacast.multispecies.model_feature_ids(dataset)`. When
`g_ids`/`t_ids` are supplied, a wrong identifier or order is refused; without them the matrices
are taken as aligned and the result records that identifiers were not verified.

| Dataset | Species | Tissue | G features | T features |
|---|---|---|---|---|
| HZAU_leaf | rice | leaf | 63,582 | – |
| HZAU_grain | rice | grain | 63,582 | – |
| Rice210 | rice | flag leaf | 1,619 | 24,994 |
| IPK | canola | 14-day seedling shoot | 12,546 | 19,479 |
| RIPR_leaf | canola | leaf | 353,955 | 116,098 |

Input-check rules: genotype match below 90% is refused and below 98% warned; transcriptome
coverage below 90% is refused for rice and canola (below 80% refused and below 95% warned for
maize); samples whose largest relatedness to the training lines is below the 5th percentile of
the training lines' leave-one-out values are reported as outside the training population. Models
that use T need a declared, matching tissue. When T is not usable but a valid genotype is given,
the Rice210 result names the genotype-only backup model (`..._G_only`), which `predict --model` runs only
when selected explicitly (`predict --species` chooses it automatically); canola has no genotype-only backup models.
