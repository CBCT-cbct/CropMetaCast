# CropMetaCast

CropMetaCast predicts the levels of individual metabolites in maize, rice and canola lines from their genotype (G),
their transcriptome (T) or both. It uses the 3,274 per-metabolite models of the model repository PlantMPA models
(release v1.0): each model has a model card with its cross-validated accuracy, a 90% prediction interval where one was
calibrated, its training population and the input it expects. Before predicting, the tool runs an input check of every
line (marker coverage, tissue, genomic relatedness to the training lines).

## Quick start: three ways to use it

**1. Predict from a VCF (or another genotype file).** Lines of a species covered by the models:

```bash
cropmetacast predict --species rice --genotype my_lines.vcf.gz --out results/
```

Output: `results/cropmetacast_results.xlsx` (predictions of every usable metabolite model, 90% interval bounds, one
sheet per metabolite and line check; see "What you get"). Resources: a laptop; rice and maize runs take seconds to a
few minutes and less than 2 GB of memory; the canola RIPR models (353,955 SNPs, 116,098 genes) need about 5 GB.

**2. Predict from raw reads.** FASTQ files, BAM/CRAM, a folder of reads, a sample sheet or SRA/ENA run accessions:

```bash
cropmetacast predict --species rice --genotype SRR1239605 SRR1239608 --out results/
cropmetacast predict --species rice --genotype samples.tsv --threads 8 --out results/     # sample<TAB>R1<TAB>R2 per line
```

The reads are aligned and genotyped at the model SNPs by `cropmetacast.prepare` (intermediate files and a quality
page in `results/prepared/`), then predicted as in 1. Resources (4 cores, measured): rice genome download and index
once (about 2 minutes, 1.2 GB disk in the cache); per rice resequencing sample about 1.5–2.5 minutes of alignment per
million read pairs (a full HZAU run of 6.3 million pairs about 15–20 minutes; 1.5 minutes with 16 cores) and about
0.2 GB of temporary disk per million pairs; maize genotypes from reads need the B73 AGPv3 genome index (4.8 GB disk;
building it took 13.8 GB of memory and aligning about 13 GB with 16 threads, so plan 16 GB; 33 million read pairs were
aligned and genotyped in 24 minutes with 16 cores). Details and the other species: `docs/raw_inputs.md`, section 6. Running the
same command again after an interruption resumes (`--chunk-reads` sets the size of the alignment chunks that are
kept); `--max-reads N` uses only the first N read pairs of each sample. Raw data need the tools of `environment.yml`
(or the container). A line needs at least 90% of the model SNPs; a few million read pairs of a position-sorted run
are not enough (the first reads cover only some chromosomes), and neither is a whole run of about 3x depth (a full HZAU
run of 6.3 million pairs called 75–81% of the HZAU SNPs, and 40 million read pairs of a CUBIC founder, about 5x, 84%
of the CUBIC SNPs; see `docs/raw_inputs.md`, section 9).

**3. A new population: train, then predict.** Genotypes of all lines and metabolite values of the measured lines:

```bash
cropmetacast train --genotypes all_lines.vcf.gz --metabolites metabolites.csv --species rice --tissue leaf \
                   --dataset MyPanel --n-jobs 8 --out my_models/
cropmetacast predict --models-dir my_models/ --genotype new_lines.vcf.gz --out results/
```

`train` applies the procedure of the article (expected accuracy E_D, model selection by nested cross-validation, 90%
intervals) and writes `my_models/cropmetacast_train_report.xlsx` (which metabolites are predictable, a recommendation
to predict or measure each, predictions for the genotyped lines without metabolite values) and `my_models/models/`, a
models folder that `predict --models-dir` uses like the released one. Raw reads can be given to `--genotypes` (with
`--species`): they are genotyped over the whole genome by `cropmetacast prepare --sites all` first, and raw reads of new
lines given to `predict --models-dir` are genotyped at the training markers. Resources: a G-only population of a few
hundred lines and metabolites trains in minutes; with transcriptomes and all seven model types it takes much longer
(Rice210, 210 lines, 683 metabolites: 49 minutes on 24 processes). Whole-genome calling from reads takes the alignment
time of 2 per sample. See `docs/train.md`.

| Option of `predict` | Meaning |
|---|---|
| `--species` | `maize`, `rice` or `canola` (can be left out with `--models-dir` set to the output of `train`) |
| `--genotype` | one or more genotype files, or raw data |
| `--expression` | one or more expression matrices, or RNA-seq reads; needs `--tissue` |
| `--tissue` | tissue of the expression data (`leaf`, `kernel`/`grain`, `flag_leaf`, `shoot`); without expression data it restricts the models to that tissue |
| `--population` | `auto` (default: every training population of the species), or `CUBIC`, `HZAU`, `Rice210`, `IPK`, `RIPR`, or a dataset name; several separated by commas |
| `--value-type` | scale of the expression values; by default recognised from the values (see Inputs) |
| `--threads`, `--max-reads`, `--chunk-reads` | raw-data processing: threads, first N read pairs per sample, alignment chunk size |
| `--models-dir` (before `predict`) | the models folder: the released `PlantMPA_models_v1.0`, or the output folder of `cropmetacast train` |
| `--out` | a new folder for the results |

`cropmetacast run` is the same command. In Python: `cropmetacast.tools.run(species="rice", genotype="my.vcf.gz", out="results")`.

The command reads the files, takes the line names from them (VCF header, PLINK `.fam`, HapMap header, the row or
column names of a table, or the sample sheet), matches the markers and genes to those of the models, chooses every
model that the supplied data and tissue allow, checks every line and predicts. Nothing has to be renamed, numbered or
put in model order.

### What you get

`results/cropmetacast_results.xlsx`, and the same tables as CSV files:

| Sheet | Content |
|---|---|
| `predictions` | lines x metabolites: the predicted level. Named metabolites have their name as column name; unnamed features keep their code |
| `lower_90`, `upper_90` | lower and upper bounds of the 90% prediction interval (empty where the model has no interval) |
| `metabolites` | one row per metabolite: model, final or backup model, model type, data layers used, cross-validated r and R2 (random and relatedness-based splits), interval half-width and coverage, predictable or not predictable, result of the input check |
| `lines` | one row per line and training population: marker (and expression) coverage, largest genomic relationship to the training lines, inside or outside the training population, per-line `reliability` (below), warnings |
| `readme` | what the values mean; the input notes of this run |

The predicted values are on the scale of the training data of each model (for most models log2 relative signal or
relative peak area; see the `unit` column). They are relative levels, comparable between lines for the same
metabolite, not absolute concentrations. `run_provenance.json` records the inputs and their SHA-256 checksums, the
options, the models release and the tool version.

The `reliability` column is the mean, over the predictable models used for the line, of the per-line reliability of
the genomic prediction (0 to 1; exact for GBLUP-type models and the reliability of the GBLUP model of the same
metabolite, "GBLUP proxy", for the other model types; the readme sheet says which). Use it to rank lines within a
population: lines with higher reliability were predicted more accurately in held-out tests, but the value is not an
estimate of the accuracy of a line, and for lines from another population it understates the loss. It is empty for
the maize models and where no model has a reliability (canola WK, ENET and KRR). See `docs/reliability.md`.

A metabolite whose final model has no predictive ability (random-split cross-validated R2 at most 0; 182 of the 2,528
rice and canola final models and 152 of the 642 Rice210 backup models) is labelled `not predictable`; its value is
the training-population mean and carries no information on differences between lines. When a final model needs a
layer that was not supplied, its backup model is used where one exists: the Rice210 genotype-only models when no
usable transcriptome is given, the maize leaf transcriptome-only models when no genotype is given.

## Inputs

Each layer can be given as processed files or as raw data, and several files can be given for one layer (for example
one VCF per chromosome, or one file per group of lines; lines and markers are joined).

**Genotypes, processed.** VCF, VCF.gz, BCF (needs `bcftools` on the PATH or the Python package `pysam`), PLINK
`.bed/.bim/.fam`, HapMap, a table (CSV, TSV, TXT or XLSX; lines in rows or in columns) or an NPZ in model order.

| Population | How the genotypes are matched |
|---|---|
| Rice HZAU | by chromosome and position on IRGSP-1.0 to the 63,582 SNPs of `feature_ids/rice/HZAU_snps.csv` (chrom, pos, id, ref, alt); chromosome names `1`, `chr1`, `Chr01` and `Os01` are read alike; when REF and ALT are the other way round the dosage is turned to count the ALT allele; calls with other alleles are treated as missing. Tables can use RiceVarMap SNP IDs or `chr01_1249` |
| Rice Rice210 | a table of the 1,619 parental bins (`Bin1` ... `Bin1619`). These bins are specific to the cross Zhenshan 97 x Minghui 63 and cannot be derived for other varieties |
| Canola IPK | a table of the 12,546 array SNPs by name (for example `Bn-A01-p5512`). The released data hold no genome positions for these SNPs, so they cannot be matched by position |
| Canola RIPR | the 353,955 SNPs called from leaf mRNA-seq reads on the RIPR gene models, identifier `gene:position:base` (the base is the reference base); a VCF with CHROM = gene model and POS = position, or a table of 0/1/2 or nucleotide calls (A, R, A/G ...). Array or genome-resequencing genotypes are not valid for these models |
| Maize CUBIC | VCF, HapMap, PLINK or a table at the 90,256 grid markers on B73 AGPv3 (v4 or v5 coordinates are lifted with the chain files of the model repository; `--coordinate-reference`); alleles are checked against the panel alleles |

Missing genotypes are filled with the training mean of the marker, as at fitting. A line with less than 90% of the
markers of a population is not predicted with its models; below 98% it gets a warning.

**Expression, processed.** A matrix with gene or transcript IDs in the first column or in the header (the orientation
is recognised). The scale is recognised from the values: read counts (integers), a linear scale (TPM for maize, RPKM or
FPKM for canola), or a log scale (log1p TPM, log2(TPM+1), log2(RPKM+1) ...); the base of a log scale is the one that
brings the values closest to those of the training lines. Give `--value-type` to set it (for example `TPM`, `FPKM`,
`counts`, `'log2(TPM+1)'`, `'log2(RPKM+1)'`).

- Maize leaf: kallisto TPM of the 39,756 B73 RefGen_v5 representative transcripts (`feature_ids/maize/B73v5_primaryT_39756.fa.gz`;
  see `docs/inputs.md`); v5 gene IDs and v4 gene IDs are mapped; counts need transcript lengths (`--lengths-path`);
  FPKM given with `--value-type FPKM` is turned into TPM over the supplied transcripts.
- Canola RIPR: log2(RPKM + 1) of the 116,098 RIPR gene models; RPKM or FPKM are converted.
- Rice210 (Affymetrix Rice Genome Array, 2008) and IPK (transcripts on the authors' own assembly gene models): these
  transcriptomes cannot be reproduced for new lines, so only the genotype models of these populations are used.

**Raw data.** FASTQ (`.fastq`, `.fq`, gzipped or not), FASTA, BAM, CRAM, a folder of such files, a sample sheet
(`sample<TAB>file1[<TAB>file2]` or `sample<TAB>accession`), or SRA/ENA/DDBJ run accessions (`SRR...`, `ERR...`,
`DRR...`) given to `--genotype` (DNA reads; for RIPR, leaf RNA-seq reads) or `--expression` (RNA-seq reads) are
processed by `cropmetacast.prepare` into a VCF at the model SNPs or an expression matrix (maize leaf: ln(TPM + 1);
RIPR: log2(RPKM + 1)), which are then read as above. The intermediate files and a quality-control page are written to
`results/prepared/`. Genotypes are called from a single read (minimum depth 1) and heterozygous calls are kept; the
quality page reports the share of genotypes from one read, the agreement to expect from it and the heterozygous rate,
and warns when more than 30% of the genotypes come from one read or, in inbred panels, more than 2% are heterozygous.
The RIPR route (canola genotypes and expression from leaf RNA-seq) is **experimental**: in the test, genotype calls
agreed with the RIPR training genotypes at about 82% of the sites. See `docs/raw_inputs.md`.

## Which lines can the models be used for

The models describe their training populations, and they predict best for lines that are related to them. The
populations, from Supplementary Table 1 of the article and the publications cited there:

| Population (species) | Material | Lines | Genotypes | Models |
|---|---|---|---|---|
| CUBIC (maize, *Zea mays*) | inbred progenies of a multi-parent population founded on 24 Chinese elite inbred lines: a complete diallel cross, six generations of intercrossing by open pollination and six generations of single-seed descent (Liu et al. 2020, Methods) | kernel models 1,327 lines; leaf models 390 lines with leaf transcriptomes (genomic components on 1,379 lines) | 90,256 SNPs on a 20-kb grid (B73 AGPv3.25) from whole-genome resequencing | 58 kernel (G), 23 leaf (G+T), 23 leaf backup (T only) |
| HZAU (rice, *Oryza sativa*) | cultivated rice accessions of the HZAU diversity panel, indica and japonica (Chen et al. 2014, 2016; RiceVarMap v2, Zhao et al. 2021) | leaf 524 accessions (297 indica, 155 japonica); grain 502 (278 indica, 151 japonica) (Supplementary Table 12e) | 63,582 SNPs from resequencing (IRGSP-1.0) | 840 leaf, 837 grain (G) |
| Rice210 (rice) | recombinant inbred lines of the cross Zhenshan 97 x Minghui 63 (Xie et al. 2010; Gong et al. 2013) | 210 lines | 1,619 parental bins, specific to this cross | 683 flag-leaf (G+T or G), 642 backup (G only) |
| IPK (canola, *Brassica napus*) | 475 pollinator lines and 2 male-sterile lines (Knoch et al. 2021) | 477 lines | 12,546 array SNPs (Darmor-bzh v4.1) | 154 shoot (145 G+T, 9 G only) |
| RIPR (canola) | diversity panel: 56 modern winter and 65 winter oilseed rape, 6 winter fodder, 121 spring oilseed rape, 26 swede and 14 exotic accessions (Harper et al. 2012; Kittipol et al. 2019) | 288 accessions | 353,955 SNPs called from leaf mRNA-seq reads | 14 leaf glucosinolates (G+T) |

How far the models reach, from the results of the article:

- Rice models trained on indica and japonica accessions together predicted each subspecies as well as models trained
  only on that subspecies (difference in median r −0.0006 to +0.0097; Supplementary Table 12e).
- Models trained on one subspecies predicted the other poorly: r 0.017–0.045, against 0.275–0.290 within a subspecies
  (Supplementary Table 12g).
- Maize kernel models applied to another population reached r 0.028–0.072, against 0.316–0.469 within a population
  (Supplementary Fig. 15; Supplementary Table 12h–p); the relatedness check of the tool would have warned for 93–99% of
  the lines of the other population.
- The models predict the tissue on which they were trained (Supplementary Fig. 15).

The broader the training population, the wider the range of lines its models can be used for. In practice: the HZAU
models can be used for indica and japonica rice cultivars related to the HZAU panel; the Rice210 models only for
progeny of Zhenshan 97 x Minghui 63; the CUBIC models for maize lines related to the 24 CUBIC founders; the IPK and
RIPR models for *B. napus* lines related to these panels. Other varieties of the same species can be predicted, and the
tool checks each line: it reports the largest genomic relationship of the line to the training lines and warns when it
is below the 5th percentile of the training lines' own values (leave-one-out), and for maize also when the line lies
outside the training lines in the principal components of the genotypes. Lines with a warning are still predicted, but
their predictions are less reliable.

The `reliability` column of the `lines` sheet ranks the lines within a population by how well the training lines
cover them. In held-out tests of the article's datasets, lines in the top third by reliability were predicted with a
higher median r than lines in the bottom third in 7 of 9 tests (by +0.09 to +0.19), but not in the flag-leaf
water-limited test, and the reverse for the flag-leaf response trait. When lines of one rice subspecies were predicted
with models of the other, their reliability fell together with the accuracy, but less than the accuracy did. So a low
reliability marks lines to treat with care, and a high reliability does not guarantee an accurate prediction; the
value is not an estimate of the accuracy (`docs/reliability.md`). To predict lines of a population far from all of
these, train models on that population with `cropmetacast train`.

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/CBCT-cbct/CropMetaCast.git
cd CropMetaCast
pip install .                       # predict from processed files (VCF, PLINK, HapMap, tables), train, per-line reliability
pip install ".[all]"                # + the test tools
mamba env create -f environment.yml && mamba activate cropmetacast   # everything, with the raw-data programs
```

`cropmetacast prepare` (raw reads) runs programs that are not Python packages (minimap2, bwa-mem2, samtools, bcftools,
htslib, kallisto 0.50.1, sra-tools): `environment.yml` installs them from bioconda, together with the Python packages
in the versions of the release tests (`requirements.txt`). `pip install ".[prepare]"` adds no program; `cropmetacast
prepare --check-tools` lists what is found. `Dockerfile` and `cropmetacast.def` (Apptainer) build a container from
`environment.yml` with the `cropmetacast` command as entry point (`docker build -t cropmetacast .`). The Apptainer
image was built from `cropmetacast.def` as it is and the test suite and the 188-model comparison passed inside it
(December 2026); the Docker image has not been built yet.

Download `PlantMPA_models_v1.0.zip` from the companion [PlantMPA v1.0 data record on Zenodo](https://doi.org/10.5281/zenodo.25650874), check it against
`SHA256SUMS`, unpack it, and point the package at it:

```bash
export CROPMETACAST_MODELS=/path/to/PlantMPA_models_v1.0      # Windows: set CROPMETACAST_MODELS=...
```

If the variable is not set, the package looks for a folder named `PlantMPA_models_v1.0` in the current directory and then in the home directory. `--models-dir` (before the
command) or, in Python, `cropmetacast.config.set_models_dir(path)` does the same; both also take the output folder of
`cropmetacast train`. References downloaded by `prepare` are cached in `$CROPMETACAST_CACHE` (default
`~/.cache/cropmetacast`).

## Other commands

```bash
cropmetacast models list --tissue kernel --limit 5                     # maize models and their accuracy
cropmetacast explain CUBIC_kernel_Raffinose                            # a model card
cropmetacast check   my_genotypes.vcf.gz --model CUBIC_kernel_Raffinose --tissue kernel
cropmetacast predict my_genotypes.vcf.gz --model CUBIC_kernel_Raffinose --tissue kernel --out raffinose.csv
cropmetacast predict leaf_TPM.csv --model CUBIC_leaf_Glucose_GT --genotype-path my_genotypes.vcf.gz --tissue leaf --out glucose.csv
cropmetacast predict-all rice_samples.npz --dataset Rice210 --out rice210_all/   # every model of one dataset, input in model order
cropmetacast inspect my_file.csv                                       # what the tool recognises in a file
```

`predict --model` predicts with one model and writes one table (prediction, lower and upper 90% bounds, model ID, card
version and SHA-256 of the parameter file) with a `.provenance.json` record; rice and canola inputs for `check`,
`predict --model` and `predict-all` are NPZ matrices in model order (`docs/inputs.md`). `predict-all` writes
predictions.csv, lower_90.csv, upper_90.csv (lines x models), models.csv and provenance.json; `--include-backup` adds
the backup models. `cropmetacast export` converts a table to XLSX and back after checking its hash.

`cropmetacast train` trains models on your own population with the method of the article (`docs/train.md`);
`cropmetacast prepare` turns raw data into genotypes or an expression matrix on its own, for example to inspect the
quality page before predicting or to give the files to another tool (`docs/raw_inputs.md`):

```bash
cropmetacast prepare --species rice --genotype-input reads/ --out prepared/ --threads 8
cropmetacast prepare --species rice --genotype-input reads/ --sites all --out prepared/      # whole genome, for train
cropmetacast prepare --species maize --rna-input rna.tsv --tissue leaf --out prepared/
```

Their outputs (`genotypes.vcf.gz`, `expression_log1p_tpm.tsv`/`.npz`, `expression_log2_rpkm_plus1.tsv`/`.npz`) go
directly into `predict` and `train`. When the scikit-learn needed by `train` is not installed, the command says how to
install it.

Python:

```python
from cropmetacast import tools
result = tools.run(species="rice", genotype=["chr1-6.vcf.gz", "chr7-12.vcf.gz"], out="results")
tools.check_applicability("rice_samples.npz", "HZAU_leaf_mr1002")        # input check of one model: OK / WARN / REFUSE
tools.predict("rice_samples.npz", "HZAU_leaf_mr1002", out="mr1002.csv")   # one model
tools.predict_all("rice_samples.npz", "Rice210", out="rice210_all")       # every model of one dataset
```

## Tests

```bash
pip install ".[all]"          # or the environment.yml environment (needed for the raw-data tests)
CROPMETACAST_MODELS=/path/to/PlantMPA_models_v1.0 CROPMETACAST_DATA=/path/to/cubic_public pytest
```

`tests/test_release_regression.py` compares predictions of 188 models (all 104 maize cards and up to three rice and
canola models per dataset x model type x backup x predictive-ability stratum) with reference predictions from the initial development build.
`tests/test_predict_species.py` and `tests/test_oneclick.py` test the one-command prediction: genotype files of every
kind, expression scales, raw data handed to `cropmetacast.prepare`, the Excel workbook and the agreement of every value
with the model called directly. `tests/test_train*.py` test `cropmetacast train` (formulas, reproduction of the
production model code, model files, per-line reliability against a brute-force inverse, reliability of released
models); `tests/test_prepare_*.py` test `cropmetacast prepare` on simulated genomes and reads; `tests/test_end_to_end.py`
runs VCF -> train -> predict with the trained models, the reliability column of a rice HZAU run, and simulated reads ->
train -> reads of new lines -> predict. Tests of line-ID lookup and of input reading on real CUBIC files need the
public CUBIC panel matrices (`geno/cubic_grid20kb.npz`, `results/cubic_T_log1pTPM_390lines.npz`, see `docs/inputs.md`)
in a folder given by `CROPMETACAST_DATA`; the raw-data tests need the programs of `environment.yml`; without them these
tests are skipped.

The pre-release build of CropMetaCast 1.0.0 was tested in a clean virtual environment with the versions of `requirements.txt` (Linux, Python 3.12.16,
NumPy 2.1.2, SciPy 1.17.1, pandas 3.1.0, scikit-learn 1.9.0, jsonschema 4.26.0, openpyxl 3.1.5, pytest 9.1.1; minimap2
2.28, samtools 1.21, bcftools 1.21, kallisto 0.50.1) with the model release and the public CUBIC panel matrices: all
284 tests passed, none skipped (the suite was run in parts because of a time limit per run; the 188-model comparison
in three slices with the test's own code and tolerance 1e-9, largest difference 4.5e-13).

## Reproducing the article

`analysis/README.md` lists, for each result, the scripts, the figure or table they produce and their inputs.

## Licence and citation

The original software is licensed under MIT (see `LICENSE`). Cite [the software](https://doi.org/10.5281/zenodo.25650854) using `CITATION.cff` and cite the PlantMPA data record. See [Data sources and access](DATA_SOURCES.md) for source studies, third-party terms and the processed inputs required for the sweet corn analysis.
