# Raw data inputs (`cropmetacast prepare`)

`cropmetacast prepare` turns raw sequencing data, or public run accessions, into the two inputs the models take:
a genotype VCF at the model markers and an expression matrix with a declared value type. Processed files
(a VCF, a genotype or expression table) are passed on unchanged, so the same command works whichever form the data
are in.

```
cropmetacast prepare --species rice  --genotype-input reads/            --out prepared/ --threads 8
cropmetacast prepare --species rice  --genotype-input SRR1239605,SRR1239608 --max-reads 3000000 --out prepared/
cropmetacast prepare --species maize --rna-input samples.tsv --tissue leaf --max-reads 5500000 --out prepared/
cropmetacast prepare --species canola --dataset RIPR_leaf --rna-input rna.tsv --tissue leaf --out prepared/
cropmetacast prepare --check-tools
```

`cropmetacast predict` and `cropmetacast train` call this module themselves when they are given raw data, so in most
cases one command is enough:

```
cropmetacast predict --species rice --genotype SRR1239605 SRR1239608 --out results/        # reads -> VCF -> predictions
cropmetacast train --genotypes samples.tsv --species rice --metabolites metabolites.csv --out trained/   # --sites all
cropmetacast predict --models-dir trained/ --genotype new_samples.tsv --out results/       # at the training markers
```

`predict` writes the files of this module to `results/prepared/` (with `--threads`, `--max-reads` and `--chunk-reads`
passed on); `train` writes them to `trained/prepared/`. The same options also run as `python -m cropmetacast.prepare ...`.
From Python: `cropmetacast.prepare.genotypes(inputs, species, sites=None, out_dir=..., threads=...)` returns the VCF path;
`cropmetacast.prepare.expression(inputs, species, tissue, out_dir=..., threads=...)` returns
`PreparedMatrix(path, value_type, sidecar)`, which can be used as the matrix path itself.

The outputs go straight into prediction and training, e.g.

```
cropmetacast prepare --species maize --genotype-input wgs.tsv --rna-input rna.tsv --tissue leaf --out prepared/
cropmetacast train --genotypes prepared/genotypes.vcf.gz --transcriptome prepared/expression_log1p_tpm.npz \
    --metabolites metabolites.csv --out trained/
```

## 1. What can be given

| Input | Genotypes | Expression |
|---|---|---|
| Paired or single FASTQ (`.fastq`, `.fq`, `.gz`) | aligned to the species genome | kallisto against the species transcripts |
| BAM / CRAM | used as they are (must be aligned to the model assembly; maize B73 v4/v5 see 4.2) | – |
| Genome assembly FASTA (`.fa`, `.fasta`, `.fna`, `.gz`) | aligned with minimap2 `-x asm5`, haploid calls | – |
| Run accessions SRR/ERR/DRR | downloaded from ENA (md5-checked) or NCBI (sra-tools) | same |
| Project, study, sample or experiment accessions (PRJNA…, PRJEB…, SRP…, SAMN…, SRX…) | expanded to their runs with the ENA filereport API | same |
| Processed VCF | passed on unchanged | – |
| Processed table (CSV/TSV/XLSX/NPZ) | passed on unchanged | passed on unchanged |
| kallisto `abundance.tsv` files or folders | – | assembled into one matrix |

**Sample lists.** `--genotype-input` and `--rna-input` take one or more of:

* a folder: FASTQ mates are paired by name (`_R1/_R2`, `_1/_2`, `.1/.2`, `_R1_001`; lane suffixes `_S1_L001` are merged into
  one sample); BAM, CRAM and FASTA files are one sample each;
* a sample sheet (TSV or CSV; header optional): `sample<TAB>file1[<TAB>file2]` or `sample<TAB>accession`.
  A sample listed on several rows has all its runs merged; relative paths are read from the sheet's folder;
* a text file with one accession per line, or accessions on the command line (comma or space separated).

Sample names come from the sheet; files give their file name, run accessions their accession, project
accessions the ENA `sample_alias` (`--name-by run_accession|sample_accession` to change).

## 2. What is done

**Genotypes.** Reads are aligned with `minimap2 -ax sr` (default; `--aligner bwa-mem2` for bwa-mem2), in chunks of
`--chunk-reads` read pairs so that an interrupted run keeps the finished chunks. Genotypes are called only at the
requested sites (the default minimum depth is 1: a genotype is called from a single read; `--min-depth 2` sets such
genotypes missing):

```
bcftools mpileup -f REF -T sites.tsv.gz -a AD,DP -q 20 -Q 20 BAM | bcftools call -m -C alleles -T sites.tsv.gz
```

(mpileup also gets `-I`, SNPs only; for marker sets without a known second allele, RIPR, `-C alleles` is left out and
ALT is the most frequent observed non-reference base).
`--sites` chooses the sites: `model` (default; the marker set of the species or of `--dataset`), a marker set name
(`HZAU`, `CUBIC`, `RIPR`), a site file (VCF, or a table with chrom, pos, ref, alt and optional id), or `all` for
whole-genome joint calling (`bcftools call -mv`, per chromosome in parallel, kept to biallelic SNPs:
`genotypes_wholegenome.vcf.gz`) when training on a new population.
Genome assemblies are aligned with `minimap2 -cx asm5 --cs`; the base at each site is read from the alignment
(`0/0` or `1/1`; sites in deletions, unaligned or covered twice with different bases are missing).

**Expression.** `kallisto quant` (k = 31; single-end reads need `--fragment-length` and `--fragment-sd`) against the
species transcript set, written as log1p(TPM) (natural log, the scale of the CUBIC leaf models) and as TPM. Rice
transcripts are summed to genes (Ensembl `gene`); maize stays at the transcript level the leaf models use. For canola
the default is the RIPR route: reads aligned with minimap2 to the RIPR gene models and written as log2(RPKM+1)
(RPKM = reads x 1e9 / (CDS length x reads assigned)), from the same alignment that gives the RIPR genotypes
(`--value tpm` gives kallisto TPM on the Darmor-bzh CDS instead, for training).

**Quality control of the genotypes.** Heterozygous calls are kept (dosage 1). For each sample, `qc/genotype_qc.tsv`
and `QC_summary.html` give the share of model sites with reads, the call rate, the mean depth, the **share of genotypes
called from one read** (`depth1_share`), the **expected agreement** with training-quality genotypes for that depth mix
(`expected_agreement`), and the heterozygous and homozygous-ALT rates. The expected agreement is
0.950 x depth1_share + 0.9985 x (1 - depth1_share): calls from one read agreed with the HZAU training genotypes at
95.0% of the sites (596 of 12,015 discordant) and calls from two or more reads at 99.85% (48 of 33,052), in the two
accessions of section 9. Warnings (column `qc_warnings`, the quality page and the log): more than 30% of the genotypes
from one read (low sequencing depth), and, in inbred populations (the HZAU and CUBIC marker sets, or `--inbred`), a
heterozygous rate above 2% (low depth, contamination or paralogous reads). With `--sites all` the same table is made
from the whole-genome VCF.

**Partial runs.** `--max-reads N` keeps the first N reads (read pairs) of each sample; for accessions only the first
part of each FASTQ file is downloaded. Many archived runs are sorted by position (the 529 HZAU runs are): the first
reads then cover only some chromosomes, which the quality control flags (`low_coverage_chromosomes`).

## 3. References (downloaded once, cached)

The Ensembl Plants releases are fixed (63 for rice and canola, 31 for maize B73 AGPv3), so the same reference is
used whenever the tool runs. The cache is `--cache-dir`, else `$CROPMETACAST_CACHE`, else `~/.cache/cropmetacast`. Each file is checked
(Ensembl `CHECKSUMS`, SHA-256 or md5) and recorded in `references.lock.json`. `--reference-fasta` and `--transcripts`
replace the downloads.

| Species | Genome (marker coordinates) | Transcripts |
|---|---|---|
| rice | IRGSP-1.0, Ensembl Plants release 63 (`1`…`12`; RAP-DB mirror); HZAU markers `chr01`… are mapped to it | Ensembl Plants 63 IRGSP-1.0 cDNA, summed to RAP genes |
| maize | B73 AGPv3, Ensembl Plants release 31 (last AGPv3 release; same sequence as AGPv3.25) | `B73v5_primaryT_39756.fa.gz` of the models record (SHA-256 checked) |
| canola | Darmor-bzh, Ensembl Plants 63 `AST_PRJEB5043_v1` (GCA_000751015.1), only for `--sites all` or user site files | Ensembl Plants 63 Darmor-bzh CDS; RIPR: the RIPR gene models (4.3) |

All 63,582 HZAU reference alleles and all 6,464 CUBIC chromosome-10 markers checked agree with these assemblies
(CUBIC: the AGPv3 base is one of the two panel alleles at every marker).

## 4. Model compatibility

| Dataset | Genotypes from raw data | Expression from raw data |
|---|---|---|
| HZAU leaf, HZAU grain (rice) | yes: 63,582 SNPs on IRGSP-1.0; dosage = ALT count, as in the training data | not used (G-only models) |
| Rice210 (rice) | no: parental bins; give a bin table | no: Affymetrix array (GPL2025); use the G-only fallback or `train` |
| CUBIC leaf, kernel (maize) | yes: 90,256 AGPv3 markers (4.2) | leaf: yes, identical pipeline (kallisto 0.50.1 TPM, same 39,756 transcripts, log1p; the training libraries used the first 5.5 million read pairs) |
| IPK (canola) | no: array SNP names only (4.4); give the array table | no: the authors' own gene models |
| RIPR leaf (canola) | **experimental**: transcript SNPs from leaf RNA-seq; about 82% agreement with the training genotypes (4.3) | **experimental**: log2(RPKM+1) on the rebuilt gene models (4.3) |

When training on a new population (`cropmetacast train`), any consistent genotyping and quantification works,
e.g. `--sites all` and TPM.

### 4.1 Rice
HZAU accessions are inbred; heterozygous calls are rare (0.3–0.6% in the tests below) and mostly come from single reads.
`--min-depth 2` sets genotypes from one read missing (more accurate, fewer sites).

### 4.2 Maize: why the reads are aligned to AGPv3
The CUBIC markers were called on AGPv3, so aligning to AGPv3 reproduces the reference context of the training
genotypes, needs no coordinate conversion and keeps every marker. Aligning to B73 v5 and converting back would lose
the markers that the chain files cannot carry over (1,493 of 90,256 for v5 and 1,290 for v4, unaligned or ambiguous),
add strand handling, and mix two references in one analysis. BAM/CRAM files already aligned to B73 v4 or v5 are still
accepted: the AGPv3 sites are carried to that assembly with the chain files of the models record (`--bam-reference`
gives that assembly's FASTA), called there and written back under the AGPv3 marker names.
The VCF REF is the AGPv3 base; the models count the second HapMap allele, so markers whose AGPv3 base is the second
allele are flagged `PANEL_SECOND_IS_REF` (21 of 6,464 on chromosome 10) and the dosage orientation is set by the
prediction step from the alleles. The AGPv3 genome is 2.1 Gb: the minimap2 index takes 4.8 GB of disk, building it
took 13.8 GB of memory and aligning about 13 GB (16 threads); bwa-mem2 needs much more memory (about 28 times the genome size) and is not recommended here.

### 4.3 Canola RIPR
The RIPR markers are `gene:position:base` on the RIPR pan-transcriptome (Darmor-bzh `Bna`, *B. oleracea* TO1000 `Bo`,
*B. rapa* Chiifu v2.0 `Cab` gene models), and the base is the reference base at that 1-based CDS position.
`prepare` rebuilds these gene models from Ensembl Plants 63 (Bna and Bo CDS) and the York knowledgebase
(`Brapa_cds.zip`, Cab): 111,331 of 116,098 models (95.9%) and 339,059 of 353,955 markers (95.8%) are covered;
4,767 Bo models (e.g. `Bo6rg…`) are not in any public source checked. Every covered marker has its named base at its
position. Genotypes and log2(RPKM+1) both come from leaf RNA-seq reads aligned to these models, as in the original
data (G and T from the same reads). The original read mapping and SNP coding rules (polyploid "hemi-SNPs") are not
fully documented, so genotype calls agree only in part with the training genotypes (about 82% in the test of
section 9). This route is therefore **experimental**: the log, the VCF header (`##cropmetacast_status`), the JSON file
of the expression matrix, the quality page and the readme sheet of `cropmetacast predict` say so. It depends on
`Brapa_cds.zip` of the York knowledgebase, a third-party site (pinned by SHA-256; a changed file stops the run).

### 4.4 Canola IPK
The IPK markers are Brassica 60K Infinium array names (`Bn-A01-p5512`). Data S1 of Knoch et al. (2021) holds only the
names and 0/1/2 codes, without positions or alleles; the position in the name refers to the reference used to
design the array, not to Darmor-bzh, and the paper positioned the markers on an improved Darmor v4.1 assembly that
is not part of Data S1. Without a name-to-position-and-allele table that reproduces the 0/1/2 coding, sequence data
cannot be turned into IPK genotypes; give the array genotype table (passed on unchanged). A user table with chrom,
pos, ref, alt and id can be given with `--sites` for other uses, at the user's own risk. IPK expression is on the
authors' own gene models and cannot be reproduced from public references either.

## 5. Outputs (`--out`)

| File | Content |
|---|---|
| `genotypes.vcf.gz` (+ `.tbi`) | biallelic SNPs, all model sites in model order; CHROM and ID as in the model marker list (rice `chr01`, maize `1`, RIPR gene ID); REF = reference base; ALT = the panel's other allele (RIPR: observed base, `.` if none); GT dosage = ALT count 0/1/2, as in the HZAU and RIPR training data (CUBIC: sites flagged `PANEL_SECOND_IS_REF` count REF in the models); INFO `MI` = model index; FORMAT `GT:DP:AD`; missing `./.`; `##reference=` names the assembly; one column per sample |
| `sites_used.tsv.gz` | the sites with their reference names and alleles, and whether the panel's second allele is REF |
| `expression_log1p_tpm.tsv` (+ `.npz`), `expression_tpm.tsv` | lines x features, first column `sample`; the main matrix is ln(TPM + 1) (log1p TPM, the scale of the CUBIC leaf model cards), and TPM (rice, maize; canola with `--value tpm`) |
| `expression_log2_rpkm_plus1.tsv` (+ `.npz`) | lines x features, log2(RPKM+1) (canola RIPR) |
| `*.npz` | the same matrix: `T` (lines x features, float32), `ids`/`samples`, `feature_ids`/`t_ids`, `value_type`, `species`, `tissue` |
| `expression_*.json` | value type, layout, quantifier and version, reference and its check, model feature coverage, compatibility per dataset |
| `qc/genotype_qc.tsv` | per sample: reads used, mapped %, sites with reads, call rate, mean depth, share of genotypes from one read, expected agreement, het and hom-ALT rates, chromosomes with low coverage, warnings |
| `qc/expression_qc.tsv` | per sample: reads, pseudoaligned %, features > 0 |
| `QC_summary.html` | one-page summary of the above |
| `prepare_manifest.json` | inputs, references, options and tool versions |
| `logs/prepare.log` | every command run, with timings |

Missing markers are filled with the training mean by the models; the applicability check refuses genotypes that
match fewer than 90% of the markers. `--impute beagle` adds `genotypes.imputed.vcf.gz` (needs Beagle 5; not
needed for prediction).

## 6. Time and disk

Measured on a 4-core virtual machine with 7 GB memory and 3–5 MB/s download speed (one sample at a time):

| Step | Time | Disk |
|---|---|---|
| Rice genome: download (115 MB), BGZF, index | 1.5 min download and recompress; minimap2 index 25 s | 0.1 GB FASTA + 1.1 GB index |
| Rice WGS, 1 million read pairs (2 x 90 bp) | download ~0.5 min; alignment 1.5–2.5 min (4 threads) | ~0.2 GB reads per million pairs while running |
| Calling 63,582 HZAU sites, per sample | 6–7 s (+ 30 s merging chunk alignments) | small |
| A full HZAU run (6.3 million pairs, ~3x) | alignment 77–94 s per sample with 16 threads (~15–20 min with 4, estimated); 75–81% of the HZAU SNPs called | ~1.5 GB while running; 4.1 GB memory |
| Maize kallisto index (39,756 transcripts) | ~2.5 min, 0.8 GB memory | 80 MB |
| Maize leaf RNA-seq, 5.5 million pairs | download ~1 GB, 3–4 min; kallisto 2.3 min (4 threads) | ~1 GB while running |
| RIPR gene models (rebuild) + index | ~1 min | 0.5 GB |
| RIPR leaf RNA-seq, 4 million single reads | download 0.35 GB; alignment 1.8 min; 339,059 sites 23 s | ~0.8 GB while running |
| Maize AGPv3 genome | download 0.6 GB; BGZF + faidx about 1 min; minimap2 index 46 s (16 threads) | 0.56 GB BGZF FASTA + 4.8 GB index; building the index took 13.8 GB of memory (plan 16 GB) |
| Maize WGS, 33 million read pairs (2 x 125 bp) | alignment 19 min, calling the 90,256 CUBIC sites 0.5 min (16 threads) | up to 13 GB memory while aligning (minimap2 9.1 GB); temporary disk about twice the reads |

Alignment time scales with reads / threads. Reads, chunks and BAM files are deleted when a sample is done
(`--keep-reads`, `--keep-bam`, `--keep-tmp` keep them); `--tmp-dir` moves the temporary files to a larger disk.
The tool checks free space before large downloads.

## 7. Resume, cache and logs

Every step leaves a marker with its parameters; running the same command again skips finished steps (downloads
resume from where they stopped, finished alignment chunks are kept). References and indexes are shared between
runs through the cache. `--dry-run` lists the samples and inputs found; `--check-tools` lists the tools found.

## 8. Installing the tools

```
mamba env create -f environment.yml
mamba activate cropmetacast
```

(`environment.yml` holds the whole tool: Python packages, `train` and these programs), or build the container from it
(`docker build -t cropmetacast .` or `apptainer build cropmetacast.sif cropmetacast.def`; the Apptainer image was built
from `cropmetacast.def` as it is and the tests passed inside it, December 2026; the Docker image has not been built yet). A missing tool stops the run with the
command that installs it; tools outside `PATH` can be named with `CROPMETACAST_<TOOL>=/path` (e.g.
`CROPMETACAST_BCFTOOLS`). Versions tested: minimap2 2.28, bwa-mem2 2.2.1, samtools 1.21, bcftools 1.21,
htslib 1.21, kallisto 0.50.1 (keep this version for the CUBIC leaf models), sra-tools 3.4.1.

## 9. Tests

`tests/test_prepare_*.py` simulate a small genome with known SNPs and reads (paired-end, 20x, 0.3% errors) and
check that the genotypes come back from reads, from a BAM, from a genome assembly and after a resumed run; that
kallisto TPM follows simulated abundances; that downloads resume and check md5 (local HTTP server); and the input
parsing, site and liftover helpers. `tests/test_end_to_end.py` simulates reads of 36 lines, trains models from them
(`train` with whole-genome calling inside) and predicts four lines again from their reads (`predict --models-dir`,
genotyped at the training markers). They need the tools above and are skipped without them.

One-command runs on public data after the merge (pre-release tests): `cropmetacast predict --species rice --genotype
<sample sheet> --chunk-reads 1000000` on the first 3 million read pairs of C005 (from NCBI SRA; the first 3 million
R1 reads are identical to those of ENA) and of C008 (accession `SRR1239608`, `--max-reads 3000000`, from ENA) gave
VCFs identical to those of `cropmetacast prepare` run on its own (GT, DP and AD at all 63,582 sites; 22,875 and 22,507
called genotypes). With 36% of the markers (these position-sorted runs cover chromosomes 1–5 only), the lines were
not predicted (input check: less than 90% of the markers), as intended. The maize MG_56 expression matrix of prepare
(TSV and NPZ) gave the same 23 leaf predictions as the training expression values of that line.

Tests on public data (scripts not part of the suite):

* Rice, two HZAU accessions from ENA (BioProject PRJNA171289; C005 Azucena SRR1239605, C008 Swarna SRR1239608),
  first 3 million read pairs each, genotyped at the 63,582 HZAU markers and compared with the HZAU training genotypes:
  agreement 99.37% (C005, 22,764 sites) and 97.76% (C008, 22,303 sites); 99.94% and 99.76% at sites with two or more
  reads. The first 3 million pairs of these position-sorted runs cover chromosomes 1–5 only.
* Rice, the same two accessions with all reads (C005 6,348,018 and C008 6,327,988 pairs, about 3x; C005 from NCBI SRA
  because ENA served a web page instead of its second FASTQ), one command on 16 cores (5 min for both): 80.8% and 74.5%
  of the 63,582 markers called (24.8% and 28.4% of the calls from one read; heterozygous 0.39% and 0.84%); agreement
  with the HZAU training genotypes 98.95% and 96.89% of the called sites (heterozygous calls counted as disagreement;
  99.44% and 98.59% at two or more reads; homozygous calls only: 99.31% and 97.66%). With less than 90% of the
  markers, the lines were not predicted (as intended).
* Maize, whole B73 AGPv3 genome on a cluster node (16 cores): BGZF and minimap2 index (46 s, memory peak 13.8 GB,
  4.8 GB index). CUBIC line MG_431 (SRR10812805, 32.8 million pairs, kernel training line): 24 min, up to 13 GB of
  memory, but only 41.8% of the reads mapped: the reads after about the 12th million do not map to maize (GC 51%,
  3% mapped), so 58.3% of the 90,256 markers were called. CUBIC founder E28 (SRR10821984, first 40 million pairs, about
  5x; 98.5% mapped): 53 min, up to 13 GB; 83.9% of the markers called (12.8% from one read, heterozygous 2.9%), agreement
  with the published CUBIC genotypes 94.1% (94.9% at two or more reads; 97.4% for homozygous calls at sites published
  as homozygous); not predicted (less than 90% of the markers).
* Maize, CUBIC line MG_56 (ENA SRR10863304), first 5.5 million read pairs, log1p(TPM) compared with the leaf
  training values: identical (largest difference 4.4e-7 over the 23,964 transcripts the models use).
* Canola RIPR, BnASSYST-001 (ENA SRR3134012, BioProject PRJNA309367), first 4 million of 55 million reads:
  log2(RPKM+1) correlates r = 0.963 with the published RIPR RPKM of that line (best of 383 lines; median of the
  others 0.917; slope 1.00). Genotype calls at 301,734 covered markers agree 82.2% with the training genotypes of the
  line matched by expression, which ranks third of the 288 training lines (best 83.7%, median 75.5%): from RNA-seq,
  and with a fraction of the reads, the RIPR genotypes are only approximate.
