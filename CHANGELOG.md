# Changelog

## 1.0.0 (unreleased)

The companion dataset is PlantMPA v1.0 (3,274 model cards). The default models folder is `PlantMPA_models_v1.0`.

- One command for every usable model of a species: `cropmetacast predict --species {maize,rice,canola} --genotype ...
  [--expression ... --tissue ...] [--population auto] --out results/` (also `cropmetacast run`; Python `tools.run`).
  It reads the files, takes the line names from them, matches markers and genes to the models, chooses every model
  that the supplied layers and tissue allow (final model, or its backup model when a layer is missing), checks every
  line, and writes one Excel workbook (`predictions`, `lower_90`, `upper_90`, `metabolites`, `lines`, `readme`) with the
  same tables as CSV and `run_provenance.json`. Named metabolites are labelled by their name. Every value equals that of
  `predict --model` for the same model and lines.
- Genotype inputs: VCF, VCF.gz, BCF (through pysam or bcftools), PLINK, HapMap, CSV/TSV/XLSX tables and NPZ; several
  files per layer are joined by line and marker. Rice HZAU genotypes are matched by chromosome and position on
  IRGSP-1.0 (chromosome names unified, REF/ALT turned to count the model's ALT allele); RIPR genotypes by gene model and
  position or by identifier (VCF or 0/1/2 or nucleotide tables); IPK by array SNP name (no positions in the released
  data); Rice210 by bin name (bins specific to Zhenshan 97 x Minghui 63); maize as before.
- Expression inputs: matrices with gene or transcript IDs in either orientation; the scale (counts, TPM, RPKM/FPKM, or
  a log scale with or without pseudocount) is recognised from the values or given with `--value-type`. Rice210 and IPK
  expression data are not used for new lines (their platforms cannot be reproduced).
- Raw data (FASTQ, FASTA, BAM, CRAM, SRR/ERR/DRR accessions) are handed to `cropmetacast.prepare.genotypes` or
  `cropmetacast.prepare.expression`; without that module the tool says how to install it.
- Optional modules `cropmetacast.train` and `cropmetacast.prepare` add their commands through `register_cli(subparsers)`;
  when a module is missing its command explains how to install it. The `lines` sheet has a `reliability` column filled
  by `cropmetacast.train.line_reliability` when installed.
- `predict` also works with `--model` (one model, one table); `check`, `predict-all`, `explain`,
  `models`, `inspect` and `export` are unchanged. `--include-backup` is an alias of `--include-fallbacks`.
- Wording of messages, help texts and documentation follows the article (final model, backup model, input check,
  cross-validated, model repository, model type, not predictable). Field names, file and folder names and existing
  command-line options are unchanged.
- `registry/model_index.csv` of the models record: the values of the column `model_family` now use the model-type names of the article and of the cards' `model_label` (the column name is unchanged; the two maize kernel values are unchanged):

  | Earlier label | Current label | models |
  |---|---|---|
  | Genomic RBF kernel ridge regression | Gaussian-kernel ridge regression on genotypes (KRR) | 1,275 |
  | Genotype-only fallback model (GBLUP) | Genotype-only backup model (GBLUP) | 642 |
  | Genome + transcriptome linear stacking | Linear G+T model (stack of GBLUP and transcriptome ridge regression; LIN-GT) | 577 |
  | Elastic net | Elastic net (ENET) | 556 |
  | Genome-transcriptome weighted kernel GBLUP | Weighted genotype and transcriptome kernels (WK) | 72 |
  | Genomic linear model (GBLUP) | Linear genomic model (GBLUP; LIN-G) | 48 |
  | Default G+T model | G+T model (stack of transcriptome ridge regression, GBLUP and Gaussian-kernel regression) | 23 |
  | Transcriptome-only (T-only) fallback model (requires explicit selection) | Transcriptome-only backup model (ridge regression) | 23 |

- New command `cropmetacast train` (module `cropmetacast.train`; scikit-learn and joblib are required dependencies): the per-metabolite
  procedure of the article on a user's own population (marker QC, relationship matrix, REML h2, M_e, E_D, nested
  cross-validation over LIN-G, LIN-T, LIN-GT, WK, BLEND, ENET and KRR, 90% CV+ intervals, no-predictive-ability
  label, final refit), with a report workbook (Predictability with a recommendation to predict or measure,
  Predictions, intervals, per-line reliability), a JSON record and a models folder in the layout of the released
  one. The model code is `analysis/11_production_models/rice_production_lib.py`, unchanged. Defaults: 90% interval by
  rank ceil((n+1) x 0.9) (`--interval interpolated` for the rice cards' method); standardised VanRaden matrix with
  Gower scaling (`--grm vanraden1` for the HZAU models' matrix); recommendation thresholds r >= 0.3 and E_D >= 0.20
  (`--r-threshold`, `--ed-threshold`); the released grid v1.3b, not extended automatically, with a column
  `hyperparameter_at_grid_end` when a selected value lies at an end of the grid. Tables are read with the core's
  wide-table reader; VCF/PLINK/HapMap through `inspector.read_input` (alleles kept). Raw reads given to `--genotypes`
  are genotyped over the whole genome by `cropmetacast prepare --sites all`; raw RNA-seq reads are quantified.
- `cropmetacast predict --models-dir <train output>` predicts with the trained models (dataset kind `trained`,
  `registry/index_trained.json`; `--species` optional), from genotype files or raw reads (genotyped at the training
  markers); every value equals the prediction of `train` for the same line.
- New command `cropmetacast prepare` (module `cropmetacast.prepare`): FASTQ, BAM/CRAM, genome assemblies, folders,
  sample sheets and SRA/ENA accessions to a VCF at the model markers (or the whole genome) and an expression matrix
  (main matrix ln(TPM + 1); RIPR log2(RPKM + 1)); references pinned to Ensembl Plants release 63 (rice, canola) and 31
  (maize B73 AGPv3), downloaded once and checked; resumable downloads and alignment chunks; one-page quality report.
  Minimum depth 1 by default; heterozygous calls kept (dosage 1); the quality report gives the share of genotypes from
  one read, the expected agreement with training-quality genotypes and the heterozygous rate, and warns above 30%
  depth-1 calls and, in inbred panels, above 2% heterozygous calls. The RIPR route (canola genotypes and expression
  from leaf RNA-seq) is marked experimental (about 82% genotype agreement in the test). Downloads never write a web
  page sent by the server into a read file, and stop at once on HTTP 404/416.
- `predict --species` hands sample sheets and folders of reads to prepare, and has `--max-reads` and `--chunk-reads`;
  when models could be applied but no line passed the per-line input check, the workbook is still written (status
  WARN; the lines sheet says why).
- Per-line reliability in the `lines` sheet: `cropmetacast.train.line_reliability`, the mean over the predictable models
  used for the line of the per-line reliability (exact for LIN-G and WK, for the GBLUP component of canola LIN-GT and
  BLEND, "GBLUP proxy" for the other rice model types; none for canola WK/ENET/KRR and maize models). The readme sheet
  says over how many models of each kind the mean was taken. `docs/reliability.md` describes it and its tests (use it
  to rank lines within a population, not as an accuracy estimate).
- Installation: one `environment.yml` with everything (the raw-data programs of prepare from bioconda are merged in;
  `environment_prepare.yml` removed); scikit-learn and joblib are required dependencies, so `cropmetacast train` and the per-line reliability work after
  `pip install cropmetacast`; extras `cropmetacast[prepare]` and `cropmetacast[all]` (`cropmetacast[train]` is kept and empty);
  `Dockerfile` and `cropmetacast.def` (Apptainer) built from `environment.yml` (the Apptainer image was built from
  `cropmetacast.def` as it is and the tests passed inside it; the Docker image has not been built yet);
  `requirements.txt` lists the versions of the release test venv.
- prepare: `kallisto index` gets its own temporary folder next to the index (`-T`). Before, kallisto worked in `./tmp`
  of the working directory and removed that folder afterwards, so building the index failed when the working directory
  was read-only (two tests of `tests/test_prepare_expression.py` failed inside the Apptainer image) and a folder named
  `tmp` in the working directory was removed. Test: `test_kallisto_index_leaves_the_working_directory_alone`.
- Faster reading of wide tables (many genes or markers in columns).
- README: new section "Which lines can the models be used for"; `docs/inputs.md`: inputs of the one-command prediction.
- Tests: `tests/test_oneclick.py` and `tests/test_predict_species.py` (38 tests); `tests/test_train.py` and
  `tests/test_train_release.py` (14); `tests/test_prepare_*.py` (18); `tests/test_end_to_end.py` and
  `tests/test_merge.py` (10).
- `analysis/`: the label of the unpublished maize dataset in 55 scripts was replaced by a neutral label (`UNPUB`); the
  branches that handled that dataset cannot be run with public data, and the other code paths are unchanged.
- The README, `docs/` and the comments and notes of `analysis/` cite the supplementary figures and tables by their final
  numbers in the article (Supplementary Figs 1–17, Supplementary Tables 1–12; 2026-12-17), as do the text of the model
  cards and the column `name_source` of `registry/model_index.csv` in PlantMPA v1.0. The earlier numbers, which
  remain in some file names, keys and labels of `analysis/`, are listed in `analysis/README.md`.

## Internal development build (2026-12-09)

This software build used the internal model sets with 3,274 and 3,281 cards. The version numbers below refer to development builds.

- New command `cropmetacast predict-all <input> --dataset <DS> --out <folder>` (Python: `tools.predict_all`): predicts every
  metabolite model of one dataset in one run and writes lines x models tables of predictions and 90% interval bounds, a
  per-model table (applicability status, warnings, no-signal flag, card accuracy) and a provenance record. Each value equals
  the single-model export of `predict`. The overall status is WARN when any model was refused, returned WARN or has no
  predictive signal; an output folder that already holds these tables is refused, and nothing is written when an input
  file is missing. The per-model table gives the model family of every card (for maize kernel cards, which have no
  family field, the stack described in the models record).
- Provenance records the models record (folder name and SHA-256 of its SHA256SUMS.txt); the cards of internal build v1.1 have
  `card_version` 1.1.0.
- A missing lead marker of the fixed-effect component (kernel_fe) gives a warning (the training mean dosage is used).
- Fixed-effect kernel bundles (`bundle_type` `kernel_fe`, the maize kernel log2(oleic/linoleic) model of internal build v1.1) are
  loaded and predicted (GBLUP, RBF and GBLUP with lead-marker effects, stacked); in-sample predictions equal the values
  stored in the bundle (maximum difference 2e-15).
- ENET bundles exported as dual weights (`pca_dual_export`; three RIPR models of internal build v1.1) are predicted from the dual
  weights, which does not depend on the sign convention of an eigendecomposition.
- Models without predictive signal follow the internal build v1.1 rule (random-split cross-validated R2 <= 0): the tool returns the
  training-population mean with the card's message; the single-model and batch outputs carry the flag.
- Index files that give card paths relative to the release root (`registry/cards/...`) are read as well as those relative to
  the registry folder (`cards/...`); the folder names here refer to the internal builds.
- Tests updated to internal build v1.1 (counts, no-signal rule, G-only fallbacks with intervals); the regression sample now has
  188 models (all 104 maize cards and up to three rice/canola models per dataset x family x fallback x no-signal stratum),
  whose expected values were computed with the v1.0 code layer on the v1.1 models (the v1.1 code gives the same values,
  maximum difference 1.2e-15).
- `analysis/`: code of internal build v1.1 of the models (`11`, `24`-`27`), held-out tests with the v1.1 grids (`28`), the Rice210
  bin-map and locus redo (`09/rice210_binmap`, `09/r4fix_v11`); constant predictions are scored r = 0 in every reported r
  (see analysis/README.md).
- `analysis/` (code record of 2026-12-09, second version): the maize leaf production pipeline run by
  `25_maize_grid_extension/leaf/leaf_grid_run.py` (`run_leaf.py` and 15 modules, byte-identical to the run) and the SD1 cell-edit
  scripts of internal build v1.1 (`29_sd1_v11_edits`); the tool (`src/`, `tests/`) is unchanged.

## Initial development build (2026-12-01)

The initial software build used an internal set of 3,281 model cards.
