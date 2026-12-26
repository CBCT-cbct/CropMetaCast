# Training models for a new population (`cropmetacast train`)

`cropmetacast train` applies the per-metabolite procedure of the article to your own lines: it estimates how
predictable each metabolite is, trains and evaluates one model per metabolite, and predicts the genotyped lines
that have no metabolite values, with 90% prediction intervals and a per-line reliability. The models it writes are
used later by `cropmetacast predict` for further lines.

```bash
pip install cropmetacast                 # includes scikit-learn (elastic net, RBF kernels) and joblib, as the analysis code
cropmetacast train --genotypes lines.vcf.gz --metabolites metabolites.csv --out my_run \
                   --dataset MyPanel --species rice --tissue leaf --n-jobs 8
cropmetacast predict --models-dir my_run --genotype new_lines.vcf.gz --out results/      # later: more lines

# from raw reads (needs the tools of environment.yml): whole-genome calling with cropmetacast prepare --sites all
cropmetacast train --genotypes samples.tsv --species rice --metabolites metabolites.csv --out my_run --n-jobs 8
cropmetacast predict --models-dir my_run --genotype new_samples.tsv --out results/     # genotyped at the training markers
```

```python
from cropmetacast.train import train
res = train("lines.vcf.gz", "metabolites.csv", transcriptome="leaf_log2tpm.csv", out="my_run",
            dataset="MyPanel", species="rice", tissue="leaf", n_jobs=8)
res["files"]["report"]          # my_run/cropmetacast_train_report.xlsx
```

## Inputs

| Input | Content | Formats |
|---|---|---|
| `--genotypes` | all lines (training lines and lines to predict), allele dosage 0/1/2 | VCF/VCF.gz/BCF (biallelic SNPs, ALT dosage), PLINK `.bed/.bim/.fam` or `.raw`, HapMap, CSV/TSV/XLSX (first column line IDs, one column per marker; `--genotype-orientation markers_by_lines` for the transposed table; `--genotype-coding -1/0/1`), NPZ (`G`, `ids`, optional `marker_names`; no object arrays); or raw data (below) |
| `--metabolites` | lines x metabolites; empty cells are not measured | CSV/TSV/XLSX (first column line IDs) or NPZ (`Y`, `ids`, `metabolites`) |
| `--transcriptome` (optional) | lines x transcripts of the same lines, on the scale to be modelled (for example ln(TPM + 1), the main matrix of `cropmetacast prepare`) | as metabolites (NPZ key `T`; the `.npz` files of `cropmetacast prepare` are read directly); or RNA-seq reads |

Tables are read with the wide-table reader of the core (a table with 100,000 columns in seconds; missing-value codes
such as empty, `NA`, `.` or `-` are missing values, any other text is an error). VCF, PLINK and HapMap files are read
by `cropmetacast.inspector`, which keeps the REF and ALT allele of every marker; the models remember them, so that
genotypes of new lines are matched by marker and allele (swapped alleles are turned round, other alleles are missing).
A VCF is read into memory; for more than about 150 million genotype calls (lines x markers) thin the markers first.

**Raw data.** FASTQ files, BAM/CRAM, a folder of reads, a sample sheet (`sample<TAB>R1[<TAB>R2]` or
`sample<TAB>accession`) or run accessions given to `--genotypes` (with `--species`, which chooses the reference genome)
are genotyped over the whole genome by `cropmetacast prepare --sites all` into `OUT/prepared/genotypes_wholegenome.vcf.gz`
(biallelic SNPs; a loose pre-filter, call rate >= 0.5 and MAF >= 0.01 over all samples, keeps the file readable; the
marker quality control below decides). `--max-reads` and `--reference-fasta` are passed on to prepare. RNA-seq reads
given to `--transcriptome` are quantified by `cropmetacast prepare` (ln(TPM + 1); canola log2(RPKM + 1)). Time and disk:
`docs/raw_inputs.md`, section 6.

Lines are those with genotypes (and transcriptomes, when given). A line with at least one metabolite value is a
training line; a genotyped line without any value is predicted. Values missing for one metabolite in a training
line are predicted as well (marked `training line, value missing`). Metabolite values are used as supplied;
`--metabolite-transform log2` (or `log2p1`) applies the log2 scale used in the article.

## Procedure (defaults follow the article)

1. Marker quality control over all lines: call rate >= 0.9, minor allele frequency >= 0.05 (`--call-rate`, `--maf`).
2. Genomic relationship matrix from all genotyped lines (label-free, as in the article): VanRaden matrix of
   standardised markers, Gower-scaled (`--grm standardized`, default; the matrix of the expectation analysis and of
   the Rice210 models), or VanRaden method 1, Gower-scaled (`--grm vanraden1`, the released HZAU models).
3. Expectation per metabolite on the training lines: SNP heritability h2 by REML in the GBLUP model, N (lines with
   the metabolite measured), M_e (1 / variance of the off-diagonal relationships scaled by the mean diagonal),
   E_D = h2 * N h2 / (N h2 + M_e) and A1 = 0.574 E_D - 0.019. A1 was fitted on the eight training datasets of the
   article; in a new population it is a reference value only. Rank metabolites by E_D.
4. Metabolites with more than 20% missing values among the training lines or without variance are excluded.
5. Nested cross-validation. Candidate models (`--candidates`, default all that the layers allow): LIN-G (GBLUP,
   REML), LIN-T (ridge regression on standardised transcripts), LIN-GT (non-negative stack of LIN-G and LIN-T),
   WK (GBLUP on w K_G + (1 - w) K_T), BLEND (convex blend of the best G and T models), ENET (elastic net) and KRR
   (RBF kernel ridge on G). The model type and its hyperparameters are chosen per metabolite by the lowest pooled
   inner 5-fold cross-validation error; the outer folds enclose the whole selection: random 5-fold x 2 repeats
   (`--folds`, `--repeats`, `--seed`) and one relatedness-based 5-fold split (Ward clustering on the top 10
   principal components of the relationship matrix, 25 clusters, whole clusters to folds).
   Hyperparameter grids: those of the released rice models (`--grid v1.3b`, the widest released grid). The grid is
   used as given and not extended automatically; when a selected hyperparameter of a final model lies at an end of
   the grid, the column `hyperparameter_at_grid_end` of the Predictability sheet says which (for example "KRR alpha at
   the lower end of the grid"), so that the run can be repeated with a wider grid configuration if needed.
6. Accuracy: Pearson r and R2 = 1 - SSE/SST of the pooled outer predictions (random: mean of the repeats; constant
   predictions score r = 0).
7. 90% interval half-width from the pooled absolute outer residuals of the random repeats: CV+ finite-sample order
   statistic of rank ceil((n + 1) x 0.9), with coverage measured on each outer fold by the half-width of the other
   folds (`--interval rank`, default: the canola procedure, with a finite-sample guarantee), or the interpolated 90th
   percentile with coverage over 200 random 80/20 calibration/check splits (`--interval interpolated`, the procedure of
   the released rice cards).
8. A metabolite whose random-split R2 is 0 or below has no predictive ability: its predictions are the training mean.
9. Final model: the inner selection is rerun on all training lines and the selected model is refitted; it predicts
   every line without a value.

The model code is `analysis/11_production_models/rice_production_lib.py` of this repository, included unchanged as
`cropmetacast/train/_production.py`; with the folds of the release (`train_arrays(..., folds=...)`) the procedure
reproduces the stored outer predictions of the released Rice210 run (see "Validation").

## Per-line reliability

For each predicted line and metabolite, the reliability of the genomic linear model (GBLUP) given the training lines,

    rel_i = 1 - PEV_i / (sigma_g2 K_ii) = k_i' P k_i / K_ii,   P = C - C 1 (1' C 1)^-1 1' C,   C = (K_tt + delta I)^-1,

is the squared correlation between the predicted and the true genetic value of the line; delta = sigma_e2/sigma_g2
is the REML estimate of the metabolite. It is exact for LIN-G and WK (with its weighted kernel) models; for other
model types it is the reliability of the GBLUP model of the same metabolite (column `reliability_basis`, "GBLUP
proxy"). Averaged over lines, h2 x mean(rel) is the expected r2 of the GBLUP prediction. Use it to rank lines within
the population, not as an estimate of the accuracy of a line; its definition, the tests and their results are in
`docs/reliability.md`. The sheet `Line_relatedness` gives
model-independent relatedness of each line to the training lines (largest relationship, largest and mean genomic
correlation, mean over the five most related training lines) and flags lines whose largest relationship is below
the 5th percentile of the training lines' leave-one-out maxima. For models of the released record,
`cropmetacast.train.reliability_for_card(card, G, T)` gives the same quantities (rice: exact for LIN-G and WK, from
the stored GBLUP component of LIN-GT, GBLUP proxy otherwise; canola: exact for the GBLUP component of LIN-GT and
BLEND, relatedness only for the others unless a delta is supplied).

## Outputs (`--out`)

| File | Content |
|---|---|
| `cropmetacast_train_report.xlsx` | README; Predictability (one row per metabolite: h2, N, M_e, E_D, E_D rank and top quarter, A1 reference, r and R2 under random and relatedness-based splits, selected model and selection votes, interval half-width and coverage, predictive ability, recommendation); Predictions, Lower_90, Upper_90, Reliability (lines x metabolites); Line_relatedness; Excluded; Run (inputs with SHA-256, settings, versions) |
| `predictability.csv`, `predictions.csv`, `lower_90.csv`, `upper_90.csv`, `reliability.csv`, `line_relatedness.csv` | the same tables as CSV |
| `train_record.json` | settings, inputs, folds, per-fold selections and hyperparameters, per-metabolite results, output hashes |
| `models/` | a models record in the layout of the released one: `registry/datasets.json` (kind `trained`), `registry/index_trained.json`, one model card per metabolite in `registry/cards/trained/` (fields of the released cards plus `expectation`, `reliability`, `trained`), `models/trained/<dataset>/` with the training data, shared references and one parameter file per model |

**Predicting further lines.** `cropmetacast predict --models-dir OUT --genotype more_lines.vcf.gz --out results/`
(also `--expression`, raw reads, and `--species` to restrict to trained datasets of that species) reads the models of
`OUT/models` (dataset kind `trained`) and writes the workbook of the one-command prediction: predictions, 90% bounds,
the cross-validated accuracies of the cards, and per line the marker coverage, the largest relationship to the
training lines and the mean reliability. For the lines that `train` predicted itself, the values are the same.
In Python, `cropmetacast.train.bundle.predict_card(models_dir, card, G, T)` recomputes predictions, intervals and
per-line reliability of one trained model (genotypes in the order of `marker_ids` of the training data).

Recommendation (thresholds `--r-threshold`, default 0.3, and `--ed-threshold`, default 0.20, the two thresholds of
the article): *measure* when the metabolite has no predictive ability or its cross-validated r is below the r
threshold; *predict* when r and E_D reach both thresholds; *predict, confirm on a subset* when r reaches its threshold
but E_D does not. In the held-out tests of the article, 87-100% of the metabolites in the top quarter by E_D reached
r >= 0.3.

## Validation

On Rice210 (210 lines, 1,619 bins, 24,994 probes, 683 metabolites; the training matrix of the models record), on
the compute server (numpy 2.1.2, scipy 1.15.3, scikit-learn 1.9.0, as the release run):

- h2, N, M_e and E_D of all 683 metabolites equal Supplementary Table 5a (largest difference 0).
- With the outer folds of the release (`train_arrays(..., folds=...)`): the 10,245 metabolite x fold outer predictions
  equal those of the release run (largest difference 2.5e-13), the selected model agrees in 10,245 of 10,245 folds and
  683 of 683 final models, and r, R2 (random and relatedness-based splits), interval half-width and coverage equal
  Supplementary Table 11a; 65 metabolites have no predictive ability, as in 11a.
- With the default folds of `cropmetacast train`: median random-split r 0.552 (11a 0.559), R2 0.300 (0.307),
  relatedness-based r 0.538 (0.534), interval half-width 0.681 (0.675); per-metabolite Spearman correlation with 11a
  0.992 (r), 0.990 (R2), 0.989 (relatedness-based r), 0.997 (half-width); the same final model for 683 of 683
  metabolites; the no-predictive-ability label agrees for 662 of 683 (66 against 65; the others have R2 near 0).
  The differences come from the outer partition: the script that made the release folds is not part of the code.
- New lines: the 42 held-out lines of the article's main split were predicted after training on the other 168
  lines: median held-out r 0.584 (the article's selection procedure, Supplementary Table 4c: 0.587 [0.561, 0.608]),
  Spearman correlation of E_D with held-out R2 0.748 (0.741), share of the top quarter by E_D reaching r >= 0.3 0.994
  (1.0), pooled 90% interval coverage of the 594 predictable metabolites 0.906 (4c: 0.903, over all 683).

The tests `tests/test_train.py` (simulated data) check the formulas, the reproduction of the production worker with
given folds, the written cards and parameter files, and the per-line reliability against a brute-force inverse.

## Run time

Rice210 (210 lines, 1,619 markers, 24,994 transcripts, 683 metabolites, all seven candidates; 16 outer fits per
metabolite): 49 min with `--n-jobs 24` on a compute server (about 20 CPU hours). G-only data with a few hundred
lines and metabolites run in minutes. `--candidates LIN-G,LIN-T,LIN-GT` is the fastest informative set.

## Limitations

- A1 is calibrated on the article's populations; in a new population use E_D for ranking only.
- The relatedness-based split is an internal check, not an external validation; accuracy and interval coverage
  apply to lines like the training lines. Low reliability or the outside-population flag marks lines for which
  predictions are less accurate; transfer to another genetic group loses more accuracy than the reliability
  alone indicates (`docs/reliability.md`).
- Transcriptome-based models need transcriptomes of the same tissue, stage, platform and scale for the predicted lines
  (`predict` uses expression values as given).
- The per-line reliability is a GBLUP quantity; for other model types it is a proxy (see `docs/reliability.md`).
- Raw reads of new lines can be genotyped at the training markers only when the training genotypes came from a VCF,
  PLINK or HapMap file (markers with chromosome, position and alleles).
