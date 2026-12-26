# Per-line reliability

The `lines` sheet of `cropmetacast predict` and the `Reliability` sheet of `cropmetacast train` give, for each
predicted line, a reliability between 0 and 1. This page says what it is, how to read it, and how it was tested.
In short: **use it to put the lines of a population in order (which predictions to trust more, which lines to
measure first), not as an estimate of how accurate a line's prediction is.**

## What it is

For a genomic linear model (GBLUP; the model type LIN-G of the article) with relationship matrix K and variance ratio
delta = sigma_e^2 / sigma_g^2 (REML), the prediction error variance of the genetic value of a line i that is not
among the training lines t is

    PEV_i = sigma_g^2 (K_ii - k_i' P k_i),   P = C - C 1 (1' C 1)^-1 1' C,   C = (K_tt + delta I)^-1,

where k_i holds the relationships of line i with the training lines (the C22 block of Henderson's mixed-model
equations, extended to a line without a phenotype). The reliability is

    rel_i = 1 - PEV_i / (sigma_g^2 K_ii) = k_i' P k_i / K_ii,

the squared correlation between the predicted and the true genetic value of the line. It needs only K, the line's
relationships with the training lines and delta; sigma_g^2 cancels. A line closely related to many training lines
gets a high value; a line unrelated to all of them gets a value near 0.

Which value is reported for each model type:

| Model type | Reliability |
|---|---|
| LIN-G (GBLUP) | exact, with the model's own kernel, training lines and delta |
| WK (weighted genotype and expression kernels) | exact, with the weighted kernel w K_G + (1 - w) K_T |
| LIN-GT and BLEND of the canola models | exact for the GBLUP component of the model (its delta is recovered from the stored weights) |
| ENET, KRR, LIN-T, and rice LIN-GT | **GBLUP proxy**: the reliability of the GBLUP model of the same metabolite on the same training lines (REML delta of that metabolite) |
| canola WK, ENET and KRR | none (no GBLUP component is stored); only the relatedness columns |
| maize (CUBIC) models | none; only the relatedness checks (largest relationship, principal-component distance) |
| models trained with `cropmetacast train` | exact for LIN-G and WK, GBLUP proxy for the others (column `reliability_basis` of the Predictability sheet) |

**One value per line in `cropmetacast predict`.** The `reliability` column of the `lines` sheet is the mean of the
per-line reliability over the models used for that line in that population (one row per line and population).
Models without a value and models without predictive ability (their output is the training mean) are not counted; a
model that needs expression data counts only for lines with expression data. The `readme` sheet states, per
population, over how many models the mean was taken and how many of them were exact or GBLUP proxies. Lines with less
than 90% of the markers are not predicted and get no value. This mean is the quantity whose thirds were compared in
the tests below. In `cropmetacast train`, the `Reliability` sheet gives the value per line and metabolite and the
`Line_relatedness` sheet the mean over the predictable metabolites.

**Relatedness.** Independently of any model, both commands report how close each line is to the training lines:
the largest relationship (relationship-matrix value) with a training line, and a line is flagged as outside the
training population when this value is below the 5th percentile of the training lines' own leave-one-out values
(the input check). `cropmetacast train` also gives the largest and mean genomic correlation and the mean over the
five most related training lines.

The reliability is computed with the REML code of `cropmetacast.train`, which is installed with the tool (scikit-learn
is a required dependency); if it cannot be imported, the column is empty and the readme sheet says so.

## How to read it

- Rank the lines of one population by it: lines with a higher value were, on average, predicted more accurately.
- Do not read it as the accuracy of a line. Averaged over lines, h2 x mean reliability is the expected squared
  correlation of the GBLUP prediction with the observed values, but the error of a single line is dominated by the
  residual variance, which the reliability does not describe.
- For lines from another genetic group than the training lines (another subspecies, another breeding pool), the
  reliability falls, but less than the accuracy does: it marks such lines, but they lose more accuracy than their
  reliability suggests. The relatedness columns and the "outside the training population" flag point to the same
  lines.
- Do not compare values between populations or between models of different populations; each depends on the training
  lines of that population.
- Where the value is a GBLUP proxy, it describes the training-line coverage of the line, not the model that was used;
  in the tests below it separated lines less well for the models actually selected than for GBLUP.

## How it was tested

All numbers below come from the summary tables in `docs/reliability_validation/` (`hol_check_LING_vs_stored.csv`,
`hol_line_level_summary.csv`, `hol_metabolite_level_summary.csv`, `transfer_summary.csv`), computed on the compute
server from the held-out and transfer analyses of the article. The per-line reliability is not part of the article;
the tests reuse its datasets and splits.

**Held-out tests.** The nine held-out tests of the article (main split, seed 20261120): CUBIC leaf and kernel (maize),
IPK (canola), HZAU leaf and grain and Rice210 (rice), and the flag-leaf panel under well-watered (WW) and water-limited
(WL) conditions and their difference (the response trait). LIN-G was refitted on the development lines of each test with
the relationship matrix, metabolite values and REML variant of the held-out analysis; its held-out predictions equalled
the stored ones (largest difference 8.2e-9 held-out standard deviations). Each held-out line got its mean reliability
over metabolites, and the lines were divided into thirds by this value. Within each third, the Pearson r between
observed and predicted values was computed per metabolite (at least 10 lines) and summarised by its median; the 95%
interval of the difference between the highest and lowest third comes from 2,000 bootstrap resamples of metabolites.

Mean reliability of the lowest and highest third: 0.11–0.41 and 0.31–0.76.

| Test | Median r, lowest third | Median r, highest third | Difference [95% interval] |
|---|---|---|---|
| CUBIC leaf | 0.264 | 0.477 | +0.158 [0.112, 0.272] |
| CUBIC kernel | 0.265 | 0.483 | +0.189 [0.164, 0.228] |
| IPK | 0.242 | 0.352 | +0.120 [0.059, 0.170] |
| HZAU leaf | 0.329 | 0.462 | +0.111 [0.092, 0.128] |
| HZAU grain | 0.326 | 0.414 | +0.092 [0.066, 0.114] |
| Rice210 | 0.338 | 0.560 | +0.135 [0.107, 0.158] |
| Flag leaf WW | 0.339 | 0.429 | +0.115 [0.062, 0.179] |
| Flag leaf WL | 0.419 | 0.415 | +0.005 [−0.039, 0.044] |
| Flag leaf response (WL − WW) | 0.257 | 0.229 | −0.060 [−0.097, −0.009] |

(The difference is that of the medians of the per-metabolite differences, so it is not exactly the difference of the
two columns.) In 7 of the 9 tests the highest third was predicted better, with an interval above 0 (+0.09 to +0.19).
In the flag-leaf WL test there was no difference, and for the flag-leaf response trait the direction was reversed.

**Errors of single lines.** The squared error of a line is dominated by the residual variance: the error expected
from the fitted variance components differed by only 0.04–0.16 held-out variances between the lowest and the highest
third. The Spearman correlation between a line's mean reliability and its mean standardised squared error had a 95%
interval below 0 in 4 tests (CUBIC leaf −0.44, CUBIC kernel −0.21, Rice210 −0.29, flag leaf WW −0.27) and not in the
other 5.

**With the models actually selected.** For the held-out predictions of the model-selection procedure (HZAU leaf and
grain, Rice210, IPK, the three flag-leaf traits), with the GBLUP reliability (the GBLUP proxy of the tool), the highest
third was predicted better than the lowest in 5 of 7 tests, and the differences were smaller than for LIN-G: Rice210
+0.024 [0.010, 0.042], HZAU leaf +0.082 [0.060, 0.099], HZAU grain +0.076 [0.050, 0.099], IPK +0.078 [0.049, 0.114],
flag leaf WW +0.105 [0.001, 0.157], WL 0.000 [−0.062, 0.051], response −0.033 [−0.118, 0.000]. Grouping the lines by
the model-independent mean genomic correlation with the five most related development lines gave similar results.

**Per metabolite.** The mean reliability of the held-out lines ranked the metabolites by held-out R2 as well as E_D
did (Spearman 0.62–0.86, against 0.61–0.86 for E_D), because for fixed lines both rise with h2; it adds no ranking
information beyond E_D. h2 x mean reliability needed no calibration: the slope of held-out R2 on it was 0.64–1.19 (on
E_D 0.43–1.11), and its median was 0.05–0.28 against a median held-out r2 of 0.05–0.19.

**Lines from another group.** Following the design of Supplementary Table 12a–g of the article (train on the target
group, S0, or on another group, S2):

| Data | Direction | Median mean reliability S0 → S2 | Median r S0 → S2 |
|---|---|---|---|
| HZAU leaf | indica → japonica | 0.267 → 0.115 | 0.234 → 0.008 |
| HZAU leaf | japonica → indica | 0.243 → 0.061 | 0.261 → 0.045 |
| HZAU grain | indica → japonica | 0.260 → 0.101 | 0.249 → 0.010 |
| HZAU grain | japonica → indica | 0.232 → 0.059 | 0.254 → 0.018 |
| AMP (maize) | tropical/subtropical → temperate | 0.281 → 0.026 | 0.575 → 0.102 |
| AMP (maize) | temperate → tropical/subtropical | 0.168 → 0.033 | 0.375 → 0.047 |

In HZAU the reliability was lower after transfer for 87–99% of the metabolites, and the drop in r expected from the
reliability correlated with the observed drop across metabolites (Spearman 0.57–0.70), but it was smaller: median
expected change in r −0.168 to −0.129, observed −0.232 to −0.212. The reliability therefore shows that the lines lie
outside the training population, but it understates the loss of accuracy, which also comes from marker effects and
linkage that differ between groups and are not part of the PEV. In the WiDiv panel no group had within-group signal
(median r of S0 −0.141 to 0.037); the reliability was already low within the groups (0.011–0.091) and near 0 after
transfer (0.003–0.008).

**Conclusion.** Within a population, the reliability puts lines in a useful order in most of the tests (7 of 9 for
GBLUP), with smaller differences for the models actually selected, and with two flag-leaf exceptions. It is not an
estimate of a line's accuracy, and across groups it understates the loss. Use it to rank lines within a population,
together with the relatedness columns, and measure a subset when decisions depend on single lines.

## Code

`cropmetacast.train.line_reliability(dataset, lines, G, T, model_ids)` (the value of the `lines` sheet),
`cropmetacast.train.reliability_for_card(card, G, T)` (one released model) and
`cropmetacast.train.reliability.gblup_reliability(K_tt, K_xt, K_xx_diag, delta)` (the formula; checked against a
brute-force inverse of the mixed-model equations to 1e-9 in `tests/test_train.py`).
