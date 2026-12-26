# Supplementary Data 1: cell edits of internal build v1.1 (stages 1–7b)

After the independent audits of 2026-12-08 and 2026-12-09, Supplementary Data 1 (SD1) of internal build v1.1 was corrected by the
scripts of this folder, run one after the other; the workbook written by one stage is the input of the next. Every script
locates each cell by sub-table title and header, checks the expected old value where one is given, and writes a cell-level log
(JSON: sheet, cell, old value, new value, reason). The output of stage 7b is the final SD1 delivered with the manuscript
(SHA-256 `189f3a8d773d3ff062ef0a17113431f74f544ddc1dac1c67b4c2698c391a21cb`). Sheet and sub-table labels in this folder (S1–S27)
are those of that SD1; the numbers of the article are listed in the numbering table of `../README.md`.

Usage (Python 3 with openpyxl, pandas and numpy):

    python sd1_v11b_stageN.py <input SD1.xlsx> <output SD1.xlsx> <log.json> [input of the stage]

`sd1_helpers.py` (sub-table lookup, logged cell setter) is read by the stages 2–7b from the folder of the script.

| Stage | Script | Input of the stage (4th argument) | What changed | Log entries |
|---|---|---|---|---|
| 1 | `sd1_v11b.py` | Figure 5 Source Data workbook of internal build v1.1 (sheet `S55_RIPR_glucosinolate_accuracy`) | S14a HZAU r from the v1.1 production models of S21a (1,361 of 1,677 values; one summary entry); S18m from the Figure 5c source data; S10a rows 3 and 8; S12c; S17c statistic name; S18j BH q and q < 0.05 columns (one summary entry); S14c title and S15h row label; S13b (row 1 relabelled, empty second row deleted); units rows of S5, S8, S15 and S21; S24b title; README | 62 (59 cells, 3 summaries) |
| 2 | `sd1_v11b_stage2.py` | HZAU feature annotation (`R4_HZAU_feature_annotation.csv` of `09_enzyme_loci_R4/enzyme_rice_analysis.py`) | S3a: two placeholder rows replaced by the named top ten per HZAU tissue (20 rows; one summary entry); S11b and S14d labels; README data rows of S22 and rounding notes; notes of S2, S5, S21 | 12 (11 cells, 1 summary) |
| 3 | `sd1_v11b_stage3_r4fix.py` | folder of the enzyme-locus redo (`09_enzyme_loci_R4/r4fix_v11`: `canola_A5_exact.csv`, `R4_rice_validated_positive_controls_Rice210_binmap.csv`, `R4_Rice210G_proximity_binmap.csv`, `R4_LD_decay_Rice210_binmap.csv`) | S18j rebuilt (13 rows, CYP79F1/F2 one test, exact P, BH and Holm); S18l regulator sets; S18c; S19m rebuilt (7 rows); S19o Rice210 rows; S19p Rice210 rows by physical distance; units rows of S18 and S19; S20b title | 175 (172 cells, 3 summaries) |
| 3b | `sd1_v11b_stage3b.py` | – | S19q rows of canola RIPR and Rice210 | 7 |
| 4 | `sd1_v11b_stage4.py` | `S9e_recomputed.csv` of `06_model_families/s9e_recompute.py` | S9e IPK row and title; S23n (two empty rows deleted, R2 cell of the within-group r row filled); S17e title; units rows of S4, S6, S8, S9, S14 and S21; S21c columns `pre_KRR_r`, `pre_KRR_R2` removed | 16 (13 cells, 3 summaries) |
| 5 | `sd1_v11b_stage5.py` | folder with the 10,000-shift proximity tables of the Rice210 redo (`R4_Rice210G_proximity_binmap_B10k.csv`, `R4_Rice210G_proximity_binmap_B10k_exactonly.csv`) | S19o rebuilt (21 rows; one summary entry) and its source note; S19 units row; S19q outcomes; roundings in S9g, S14d and S21b; README data rows of S19 and version note | 13 (12 cells, 1 summary) |
| 5b | `sd1_v11b_stage5b.py` | – | captions of S18, S19 and S21 (README and table titles) | 6 |
| 6a | `sd1_v11b_stage6a.py` | folder of the rice flag-leaf rerun of `28_heldout_lines_v11/a4_v11.py` (`v1.0/` and `v1.2b/`, each with `r37_A4_estimands_rows.csv` and `r37_A4_flagleaf_blind.csv`) | S4b flag-leaf rows, S4c and S4e from the production procedure with the v1.1 rice G-only grids (each block first matched row by row to the v1.0 tables) | 986 |
| 6b | `sd1_v11b_stage6b.py` | `known_genes_nearest_marker.csv` of `20_kernel_segment_scan/scripts/known_genes_nearest_marker.py` | S19c segment of three known genes (wri1, ask2, gols1) and source note; S19 and S5 units rows | 6 |
| 7 | `sd1_v11b_stage7.py` | folder of the summary of `28_heldout_lines_v11/hol_v11_summary.py` (`S5c_rice_v11.csv`, `S5cd_rice_all_rows_v11.csv`, `S5ab_ipk_tool_v11.csv`, `S5b_ipk_tool_spread_v11.csv`, `family_agreement_v11.csv`) | S5a–S5d production-procedure rows from the held-out rerun with the final v1.1 grids; S5b `main_split` as booleans; README version note; checks that the 740 linear-model cells of S5c and S5d equal the v1.1 summary | 401 (S5 400, README 1) |
| 7b | `sd1_v11b_stage7b.py` | – | S19a `known_genes` as assigned in S19c (four segments, 72 cells); S18f and S18i titles; README data rows and sub-table lists | 86 |

Stage 5 also reads the logs of the earlier stages (`log_stage*.json` in the folder given by `SD1_LOG_DIR`, default `out/` next
to the scripts; when it ran, this folder held the logs of stages 1–4 and 3b) to list the corrected tables in the README version
note. Stages 7 and 7b were first run while the IPK held-out rerun was incomplete (provisional workbooks; the script then leaves
the S5b rows of the missing splits as in v1.0 and prints `PROVISIONAL`); the final SD1 comes from the complete run.

Checks:

- `sd1_cell_diff.py A.xlsx B.xlsx [N]`: number of changed cells per sheet between two workbooks, with up to N examples.
- `gapcheck.py cache NAME ...` and `gapcheck.py compare A B LOG`: the cells changed between two stage workbooks are exactly the
  cells of the stage log, with the logged old and new values (workbooks and logs in `SD1_OUT`, default `out/` next to the
  script; value caches in `SD1_CACHE`, default `cache/`).
- `check_s5b_final.py SD1.xlsx <summary folder>`: S5a and S5b IPK production-procedure rows against the held-out summary files.

Changes made for this record: as run, the scripts read `sd1_helpers.py`, the earlier logs (stage 5) and the stage workbooks
(`gapcheck.py`) from absolute folders of the analysis computer. Here these are the folder of the script, or `SD1_LOG_DIR`,
`SD1_OUT` and `SD1_CACHE` with that folder's `out/` and `cache/` as defaults, which were the same folders; `os` is imported for
this. Nothing else was changed (`sd1_helpers.py`, `sd1_v11b.py` and `sd1_cell_diff.py` are unchanged).

Re-run from this folder (analysis computer, 2026-12-09): each of the 11 stages was run on the stored input workbook of that stage
with the inputs listed above. All 11 logs are byte-identical to the stored logs, and every output workbook has the same cell
values as the stored workbook of that stage (`sd1_cell_diff.py`: 0 changed cells); the stage-7b output equals the final SD1 cell
by cell. `gapcheck.py compare` (stage 7 to 7b): 86 changed cells, 86 log entries, no difference; `check_s5b_final.py` on the
final SD1: 132 cells, 0 mismatches.

The cell-level logs and the stage workbooks are not part of this code record. The logs of stages 5–7b are delivered with the
manuscript in its revision record (SD1 folder); the logs of stages 1–4 and 3b are kept with the SD1 working files.
