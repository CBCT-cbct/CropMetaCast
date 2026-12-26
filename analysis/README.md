# Analysis scripts

These are the scripts that produced the results of the article. They are provided as they were
run, with three changes: module and output-file names were made descriptive, comments and report
text were translated into English, and absolute local paths were replaced by relative folders
(see *Folder conventions*). Which scripts were re-run from this folder layout, and how their outputs compare with Supplementary Data 1, is listed in `RERUN_CHECKS.md`.

Each folder is self-contained (shared helper modules are copied into every folder that uses
them). Dataset sources and accession numbers are listed in Supplementary Table 1; per-metabolite
results are in Supplementary Data 1 and in the PlantMPA models record.

Dataset-level access details and attribution are in [DATA_SOURCES.md](../DATA_SOURCES.md). The sweet corn scripts require two author-supplied processed matrices. No raw sequencing reads or author-supplied matrices are bundled with the software. The original studies retain their own terms.

## Map from results to scripts

| Folder | Manuscript items | Main scripts | Inputs |
|---|---|---|---|
| `00_data_preparation` | Inputs of all analyses | `cubic_rnaseq_pipeline.py`, `cubic_rnaseq_analysis.py` (CUBIC leaf RNA-seq: kallisto quantification and log1p(TPM) matrix), `extract_hzau_genotypes.py` (thinned SNP dosage matrix of the HZAU 529 accessions from RiceVarMap v2) | Raw reads of the CUBIC leaf transcriptomes; RiceVarMap v2 genotype VCF |
| `01_atlas_accuracy` | Fig. 1; Supplementary Fig. 1; Supplementary Tables 2a and 8a | `atlas_ext_prepare.py` (dataset set-up), `atlas_run.py`, `atlas_ext_pipeline.py`, `atlas_aggregate.py`, `atlas_statistics.py`, `atlas_report.py` | Public G, T and metabolite matrices of the nine training datasets (CUBIC leaf and kernel, WiDiv, AMP, Rice210, HZAU leaf and grain, IPK, RIPR) arranged as set-up bundles (`G.npy`, `X.npy`, `Y.npy`, `K.npy`, `metadata.json`, `design.json`) |
| `02_expectation_ED_A1` | Fig. 2; Supplementary Fig. 2; Supplementary Table 5 | `expectation_features.py` (h², N, M_e per metabolite), `expectation_me.py` (effective number of segments), `expectation_build_table.py`, `expectation_rules.py` (A0, A1 fit, leave-one-population-out) | Set-up bundles of `01`, out-of-fold accuracies of `01` |
| `03_validation_populations` | Fig. 2; Supplementary Figs 3, 5; Supplementary Table 3a–e | `validation_populations.py` (Matsuda 2015, Katz 2021, Goodman 282), `validation_classes.py`, `flagleaf_prep.py`, `flagleaf_models.py`, `flagleaf_run.py` (rice flag-leaf panel, 100 held-out lines) | Public genotype, expression and metabolite tables of the validation datasets; A1 coefficients from `02` |
| `04_heldout_lines` | Supplementary Fig. 3; Supplementary Tables 3h,i and 4; the companion Zenodo data archive (S7e) | `heldout_run.py` (CUBIC leaf and kernel, IPK), `heldout_rice.py` (HZAU leaf and grain, Rice210) | Set-up bundles of `01`; A1 from `02` |
| `05_triage_training_size` | Fig. 3; Supplementary Fig. 6; Supplementary Table 6 | `practical_run.py` (training-size curves), `practical_analysis.py` (triage enrichment, AUC, measurement saved), `practical_figure.py` | Set-up bundles of `01`; expectation table of `02`; validation predictions of `03` |
| `06_model_families` | Fig. 3; Supplementary Tables 2b and 7a–e | `family_panel_run.py`, `family_panel_models.py`, `family_panel_aggregate_all.py`; `stack_rerun_worker.py`, `stack_rerun_export.py`, `stack_rerun_compare.py` (re-run of stacking with centred KRR and of ENET); `stack_crossfit_worker.py`, `stack_crossfit_export.py`; `family_panel_final.py` (final tables of Supplementary Table 7a–e) | Set-up bundles of `01` (CUBIC leaf, Rice210, HZAU, IPK) |
| `07_gene_panels` | Supplementary Fig. 10; Supplementary Table 8s,t | `gene_panel_engine.py`, `gene_panel_aggregate.py`, `gene_panel_summary.py`, `gene_panel_figure.py` | Set-up bundles of `01` (CUBIC leaf, WiDiv, Rice210, IPK, RIPR) |
| `08_transcriptome_gain_R3` | Fig. 4; Supplementary Fig. 8; Supplementary Table 8h–n | `tgain_engine.py` (expression heritability, per-metabolite gain), `tgain_diag_h2.py`, `tgain_kernel_diag.py` | Set-up bundles of `01`; `gene_panel_engine.py` of `07` (imported) |
| `09_enzyme_loci_R4` | Fig. 5; Supplementary Fig. 13; Supplementary Table 10a–x (locus–enzyme and locus-concentration rows) and 10y,z | `infold_gwas.py`, `locus_scan_hzau.py`, `locus_scan_rice210.py`, `locus_scan_cubic_kernel.py`, `locus_ridge.py`, `segment_bootstrap*.py`, `enzyme_rice_analysis.py`, `enzyme_ld_decay.py` | HZAU genotypes (RiceVarMap v2), Rice210 bins and expression, CUBIC kernel genotypes; KEGG and MSU7/IRGSP-1.0 annotation; published candidate genes (Chen et al. 2014, 2016) |
| `10_pooled_training` | Supplementary Fig. 17; Supplementary Table 12f; the companion Zenodo data archive (S23l,m) | `pooled_run.py`, `pooled_lib.py`, `pooled_summarize.py` (bootstrap seeds from a stable hash of the target name) | AMP, WiDiv and RIPR set-up bundles with group labels |
| `11_production_models` | Fig. 6; Supplementary Fig. 14; Supplementary Table 11a–d; the companion Zenodo data archive (S21b); the rice and canola model cards | `rice_production_run.py`, `rice_production_krr.py`, `rice_production_aggregate.py`, `rice_production_cards.py`, `rice210_lingt_export.py`, `rice_production_predict.py`; `canola_production_run.py`, `canola_production_aggregate.py`, `canola_production_bundles.py`, `canola_production_cards.py` | Rice (HZAU, Rice210) and canola (IPK, RIPR) training matrices; these are also shipped in the models record (`models/rice/training_data`, `models/canola`) |
| `12_subgenome_canola` | Supplementary Fig. 16; Supplementary Table 7j–l | `sub_engine.py` | IPK and RIPR set-up bundles; A/C subgenome assignment of markers and genes |
| `13_group_transfer` | Supplementary Fig. 17; Supplementary Table 12a–e; the companion Zenodo data archive (S23b,c,g,h,j) | `transfer_lib.py`, `transfer_bootstrap.py`, `transfer_sim.py`, `transfer_sensitivity.py`, `rice_pooled_main.py`, `rice_pooled_bootstrap.py`, `group_*.py` | HZAU (indica/japonica), AMP, WiDiv and RIPR set-up bundles with group labels |
| `14_sweet_corn` | Supplementary Fig. 4; sweet corn rows of Supplementary Table 3a–e | `sweet_corn_main.py`, `heldout_sweet_corn.py` | Sweet corn HapMap calls and kernel expression supplied by Kun Li (Crop Research Institute, Guangdong Academy of Agricultural Sciences). Metabolites from Supplementary Table 12 of [Li et al. (2025)](https://doi.org/10.1038/s41588-025-02401-0). See [access details](../DATA_SOURCES.md#sweet-corn-validation-panel). |
| `15_ipk_decomposition_curves` | Supplementary Fig. 9; Supplementary Table 8a–n (IPK rows) | `ipk_run.py`, `ipk_training_size_curves.py` | IPK Data S1 (Knoch et al. 2021) |
| `16_canola_pathway_genes` | Supplementary Fig. 12; Supplementary Table 9h–n | `canola_pathway_engine.py`, `canola_pathway_analysis.py`, `pathway_worker.py` | RIPR set-up bundle; Arabidopsis glucosinolate pathway genes mapped to RIPR genes (Ensembl Plants Compara and DIAMOND) |
| `17_transcriptome_roles` | Supplementary Fig. 8; Supplementary Table 8a–r (T decomposition rows) | `troles_controller.py`, `troles_decomposition.py`, `troles_reporting.py` and the other `troles_*.py` steps | Set-up bundles of `01` (Rice210, RIPR, IPK, CUBIC leaf) |

| `18_maize_tuning_tests` | Supplementary Fig. 7; Supplementary Table 7f–i | `pipeline_step12/` (tuning of 25 model families and stacked ensembles, step 12; `tuning_recompute.py` writes the R2 contrasts of the 50 primary tests), `pipeline_step18/` (class-specific sub-models and module ablations, step 18; `tuning_ext_stats.py` writes the module contributions), `collect_arm_predictions.py` (collects the out-of-fold predictions of the compared arms and the inner/outer scores of the tuned units), `tuning_tests_statistics.py` (r and R2 of every test, weighted cluster-bootstrap intervals, Holm correction, summaries, inner-loop optimism) | CUBIC leaf and kernel set-up data; step-12 cluster-bootstrap weights and cohort line order |
| `19_pathway_gene_sets` | Supplementary Fig. 11; Supplementary Table 9a–g | `pathway_sets_session.py` (compound-specific CornCyc/KEGG gene sets, class-matched association D_bal, two-kernel models; the companion Zenodo data archive, S17f–k), `pathway_worker.py` (pathway versus random gene sets, run as a cluster job), `pathway_common.py`, `go_class_association.py` and `go_class_rows_session.py` (GO function sets; 9d), `rice_bio_workflow.py` with `rice_bio_jh3.py`, `rice_bio_gs1.py`, `rice_bio_gs2.py` and `rice_bio_secondary.py` (Rice210 KEGG pathway sets and GO class-matched association; 9c); 9a,b are assembled by `figures/main/prep_fig5.py`; S17d (the companion Zenodo data archive) is a row of `23_r_and_R2_counterparts` | CUBIC leaf and Rice210 set-up bundles; CornCyc 8 and KEGG (REST, release used in Supplementary Methods 6) |
| `20_kernel_segment_scan` | Supplementary Table 10a–c | `scripts/segment_kernel_prep.py`, `segment_kernel_run.py`, `segment_kernel_nulls.py`, `segment_kernel_merge.py` (segment and chromosome removal, null blocks; cluster runs), `segment_kernel_analysis.py` (losses, nulls, REML weights, bootstrap, flags, known genes), `known_genes_nearest_marker.py` (internal build v1.1: segment of each known gene by the nearest marker lifted to B73 v5; 10c), `segment_fig_kernel_en.py`; S19d (the companion Zenodo data archive) is assembled by `figures/main/prep_fig5.py` | CUBIC kernel set-up data; B73 v5 annotation; step-11 kernel association loci |
| `21_stable_features` | Supplementary Table 9o–w | `canola_stable_features_session.py` (RIPR and IPK; 9o–s and S20c,d of the companion Zenodo data archive), `rice_stable_features_session.py` (Rice210; S20h, the companion Zenodo data archive), bootstrap jobs `segment_bootstrap*.py` (also in `09`) | Set-up bundles of `01` and `15`; GO and KEGG annotations (Supplementary Methods 6) |
| `22_metabolite_classes` | Supplementary Table 8o,q,r; the companion Zenodo data archive (S15f) | `ipk_class_table_session.py` (S15f); 8o is written by `02_expectation_ED_A1/expectation_build_table.py` (`expectation_class_mapping.csv`); 8q,r are assembled by `figures/main/prep_fig4.py` and `prep_fix.py` from the per-metabolite gains of `23` | Per-metabolite accuracies of `01` and `15` |
| `23_r_and_R2_counterparts` | Supplementary Table 2b and the rows "with r and R2 counterparts" of Supplementary Tables 7–11 (for example 7g, 7i) and of the companion Zenodo data archive (for example S11b, S15h, S17d, S19f) | `r_counterparts_session.py` (recomputes every reported accuracy result under Pearson r next to R2 from the stored out-of-fold predictions) | Out-of-fold predictions written by the analyses above |
| `24_production_corrections` | Internal build v1.1 of the rice and canola production models: grid-edge tables, extended-grid reruns, gates against the v1.0 runs, change list, Rice210 G-only fallback metrics, staging of the release files | `grid_edges_rice.py`, `grid_edges_canola.py`, `edge_limits_*.py`, `krr_extension_rule.py`, `rice_grid_rerun_aggregate.py`, `rice_krr_rerun.py`, `canola_grid_rerun_compare.py`, `gate_compare_*.py`, `build_change_list.py`, `rice210_gonly_fallback_metrics.py`, `rice_stage_release.py`, `canola_stage_release.py` | Outputs of `11` (v1.0 and v1.1 runs) |
| `25_maize_grid_extension` | Internal build v1.1 of the maize kernel and leaf cards: grid-edge checks and refits at extended grids | `kernel/`, `leaf/` (`leaf_grid_run.py` sets the hyperparameter grids of the maize leaf production pipeline and runs it unchanged; the pipeline, `run_leaf.py` with its 15 modules, is included byte-identical in `leaf/`, see `leaf/README.md`) | Maize model runs of `18` and the deployed cards; CUBIC leaf inputs of the leaf pipeline (listed in `leaf/README.md`) |
| `26_maize_kernel_fatty_acid_confirmation` | Confirmation run of the kernel fatty-acid models (bootstrap intervals, Holm-adjusted P) | `kernel_ffa_confirmation.py`, `kernel_ffa_deploy.py`, `kernel_stage_merge.py`, `confirmation_protocol.json` | CUBIC kernel inputs; frozen model code (`frozen_import.py`) |
| `27_final_tables` | Final grid decisions and tables of internal build v1.1 | `kernel_h_rule.py` (+2/+4 rule for the maize kernel RKHS bandwidth), `third_round_rule.py` (+2/+4 rule of the third correction round: Rice210 REML delta, IPK ENET alpha), `make_final_edge_table.py` (every grid-end selection of the final runs, classified), `make_grid_tables.py` (final hyperparameter grid of every dataset and the grid rows of the change list) | Outputs of `24`–`26` |
| `28_heldout_lines_v11` | Supplementary Tables 3a–e (flag-leaf rows) and 4 with the final grids used by PlantMPA v1.0 | `hol_v11_rice.py` (HZAU leaf and grain, Rice210: units, gate against the v1.0 held-out run, assembly, evaluation with constant predictions scored r = 0), `hol_v11_ipk.py` (IPK: units, gate, assembly; its evaluation is `hol_v11_summary.py evaluate_ipk`), `hol_v11_summary.py` (Supplementary Table 4: estimands with documented bootstrap keys, split medians and ranges, family agreement with the model cards; its `gate` reproduces every v1.0 value of 4a–d), `a4_v11.py` (rice flag-leaf panel: models, gate, evaluate, evalgate; on the compute host it imports the flag-leaf code under its working names `r37s2`, `r33_lib` and `a4_models`, which are `validation_populations.py`, `rice_production_lib.py` and `flagleaf_models.py` of `03` in this record and differ from them only in comments and in the module name imported), `estimands_lib.py` (estimands of `04`) | Held-out splits and development-stage tables of `04` and `03`; production code of `11`; the model cards of the v1.0 and v1.1 releases |
| `29_sd1_v11_edits` | Supplementary Data 1 of the internal v1.1 build | `sd1_v11b.py` and `sd1_v11b_stage2.py`–`sd1_v11b_stage7b.py` (cell edits after the audits of 2026-12-08 and 2026-12-09, stages 1–7b, each writing a cell-level log), `sd1_helpers.py`; checks `gapcheck.py`, `sd1_cell_diff.py`, `check_s5b_final.py`; see the folder README | SD1 of internal build v1.1; outputs of `06`, `09`, `20` and `28`; Figure 5 source data |
| `figures` | Figs. 1–6 and Supplementary Figs. 1–17 | `run_figures.py` uses `main/fig1.py`–`fig6.py` and `supplementary/figS1.py`–`figS17.py` with the article numbering. | `source_tables/*.csv` (included) |

`00_data_preparation` also contains `maize_meta/` (helper modules and protocol records of the maize label preparation, steps 3–12; place the folder at `data/cubic/meta`, from where the analyses import it) and `dataset_overview_counts.py`, which recomputes the count columns of Supplementary Table 1a from the set-up bundles. The descriptive columns of 1a come from the publications and repositories listed in 1a itself; S1c (the companion Zenodo data archive) gives the source of every column.

Files named `*_session.py` are recorded analysis sessions: the cells that load the inputs, define the functions and compute and write the results, in the order in which they were run. Steps that ran as cluster jobs (`pathway_worker.py`, the segment and bootstrap jobs, the tuning units) are separate scripts; the sessions read their outputs back.

## Numbering of the supplementary figures and tables

This README and the comments of the scripts cite the supplementary figures and tables by their numbers in the article:
Supplementary Figs 1–17 and Supplementary Tables 1–12 (Supplementary Data 1; sub-tables a, b, ...). The analyses were run
while these were numbered Supplementary Figs S1–S17 and Supplementary Tables S1–S27, and that earlier numbering is kept
where it is part of the code or of a file name: output files and keys (for example `S9a` of
`06_model_families/family_panel_final.py`, `S9e_recomputed.csv`, `S11a_step12_tests.csv` of `18_maize_tuning_tests`,
`S5a`–`S5d` of `28_heldout_lines_v11/hol_v11_summary.py` and `sd1_v10_S5_targets.json`); the sheets and sub-tables of
Supplementary Data 1 that `00_data_preparation/dataset_overview_counts.py` and `29_sd1_v11_edits` read or edit (Supplementary
Data 1 of the internal v1.1 build, sheets S1–S27). The current figure scripts and outputs use article numbers.
In historical records, S15, S16 and S17 correspond to Supplementary Figs. 16, 17 and 15, respectively. Sub-tables that moved to the companion data archive on
Zenodo keep their earlier label there (for example S17p). The `S` numbers of
`figures/source_tables/` (for example `S66_per_metabolite_r_by_partition.csv`) number source tables, not supplementary tables.

| Earlier label | Article | Zenodo data archive |
|---|---|---|
| S1 | S1a,b → 1a,b | S1c |
| S2 | S2a → 2a |  |
| S3 | removed (its ranking can be obtained from the per-metabolite results) |  |
| S4 | S4a–e → 3a–e |  |
| S5 | S5a–d → 4a–d |  |
| S6 | S6a–c → 5a–c | S6d |
| S7 | S7a–d → 3f–i | S7e |
| S8 | S8a → 6a; S8c → 6b | S8b |
| S9 | S9a → 7a; S9c–f → 7b–e | S9b,g |
| S10 | S10a → 2b |  |
| S11 | S11a → 7f | S11b |
| S12 | S12c → 7g | S12a,b |
| S13 | S13a,b → 7h,i |  |
| S14 | S14a–g → 8a–g; S14i–o → 8h–n | S14h |
| S15 | S15a,b → 8o,p; S15d,e → 8q,r | S15c,f–h |
| S16 | S16a,b → 8s,t | S16c |
| S17 | S17a–c → 9a–c; S17e → 9d; S17m–o → 9e–g | S17d,f–l,p–r |
| S18 | S18a → 9h; S18c → 9i; S18e–g → 9j–l; S18i,j → 9m,n | S18b,d,h,k–s |
| S19 | S19a–c → 10a–c; S19e → 10d; S19g–z → 10e–x | S19d,f |
| S20 | S20a,b → 9o,p; S20e–g → 9q–s; S20i–l → 9t–w | S20c,d,h |
| S21 | S21a → 11a; S21c–g → 11b–f | S21b |
| S22 | S22a–c → 7j–l |  |
| S23 | S23a → 12a; S23d–f → 12b–d; S23i → 12e; S23k → 12f; S23n → 12g | S23b,c,g,h,j,l,m |
| S24 | S24a,b → 10y,z |  |
| S25 | S25a–e → 10aa–ae |  |
| S26 | S26a–i → 12h–p | S26j |
| S27 | S27a–d → 10af–ai |  |

## Internal build v1.1 (December 2026)

- `11_production_models` holds the code of the v1.1 production run (extended grids; Rice210 v1.3b, HZAU v1.2b, IPK v1.3a, RIPR v1.2a); the
  earlier runs used the original development code. `24`–`27` hold the correction, gate and staging steps; `28` repeats the
  held-out-line tests with the v1.1 grids.
- Constant predictions are scored r = 0 everywhere a Pearson r is reported (Methods): `pearson_r` in `rice_production_lib.py`
  (`03`, `04`, `11`), `pooled_r2_r` in `canola_production_lib.py`, `pearson` in `group_statistics.py` (`10`, `13`), the metric
  helpers of `15` and `22`, the bootstrap r of `01/atlas_aggregate.py`, and the evaluations of `01`, `04`, `07` and `14`. In the released outputs no out-of-fold prediction
  of these code paths was constant (rice production tables: no missing per-repeat r; Supplementary Table 11a: no missing r;
  atlas and gene panels: none), so the change does not alter any reported value. `17_transcriptome_roles` keeps its own rule
  (units with constant predictions are reported as not evaluable; none appears in Supplementary Data 1), and
  `24/group_structure_decomposition.py` leaves a between- or within-group correlation empty when one side is constant
  (4 of 23,584 within-group values in its report; the decomposition is not part of Supplementary Data 1).
- `09_enzyme_loci_R4/rice210_binmap/` and `09_enzyme_loci_R4/r4fix_v11/`: Rice210 locus positions on the published bin map
  (Yu et al. 2011, lifted to IRGSP-1.0), the re-scan with the original scan code, locus assembly, locus–enzyme proximity
  (10,000 genome shifts), linkage-disequilibrium decay by physical distance, mediation analysis, and the exact enzyme–product
  test of the canola glucosinolates (`canola_a5_exact.py`). Inputs are read from the folder named by `R4_INPUT`.
- `06_model_families/s9e_recompute.py` recomputes Supplementary Table 7d from the final model-family panel.
- `28_heldout_lines_v11/hol_v11_summary.py` writes the Supplementary Table 4 rows of the canola and rice production procedures from the held-out
  rerun with the v1.1 grids. Bootstrap keys: for CUBIC and IPK, the running index of the (dataset, seed, layer) groups of the
  per-metabolite table of `04/heldout_run.py` (IPK production procedure on the main split: 48); for HZAU and Rice210,
  100 + 10 x dataset index (HZAU leaf 0, HZAU grain 1, Rice210 2) + layer index (G 0, T 1, GT 2, production procedure 3). With
  these keys the script reproduces every v1.0 value of 4a–d, intervals included.
- `20_kernel_segment_scan/scripts/known_genes_nearest_marker.py` assigns each curated known gene of 10c to the segment of the
  nearest marker lifted to B73 v5 (pyliftover with the AGPv3 -> v4 -> v5 chain files of the models record); in v1.0 a gene went
  to the segment whose v5 range contained it, which put wri1, ask2 and gols1 into segments whose range was inflated by a few
  markers lifted to distant positions.
- `25_maize_grid_extension/leaf/` now also holds the maize leaf production pipeline that `leaf_grid_run.py` runs (`run_leaf.py`
  and 15 modules), byte-identical to the files run on the compute host; `leaf/README.md` gives their SHA-256, provenance and the
  container folders and inputs they expect.
- `29_sd1_v11_edits` holds the scripts that turned SD1 of internal build v1.1 into the final SD1 (stages 1–7b); their cell-level logs are
  delivered with the manuscript files, not in this record.

## Folder conventions

- `/work/...` – most computations ran in a Linux container in which the analysis folder was
  mounted at `/work`. Run them the same way (for example `docker run -v $PWD:/work ...` or
  `singularity exec -B $PWD:/work ...`), or replace `/work` by the folder path.
- `work/<analysis>/...` – outputs of an earlier step on the analysis computer; `data/cubic/...` –
  the CUBIC genotype, RNA-seq and metabolome files; `maize_project/...` – maize model outputs used
  as fixed inputs (for example the leaf training transcriptome); `inputs/...` – tables taken from
  an earlier analysis (named in the script).
- Several pipelines verify the SHA-256 of their own scripts and inputs against a lock record
  (`freeze_record.json`, status `FROZEN`) written by their first step (`atlas_lock*.py` and
  similar). On a new run the lock step records new hashes.
- `sources/` folders hold unchanged copies of earlier helper modules from which `atlas_vendor.py`
  compiles only named functions and constants; imports inside these copies are not executed.
- `atlas_run.py` calls `resource_check.audit()` and waits until fewer than three other busy
  jobs run on the computer; to skip the wait, let `resources_ready()` return `True`.

## Layout notes for individual topics

- `19_pathway_gene_sets`: go_class_association.py imports the rice_bio_*.py modules from work/rice_bio/out/scripts and reads work/rice_bio/inputs (GO sets, class tables, probe-gene map, and build_rice_bio_function_classes.py, whose constants NAME_OVERRIDES and S1_TO_FUNCTION are executed); copy the rice_bio_*.py files and build_rice_bio_function_classes.py there before running. rice_bio_workflow.py also loads runtime_env/sitecustomize.py (a Windows file-replace retry, no numerical effect) from work/rice_bio/out/runtime_env.
- `10_pooled_training`: pooled_summarize.py reads per-target cells from R27C_CELLS (default out/cells) and the group-transfer inputs from R27C_REAL_INPUTS / R27C_G2_INPUTS.
- `figures`. Run `python analysis/figures/run_figures.py <out_dir>` from the repository root. The scripts read the included source tables. Figure 1a uses the bundled drawing code. The original `prep_*.py` scripts document earlier input preparation and are not required for plotting.
- `00_data_preparation`: The maize_meta/stepN folders form a chain (step4 imports step3_common, step5 imports leaf_tuning_common, ...); put maize_meta/ and its stepN subfolders on PYTHONPATH. cubic_core.py also needs cubic_paired_data.py, kernel_ridge_core.py, feature_universes.py and modeling.py (included).
- Variable, module-key and environment-variable names keep the internal stage codes of the original runs (for example `R24`, `R27C_CELLS`, `R33`); they label analysis stages and have no other meaning.

## Software

Python 3.12 with numpy, scipy, pandas, scikit-learn, threadpoolctl, matplotlib, openpyxl,
joblib, h5py and xgboost (versions in Supplementary Methods 9). The tuning pipeline of `18` also
uses optuna, lightgbm and torch, and R with BGLR; `figures/main/fig1.py` uses PyMuPDF (`fitz`) and the figures use `figure_style.py`;
`03` and `14` read Excel 97 files with xlrd; `00` downloads with requests; `20/scripts/known_genes_nearest_marker.py` uses pyliftover 0.4.1. RNA-seq was quantified with
kallisto 0.50.1 against the B73 RefGen_v5 representative transcripts.

The plotting scripts use the installed fonts. To match the submitted layouts of Figs. 2 and 4, use Matplotlib 3.11.2 with Liberation Sans for Fig. 2 and Arial for Fig. 4. For Fig. 2, `CROPMETACAST_FIG2_FONTS` can point to a directory containing the 1.07.4 bold and italic Liberation Sans faces alongside an installed 2.1.5 regular face. The other figures were checked with Matplotlib 3.10.3 and Liberation Sans 2.1.5.

## Reading the supporting tables

The accompanying model archive is `PlantMPA_models_v1.0.zip`. The figure scripts use the Source Data extracts in `figures/source_tables/`. The copy of the registry in `S89_model_index.csv` matches `registry/model_index.csv`. Fig. 3b uses the learning curves and the full-size model comparisons in `S70_learning_curves.csv` and `S70b_best_flexible_all_lines.csv`. Earlier grid labels, working filenames and historical rerun logs identify the original analyses.

The model archive includes the 12-table edition in `derived_data/Supplementary_Data_1.xlsx`. The separate workbook `PlantMPA_data_archive_v1.0.xlsx` preserves 52 additional sub-tables under their historical labels. The dataset-count comparison accepts both the current `Table 1 / 1a` and earlier `S1 / S1a` layouts. Historical table-editing scripts document the transformation of earlier working files and need their corresponding historical inputs. They should not be applied to the released workbook.
