# Maize leaf cards: grid runs and the frozen leaf production pipeline

## Scripts of internal build v1.1

- `leaf_grid_run.py` sets the hyperparameter grids of the leaf production pipeline (`v1.0`, `v1.1`, `v1.2a`, `v1.2b`; see its
  docstring) and runs the pipeline unchanged: `python leaf_grid_run.py --grid <grid> {preflight,deployment,nested}`.
- `leaf_grid_check.py` (fold-by-fold comparison of two grid runs), `leaf_edge_limits.py` (grid-edge classification) and
  `leaf_card_metrics.py` (card metrics of each run) import the pipeline modules from the folder given by `--pipeline-code`
  (this folder can be given); `compare_leaf_outputs.py` compares two output trees numerically and `leaf_stage_release.py`
  stages the released leaf cards.

## Frozen leaf production pipeline

The other 16 `.py` files of this folder are the maize leaf production pipeline (CUBIC leaf: 20 panel metabolites and three
sugar ratios; T ridge, GE4 GBLUP-ext and GE5 RKHS-ext on the extended genotyped panel, NNLS stack; random and genetic
partitions; 46 cards). They are byte-identical copies of the files that ran on the compute host and were not edited for this
record (paths and comments included), so their SHA-256 values match the run records. `leaf_grid_run.py` puts this folder first
on `sys.path` and imports `run_leaf` (`import run_leaf as RL`); `run_leaf.py` imports the five modules below as `RL.panel_fit`,
`RL.panel`, `RL.ratio`, `RL.ratio_fit` and `RL.r6`, and these import the rest by module name.

| File | Role | SHA-256 |
|---|---|---|
| `run_leaf.py` | driver: `preflight` (checks the 20 + 3 targets, frozen partitions, line IDs and the 1,379-line GRM), `deployment` (refit of the deployable panel and ratio models), `nested` (nested cross-validation of every component and the stack; writes `COMPLETED.json`) | `8e570415b5136ba34b3a76eec4c409af5026751cf941ee95155afedce5fa2fd5` |
| `final_models_round5_panel.py` | deployable panel models (`RL.panel_fit`): refit on all lines, hyperparameters by 5-fold CV, NNLS weights | `e6c33b347e6448fb2baec02edcf01dfc456c97ef926f3e60fe3bb2cc3c30c78d` |
| `panel_core.py` | nested CV of the panel models (`RL.panel`) | `ca53e27097ec710e76c85bd988d5617eacbf4c059a8beb06be86643ccfad0e6e` |
| `ratio_panel_core.py` | the same for the ratio targets (`RL.ratio`) | `21855db0cd776a26156456ef13d57d1d555feb5e0fff4cdc9e16f4fb39647d5d` |
| `ratio_refit.py` | deployable ratio models (`RL.ratio_fit`) | `f8eaaf52f59ac6ba0d4d640fcfc89bffdb72597b74840c6fd9b4d4dcda062825` |
| `round6_common.py` | ratio targets log2(Glc/Suc), log2(Fru/Suc), log2(Hex/Suc) and their labels (`RL.r6`) | `e18f88a6c858cd7f5ecaa14f359e6630aabc0b4b3340972d286b3b0f75e38177` |
| `ratio_nested_adapter.py` | gives the ratio modules the round-5 helper names, mapped to the ratio-capable functions of `round6_common` | `c57f4d2c7413147f2e808b3b36919c12c15142cbbeb37cff263774c0eab31f01` |
| `round5_common.py` | targets and labels of the 1,379 GC-MS lines, frozen NNLS stacker of round 4 for any metabolite | `a14dfc1a17f4fcc5bd47d54a37a760fcb12e66a6ecaffd648b0110dc8bff85f5` |
| `round4_common.py` | frozen folds, L1 labels, T preprocessing, extended lines, GRM, genotype matrix | `c22163063892f2296f85ca0908dfa3d0c9254cd5ecf9229bbf47feab5b3c0eb1` |
| `round3_common.py` | CUBIC inputs of the 390 analysis lines (T matrix, analysis set, metabolome) | `5aad1704679855fa5dc9e453d4a305654d1bb6d7edbfd441cfe69de33b76ca63` |
| `pipeline_core.py` | nested kernel-ridge protocol `sucrose_full_kernel_v1` (G and T blocks, additive kernels, selection) | `79edc43bc6ed8394edb7bbff0691516614eafbc85f1e5161cc1ee3352c2faa25` |
| `cubic_core.py` | the same protocol for the CUBIC cohort | `38bbb1ea0958371a0165f3c3ae8d0d8a77d828c52bec26de85db3ec9e57b66b3` |
| `paired653_data.py` | data access and G+T preprocessing classes | `a9958b4694d732a7c0f97912e8a4859fe87a1b16e5f662a2a4363f5990ad1e52` |
| `modeling.py` | feature transforms and multiple-kernel ridge regression | `c89193e92976f9af5dc2564bf80a53bf3056c1bfafae12d006e0b1b8b582f3da` |
| `sucrose_kernel_core_v1.py` | training-fitted kernel centring and trace scaling, masked kernel ridge | `c9b85c6ced13a6a6c51feafbe1aa6c5e7d36a7e90348526bdc6570ffe43fc79a` |
| `sucrose_feature_universes_v1.py` | label-free expression feature universes | `aa1db344b3eb5c2c1bf2d33132e452fe6dbcfefe245aeb444f2737ef7af31ebf` |

`pipeline_inputs/configs/sucrose_full_kernel_v1.json` (SHA-256 `3b071c74c8718dd14b4844b5724daac108dadb241c1fa70d619736a10030ae6e`)
is the protocol configuration that `cubic_core.py` and `pipeline_core.py` read when they are imported.

`round3_common.py`–`round6_common.py`, `pipeline_core.py`, `cubic_core.py`, `paired653_data.py`,
`sucrose_kernel_core_v1.py` and `sucrose_feature_universes_v1.py` are versions of `00_data_preparation/maize_meta`
(`step3/step3_common.py`, `step4/leaf_tuning_common.py`, `step5/step5_common.py`, `step6/step6_common.py`, `pipeline_core.py`,
`cubic_core.py`, `cubic_paired_data.py`, `kernel_ridge_core.py`, `feature_universes.py`) under their original module names,
with the folder constants of the compute host; `modeling.py` is identical to `00_data_preparation/maize_meta/modeling.py`.

### Provenance

- The files were staged on 2026-12-01 for an independent re-run of the initial development leaf cards. Fourteen were copied from the
  analysis computer (the CUBIC helper modules and the panel scripts of the round-5 panel report). In eight of them the Windows
  folder constants were replaced by the container folders below (1 to 4 replacements per file in the staging record;
  `panel_core.py` and `final_models_round5_panel.py` differ from their sources only in these constants).
  `ratio_panel_core.py` and `ratio_refit.py` are `panel_core.py` and `final_models_round5_panel.py` with the ratio targets
  (helper module `ratio_nested_adapter`, track and family names, ratio labels of the 989 extra lines). `modeling.py`,
  `paired653_data.py`, `sucrose_kernel_core_v1.py` and `sucrose_feature_universes_v1.py` are unchanged copies. `run_leaf.py`
  and `ratio_nested_adapter.py` were written for the staging. A SHA-256 manifest of code and inputs was checked before the run.
- Runs with these files: the independent v1.0 re-run (2026-12-01, `run_leaf.py` directly); `leaf_grid_run.py --grid v1.0`
  (2026-12-02; equal to the independent re-run in all 406 output files, largest numerical difference 2.1e-12); the extended-grid
  runs `v1.1`, `v1.2a` and `v1.2b` (2026-12-02). The 16 files were not changed between these runs.
- Import check of this copy (compute host, 2026-12-09): `leaf_grid_run.py --grid v1.0 preflight` was run from this folder in a
  container without `/work/maize/leaf/code`; all 16 modules were loaded from this folder, the preflight passed, and the
  `grid_config.json` it wrote is identical to that of the stored v1.0 run.

### Folders and files the pipeline expects

The modules use fixed container paths and read no environment variables (thread counts follow `OMP_NUM_THREADS`,
`MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS`, which were 1 in the runs). Run them in a container (or on a computer) where:

- `/work/maize/leaf/inputs` holds the inputs (not part of this record; prepared on the analysis computer from the public CUBIC
  genotype, leaf RNA-seq and leaf metabolome data): `configs/sucrose_full_kernel_v1.json` (copy `pipeline_inputs/configs/`),
  `cubic_grid20kb.npz` (genotype dosages), `cubic_T_log1pTPM_390lines.npz` (leaf log1p TPM of the 390 analysis lines),
  `analysis_set_and_frozen_scores.csv` (line, GC-MS sample number, Ward clusters, random and genetic fold labels),
  `qc_rnaseq_quantified_lines.csv` (line, flowcell, lane), `round3/cubic_leaf_metabolome85_log2.csv`,
  `round3/metabolite_mapping_widiv26_cubic85.csv`, `round4/extended_lines_989.csv`, `round4/grm_1379.npy`,
  `round4/grm_1379_ids.txt` and `round4/relatedness_threshold.json` (read when `round4_common.py` is imported);
- `/work/maize/leaf/out` is writable: outputs, `grid_config.json` of `leaf_grid_run.py`, and the `cache` folders under
  `reports/round5_20261010/panel` and `reports/round6_20261018/ratio`, which `panel_core.py` and `ratio_panel_core.py` create
  when they are imported.

The modules also add `/work/maize/leaf/code` (where they ran) and `/work/maize/leaf/out` to `sys.path`; when these folders do
not exist the modules are found in this folder. Functions that the three phases do not call read further files under
`/work/maize/leaf/out/data` (`round3_common.py`, `pipeline_core.py`), and `round6_common.download_dir` names two Windows folders
of the analysis computer (`DOWNLOAD_PREFERRED`, `DOWNLOAD_FALLBACK`); none of these is used by `run_leaf.py`. Some comments and
labels in `round4_common.py`–`round6_common.py` are in Chinese (metabolite names and a quoted instruction). The files contain
no user names, host names, credentials or line-level data.
