# CropMetaCast 1.0.0

## Scope

This source record contains the prediction and training package, tests, analysis scripts and selected inputs for the figures. The companion PlantMPA v1.0 record contains the fitted models, the matching Supplementary Data 1 workbook and additional archived tables. See [DATA_SOURCES.md](DATA_SOURCES.md) for the origins of the inputs.

## Packaging changes

The prediction and training algorithms, fitted parameters and model index are unchanged. The default model directory is `PlantMPA_models_v1.0`. The BCF reader test uses a platform-specific stand-in for bcftools on Windows and keeps the same assertions on both systems. The accompanying dataset-count script reads either the 12-table edition of Supplementary Data 1 or the historical S1 worksheet. Citation metadata, documentation, data provenance, historical execution notes and paths were prepared for distribution. Figure scripts and their source tables use the numbering and data of the six main figures and 17 supplementary figures.

## Reproducibility

The directories under `analysis/` preserve research workflows from different stages of the study. See [the script index](analysis/README.md) and [the rerun log](analysis/RERUN_CHECKS.md) for input conventions and the scope of prior verification. They include historical environments and require the cited external inputs. The installed package under `src/` does not depend on those working directories.

The software and data releases use separate records. When citing a prediction, record the version, population, tissue, model identifier and input type.

## Temporary directories for parallel training

When running parallel training with joblib, use a writable temporary directory with an ASCII-only path if the worker process reports an ASCII encoding error. Set `JOBLIB_TEMP_FOLDER` to that directory before running CropMetaCast. In our WSL check, the project and data paths could retain Chinese characters after this change. Set the temporary directory on a volume with enough space for the training run.
