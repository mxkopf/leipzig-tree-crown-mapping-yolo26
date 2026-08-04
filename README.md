# Leipzig tree-crown mapping with YOLO26 instance segmentation

This repository contains the cleaned workflow used for a master's thesis on
mapping individual tree crowns in Leipzig from RGBI aerial orthophotos using
YOLO26 instance segmentation.

The repository is intended as a reproducible code and configuration companion
to the thesis. Large input data, model weights and generated outputs are not
stored in Git.

## Repository structure

- configs/training/
  Training configurations for the controlled baseline model and the final tuned
  model.

- metadata/
  Training metadata exported from the original thesis runs.

- scripts/
  Numbered workflow scripts from data preparation to final map statistics.

- src/
  Shared helper modules used by the workflow scripts.

- docs/
  Documentation on data sources, reproducibility, script mapping and workflow.

## Main workflow

1. scripts/01_data_preparation.py
2. scripts/02_train_model.py
3. scripts/03_evaluate_model.py
4. scripts/04_predict_evaluation_tiles.py
5. scripts/05_evaluate_predictions.py
6. scripts/06_predict_leipzig_map.py
7. scripts/07_evaluate_leipzig_map.py
8. scripts/08_make_map_statistics.py

The shared phase-ensemble sliding-window prediction implementation is stored in:

src/phase_ensemble_pipeline.py

## Environment

The project uses Python with uv.

Basic check:

uv run python -m py_compile scripts/*.py src/*.py

Dry-run examples are listed in:

docs/workflow.md

## Data and outputs

The following are intentionally not tracked by Git:

- raw aerial orthophotos
- prepared datasets
- model weights
- prediction outputs
- GeoTIFF files
- GeoPackage outputs
- run directories

These files are expected to be provided separately.

## Citation

Please cite the thesis and accompanying Zenodo/GitHub releases when using this
workflow or derived outputs.
