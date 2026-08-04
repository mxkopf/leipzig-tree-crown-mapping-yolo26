# Workflow

This repository contains the cleaned, numbered workflow used for the thesis
project on individual tree-crown mapping in Leipzig from RGBI aerial
orthophotos using YOLO26 instance segmentation.

Large input data, model weights and generated outputs are not stored in Git.
They are expected to be provided separately.

## Main scripts

1. scripts/01_data_preparation.py
   - prepares the final area-stratified RGBI YOLO dataset
   - check: uv run python scripts/01_data_preparation.py --help

2. scripts/02_train_model.py
   - trains the controlled baseline model or final tuned model
   - baseline dry run:
     uv run python scripts/02_train_model.py --config configs/training/01_baseline_training.yaml --dry-run
   - final tuned dry run:
     uv run python scripts/02_train_model.py --config configs/training/02_final_tuned_training.yaml --dry-run

3. scripts/03_evaluate_model.py
   - runs standard Ultralytics YOLO evaluation for trained model weights
   - check:
     uv run python scripts/03_evaluate_model.py --config configs/training/02_final_tuned_training.yaml --weights metadata/final_model/placeholder_best.pt --dry-run

4. scripts/04_predict_evaluation_tiles.py
   - predicts validation/test source crops and clips predictions back to evaluation-tile extents
   - check:
     uv run python scripts/04_predict_evaluation_tiles.py --weights metadata/final_model/placeholder_best.pt --dry-run

5. scripts/05_evaluate_predictions.py
   - performs the main formal prediction evaluation against georeferenced reference crown polygons
   - check:
     uv run python scripts/05_evaluate_predictions.py --dry-run

6. scripts/06_predict_leipzig_map.py
   - produces the district-wise Leipzig tree-crown map
   - check:
     uv run python scripts/06_predict_leipzig_map.py --weights metadata/final_model/placeholder_best.pt --district mitte --dry-run

7. scripts/07_evaluate_leipzig_map.py
   - clips the final Leipzig map back to Leipzig/Auwald test-tile extents and compares it with the formal evaluation workflow
   - check:
     uv run python scripts/07_evaluate_leipzig_map.py --dry-run

8. scripts/08_make_map_statistics.py
   - creates city-wide, district-level and spatial-context crown statistics from the final Leipzig map
   - check:
     uv run python scripts/08_make_map_statistics.py --dry-run

## Internal module

src/phase_ensemble_pipeline.py contains the shared phase-ensemble sliding-window
prediction implementation. It is used by scripts/04_predict_evaluation_tiles.py
and scripts/06_predict_leipzig_map.py. It is not intended to be run directly.
