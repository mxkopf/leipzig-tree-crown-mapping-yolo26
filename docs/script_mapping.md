# Script mapping

This document maps the cleaned publication workflow scripts to the original
thesis workflow scripts used on the UFZ EVE cluster.

## Cleaned main workflow

### scripts/01_data_preparation.py

Cleaned publication version of the original area-stratified dataset preparation
script.

Original source:
- /work/mahnkopf/MASTER/yolo_project/scripts/01_5_prepare_dataset_areastratified.py

Purpose:
- prepare the final area-stratified RGBI YOLO dataset,
- create the train/validation/test dataset structure used for model training.

### scripts/02_train_model.py

Cleaned publication version of the original model-training script.

Original source:
- /work/mahnkopf/MASTER/yolo_project/scripts/02_train_model.py

Purpose:
- train either the controlled baseline model or the final tuned model,
- use the YAML configuration passed with --config,
- support --dry-run for reproducibility checks without starting training.

Baseline configuration:
- configs/training/01_baseline_training.yaml

Final tuned configuration:
- configs/training/02_final_tuned_training.yaml

Baseline training metadata:
- metadata/baseline_model/args.yaml
- metadata/baseline_model/results.csv

Final training metadata:
- metadata/final_model/args.yaml
- metadata/final_model/results.csv

### scripts/03_evaluate_model.py

Cleaned publication version of the original standard YOLO evaluation script.

Original source:
- /work/mahnkopf/MASTER/yolo_project/scripts/03_evaluate_model.py

Purpose:
- evaluate trained YOLO model weights on train, validation and test splits,
- write a compact CSV summary of standard Ultralytics box and mask metrics.

### scripts/04_predict_evaluation_tiles.py

Cleaned publication wrapper for the final validation/test evaluation-tile
prediction workflow.

Original sources:
- /work/mahnkopf/MASTER/yolo_project/scripts/Y_pred_only_grid.py
- /work/mahnkopf/MASTER/yolo_project/scripts/X4_X5_pred_only_coarse_crop.py
- /work/mahnkopf/MASTER/yolo_project/scripts/04_5_prediction_leipzig_3tiles_normal.py

Purpose:
- predict validation/test source crop TIFFs,
- use the selected final post-processing configuration only,
- use the final no-split rule,
- clip predictions back to validation/test tile extents.

### src/phase_ensemble_pipeline.py

Internal source module containing the original phase-ensemble sliding-window
prediction implementation used by scripts/04_predict_evaluation_tiles.py and
scripts/06_predict_leipzig_map.py.

Original source:
- /work/mahnkopf/MASTER/yolo_project/scripts/04_5_prediction_leipzig_3tiles_normal.py

### scripts/05_evaluate_predictions.py

Cleaned publication version of the selected-prediction evaluation workflow.

Original sources:
- /work/mahnkopf/MASTER/yolo_project/scripts/Y_validate_selected_prediction.py
- /work/mahnkopf/MASTER/yolo_project/scripts/Y_prediction_validation_pooled_table.py
- /work/mahnkopf/MASTER/yolo_project/scripts/Z09_make_region_context_prediction_performance_table.py

Purpose:
- evaluate clipped validation/test predictions against georeferenced reference polygons,
- create tile-level metrics,
- create pooled complete validation/test metrics,
- create Leipzig evaluation-area metrics,
- create urban/non-forest and forest test-context metrics.

### scripts/06_predict_leipzig_map.py

Cleaned publication version of the corrected Leipzig map-production workflow.

Original source:
- /work/mahnkopf/MASTER/yolo_project/scripts/Z02_predict_leipzig_stadtbezirk_fixed.py

Purpose:
- build temporary district RGBI crops,
- run the final phase-ensemble prediction workflow,
- use the selected final post-processing configuration and no-split rule,
- assign crowns to districts by centroid,
- write buffered, centroid-in-district and clipped district outputs.

### scripts/07_evaluate_leipzig_map.py

Cleaned publication version of the Leipzig map consistency check.

Original source:
- /work/mahnkopf/MASTER/yolo_project/scripts/Z10_check_public_map_leipzig_test_consistency.py

Purpose:
- clip the final district-wise Leipzig map back to the same Leipzig/Auwald test-tile extents,
- compare map-based metrics with the formal evaluation-tile workflow.

### scripts/08_make_map_statistics.py

Cleaned publication version of the Leipzig map statistics workflow.

Original sources:
- /work/mahnkopf/MASTER/yolo_project/scripts/Z07_make_leipzig_tree_crown_statistics.py
- /work/mahnkopf/MASTER/yolo_project/scripts/Z08_make_leipzig_forest_urban_crown_statistics.py

Purpose:
- create city-wide Leipzig crown statistics,
- create district-level crown statistics,
- create urban/non-forest versus forest spatial-context statistics,
- create crown-size histogram tables.
