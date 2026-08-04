#!/usr/bin/env python3
"""
Predict validation/test evaluation tiles with the final selected post-processing
workflow.

This script predicts source crop TIFFs and clips the resulting crown polygons
back to the validation/test tile extents.

It is a cleaned publication wrapper around the final legacy phase-ensemble
prediction pipeline. It intentionally runs one selected configuration only.

Default final settings:
- confidence threshold: 0.16
- polygon IoU-NMS threshold: 0.50
- minimum retained area fraction: 0.70
- prediction image size: 2048
- window size: 1000 px
- stride: 500 px
- phase offsets: 0 px and 250 px
- edge-contact filter: 15 px
- no-split rule: enabled

Example dry run:

  uv run python scripts/04_predict_evaluation_tiles.py \
    --weights metadata/final_model/placeholder_best.pt \
    --dry-run
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

os.environ.setdefault("MPLBACKEND", "Agg")


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


ROOT = repository_root()
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import pandas as pd
import torch
from shapely.geometry import MultiPolygon, box
from shapely.ops import unary_union

try:
    from shapely.validation import make_valid
except ImportError:
    def make_valid(geometry):
        return geometry.buffer(0)


DEFAULT_CONFIDENCE = 0.16
DEFAULT_POLYGON_IOU_NMS = 0.50
DEFAULT_RETAINED_FRACTION = 0.70
DEFAULT_PREDICT_IMGSZ = 2048
DEFAULT_EDGE_CONTACT_MIN_PX = 15.0
DEFAULT_DEVICE = "0"
DEFAULT_RUN_NAME = "final_tuned_yolo26x_rgbi_areastratified"


def stop(message: str) -> None:
    raise SystemExit(f"STOP: {message}")


def heading(text: str) -> None:
    print()
    print("=" * 100)
    print(text)
    print("=" * 100, flush=True)


def resolve_path(value: str | Path, root: Path = ROOT) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def token(value: float) -> str:
    text = f"{float(value):.3f}".rstrip("0").rstrip(".")
    return text.replace(".", "p")


def candidate_name(confidence: float, nms: float, retained: float) -> str:
    return f"c{token(confidence)}_nms{token(nms)}_ret{token(retained)}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict evaluation-tile source crops with the selected final workflow."
    )

    parser.add_argument(
        "--weights",
        required=True,
        help="Path to trained YOLO weights, usually weights/best.pt.",
    )
    parser.add_argument(
        "--crop-manifest",
        default="data/source_full_tiles_crop_val_test/source_full_tiles_crop_manifest.csv",
        help="CSV listing source crop TIFFs.",
    )
    parser.add_argument(
        "--assignment-csv",
        default="data/source_full_tiles_crop_val_test/validation_test_crop_assignment.csv",
        help="CSV assigning validation/test tiles to source crop TIFFs.",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/final_tuned_yolo26x_rgbi_areastratified/04_evaluation_tile_predictions",
        help="Output directory for crop-level and clipped per-tile predictions.",
    )
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--polygon-iou-nms", type=float, default=DEFAULT_POLYGON_IOU_NMS)
    parser.add_argument("--retained-fraction", type=float, default=DEFAULT_RETAINED_FRACTION)
    parser.add_argument("--predict-imgsz", type=int, default=DEFAULT_PREDICT_IMGSZ)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--edge-contact-min-px", type=float, default=DEFAULT_EDGE_CONTACT_MIN_PX)
    parser.add_argument("--limit-crops", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    return parser.parse_args()


def load_legacy_pipeline() -> ModuleType:
    path = ROOT / "src" / "phase_ensemble_pipeline.py"

    if not path.is_file():
        stop(f"Missing phase-ensemble pipeline helper: {path}")

    spec = importlib.util.spec_from_file_location("legacy_phase_pipeline", path)
    if spec is None or spec.loader is None:
        stop(f"Could not import phase-ensemble pipeline: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def polygonal_parts(geometry):
    if geometry is None or geometry.is_empty:
        return []

    if geometry.geom_type == "Polygon":
        return [geometry] if geometry.area > 0 else []

    if geometry.geom_type == "MultiPolygon":
        return [p for p in geometry.geoms if not p.is_empty and p.area > 0]

    if geometry.geom_type == "GeometryCollection":
        parts = []
        for member in geometry.geoms:
            parts.extend(polygonal_parts(member))
        return parts

    return []


def clean_polygon_result_preserve_all_parts(geometry):
    if geometry is None:
        return None

    try:
        if not geometry.is_valid:
            geometry = make_valid(geometry)

        parts = polygonal_parts(geometry)
        if not parts:
            return None

        combined = unary_union(parts)

        if not combined.is_valid:
            combined = make_valid(combined)

        parts = polygonal_parts(combined)
        if not parts:
            return None

        result = parts[0] if len(parts) == 1 else MultiPolygon(parts)

        if result.is_empty or result.area <= 0:
            return None

        return result

    except Exception:
        return None


def install_no_split_rule(pipeline: ModuleType) -> None:
    original_overlap_function = getattr(
        pipeline,
        "no_overlap_subtract_leftover_records",
        None,
    )
    original_clean_function = getattr(
        pipeline,
        "clean_polygon_result",
        None,
    )

    if not callable(original_overlap_function):
        stop("Legacy pipeline has no callable no_overlap_subtract_leftover_records().")

    if not callable(original_clean_function):
        stop("Legacy pipeline has no callable clean_polygon_result().")

    def no_overlap_subtract_leftover_records_no_split_rule(
        records,
        min_leftover_fraction,
    ):
        pipeline.clean_polygon_result = clean_polygon_result_preserve_all_parts

        try:
            return original_overlap_function(records, min_leftover_fraction)
        finally:
            pipeline.clean_polygon_result = original_clean_function

    pipeline.no_overlap_subtract_leftover_records = (
        no_overlap_subtract_leftover_records_no_split_rule
    )


def read_crop_manifest(path: Path, limit_crops: int | None = None) -> list[dict]:
    if not path.is_file():
        stop(f"Missing crop manifest: {path}")

    frame = pd.read_csv(path)

    required = {"crop_id", "source_key", "crop_name", "crop_tif"}
    missing = sorted(required - set(frame.columns))
    if missing:
        stop("Crop manifest missing columns:\n- " + "\n- ".join(missing))

    rows = []

    for _, row in frame.iterrows():
        crop_tif = resolve_path(str(row["crop_tif"]))

        rows.append(
            {
                "crop_id": int(row["crop_id"]),
                "source_key": str(row["source_key"]),
                "crop_name": str(row["crop_name"]),
                "crop_tif": crop_tif,
                "crs": str(row.get("source_crs", row.get("crs", ""))),
            }
        )

    rows = sorted(rows, key=lambda r: (r["source_key"], r["crop_id"]))

    if limit_crops is not None:
        rows = rows[:limit_crops]

    return rows


def read_assignment(path: Path) -> pd.DataFrame:
    if not path.is_file():
        stop(f"Missing assignment CSV: {path}")

    frame = pd.read_csv(path)

    required = {
        "split",
        "area",
        "val_stem",
        "tile_left",
        "tile_bottom",
        "tile_right",
        "tile_top",
        "source_crs",
        "crop_id",
        "crop_name",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        stop("Assignment CSV missing columns:\n- " + "\n- ".join(missing))

    frame = frame.copy()
    frame["split"] = frame["split"].astype(str)
    frame["area"] = frame["area"].astype(str)
    frame["val_stem"] = frame["val_stem"].astype(str)
    frame["crop_id"] = frame["crop_id"].astype(int)

    return frame.sort_values(["split", "area", "val_stem"]).reset_index(drop=True)


def output_paths(
    *,
    output_dir: Path,
    crop: dict,
    candidate: str,
    confidence: float,
    nms: float,
    retained: float,
    edge_contact_min_px: float,
) -> dict[str, Path]:
    crop_stem = Path(crop["crop_tif"]).stem

    stem = (
        f"{crop_stem}"
        f"__{candidate}"
        "__normal"
        "__w1000_s500"
        "__phase0-250"
        f"__edgeC{int(float(edge_contact_min_px))}"
        f"__nms{token(nms)}_left{token(retained)}"
        "__noSplitRule"
    )

    crop_dir = output_dir / "crop_predictions" / candidate

    return {
        "final_geojson": crop_dir / f"{stem}__final.geojson",
        "deleted_phase0_geojson": crop_dir / f"{stem}__deleted_phase0.geojson",
        "deleted_phase250_geojson": crop_dir / f"{stem}__deleted_phase250.geojson",
        "deleted_merged_geojson": crop_dir / f"{stem}__deleted_merged.geojson",
        "final_png": crop_dir / f"{stem}__final.png",
        "summary_csv": crop_dir / f"{stem}__summary.csv",
    }


def empty_gdf(crs: str) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        columns=[
            "geometry",
            "confidence",
            "class_id",
            "area_m2",
            "candidate_name",
            "split",
            "area",
            "val_stem",
        ],
        geometry="geometry",
        crs=crs,
    )


def clean_geometry(geometry):
    if geometry is None or geometry.is_empty:
        return None

    try:
        if not geometry.is_valid:
            geometry = make_valid(geometry)

        parts = polygonal_parts(geometry)
        if not parts:
            return None

        combined = unary_union(parts)
        if combined.is_empty or combined.area <= 0:
            return None

        if not combined.is_valid:
            combined = make_valid(combined)

        parts = polygonal_parts(combined)
        if not parts:
            return None

        return parts[0] if len(parts) == 1 else MultiPolygon(parts)

    except Exception:
        return None


def read_prediction_gdf(path: Path, forced_crs: str) -> gpd.GeoDataFrame:
    if not path.is_file():
        stop(f"Missing crop prediction GeoJSON: {path}")

    try:
        text = path.read_text(encoding="utf-8", errors="ignore")[:1000]
        if '"features": []' in text or '"features":[]' in text:
            return empty_gdf(forced_crs)
    except Exception:
        pass

    gdf = gpd.read_file(path)

    if gdf.empty or "geometry" not in gdf.columns:
        return empty_gdf(forced_crs)

    return gdf.set_crs(forced_crs, allow_override=True)


def clip_crop_predictions_to_tiles(
    *,
    crop_prediction_geojson: Path,
    crop_assignment: pd.DataFrame,
    output_dir: Path,
    candidate: str,
) -> list[dict]:
    forced_crs = str(crop_assignment.iloc[0]["source_crs"])
    gdf = read_prediction_gdf(crop_prediction_geojson, forced_crs=forced_crs)

    rows = []

    for _, tile in crop_assignment.iterrows():
        tile_geom = box(
            float(tile["tile_left"]),
            float(tile["tile_bottom"]),
            float(tile["tile_right"]),
            float(tile["tile_top"]),
        )

        out_path = (
            output_dir
            / "clipped_to_119_tiles"
            / "per_tile_native_crs"
            / candidate
            / str(tile["split"])
            / str(tile["area"])
            / f"{tile['val_stem']}__{candidate}__clipped_native.geojson"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)

        clipped_rows = []

        if not gdf.empty:
            possible = gdf[gdf.geometry.intersects(tile_geom)].copy()

            for _, pred in possible.iterrows():
                clipped = clean_geometry(pred.geometry.intersection(tile_geom))
                if clipped is None or clipped.area <= 0:
                    continue

                attrs = pred.drop(labels="geometry").to_dict()
                attrs.update(
                    {
                        "geometry": clipped,
                        "candidate_name": candidate,
                        "split": str(tile["split"]),
                        "area": str(tile["area"]),
                        "val_stem": str(tile["val_stem"]),
                        "tile_left": float(tile["tile_left"]),
                        "tile_bottom": float(tile["tile_bottom"]),
                        "tile_right": float(tile["tile_right"]),
                        "tile_top": float(tile["tile_top"]),
                        "clipped_area_m2": float(clipped.area),
                    }
                )
                clipped_rows.append(attrs)

        if clipped_rows:
            out_gdf = gpd.GeoDataFrame(clipped_rows, geometry="geometry", crs=forced_crs)
        else:
            out_gdf = empty_gdf(forced_crs)

        out_gdf.to_file(out_path, driver="GeoJSON")

        rows.append(
            {
                "split": str(tile["split"]),
                "area": str(tile["area"]),
                "val_stem": str(tile["val_stem"]),
                "candidate_name": candidate,
                "n_predictions": int(len(out_gdf)),
                "prediction_file": str(out_path),
            }
        )

    return rows


def write_single_candidate_manifest(
    path: Path,
    *,
    candidate: str,
    confidence: float,
    nms: float,
    retained: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "run_order": 1,
        "candidate_id": 1,
        "candidate_name": candidate,
        "confidence_threshold": float(confidence),
        "polygon_iou_nms_threshold": float(nms),
        "minimum_retained_area_fraction": float(retained),
    }

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def print_dry_run(args: argparse.Namespace, candidate: str) -> None:
    crop_manifest = resolve_path(args.crop_manifest)
    assignment_csv = resolve_path(args.assignment_csv)
    weights = resolve_path(args.weights)
    output_dir = resolve_path(args.output_dir)

    print("=" * 100)
    print("EVALUATION-TILE PREDICTION DRY RUN")
    print("=" * 100)
    print(f"weights:                    {weights}")
    print(f"crop_manifest:              {crop_manifest}")
    print(f"assignment_csv:             {assignment_csv}")
    print(f"output_dir:                 {output_dir}")
    print(f"candidate_name:             {candidate}")
    print(f"confidence:                 {args.confidence}")
    print(f"polygon_iou_nms:            {args.polygon_iou_nms}")
    print(f"retained_fraction:          {args.retained_fraction}")
    print(f"predict_imgsz:              {args.predict_imgsz}")
    print(f"device:                     {args.device}")
    print(f"edge_contact_min_px:        {args.edge_contact_min_px}")
    print("window_size_px:             1000")
    print("stride_px:                  500")
    print("phase_offsets:              0 and 250 px")
    print("no_split_rule:              enabled")
    print("=" * 100)
    print("Dry run only. Prediction was not started.")
    print("=" * 100)


def main() -> None:
    args = parse_args()

    candidate = candidate_name(
        args.confidence,
        args.polygon_iou_nms,
        args.retained_fraction,
    )

    if args.dry_run:
        print_dry_run(args, candidate)
        return

    weights = resolve_path(args.weights)
    crop_manifest = resolve_path(args.crop_manifest)
    assignment_csv = resolve_path(args.assignment_csv)
    output_dir = resolve_path(args.output_dir)

    if not weights.is_file():
        stop(f"Missing model weights: {weights}")

    crops = read_crop_manifest(crop_manifest, limit_crops=args.limit_crops)
    assignment = read_assignment(assignment_csv)

    active_crop_ids = {int(crop["crop_id"]) for crop in crops}
    assignment = assignment[assignment["crop_id"].isin(active_crop_ids)].copy()

    if assignment.empty:
        stop("No assignment rows match the active crop list.")

    output_dir.mkdir(parents=True, exist_ok=True)

    heading("LOAD LEGACY PHASE PIPELINE")
    pipeline = load_legacy_pipeline()
    install_no_split_rule(pipeline)

    pipeline.CONFIDENCE = float(args.confidence)
    pipeline.GLOBAL_IOU_NMS_THR = float(args.polygon_iou_nms)
    pipeline.GLOBAL_LEFTOVER_FRACTION = float(args.retained_fraction)
    pipeline.EDGE_CONTACT_MIN_PX = float(args.edge_contact_min_px)

    print("No-split rule: installed")
    print(f"Confidence:     {pipeline.CONFIDENCE}")
    print(f"Polygon NMS:    {pipeline.GLOBAL_IOU_NMS_THR}")
    print(f"Retained frac:  {pipeline.GLOBAL_LEFTOVER_FRACTION}")
    print(f"Edge contact:   {pipeline.EDGE_CONTACT_MIN_PX}")
    print(f"Predict imgsz:  {args.predict_imgsz}")

    heading("LOAD MODEL")
    print(f"Model weights: {weights}")

    from ultralytics import YOLO
    model = YOLO(str(weights))

    write_single_candidate_manifest(
        output_dir / "postprocess_grid_manifest.csv",
        candidate=candidate,
        confidence=args.confidence,
        nms=args.polygon_iou_nms,
        retained=args.retained_fraction,
    )

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": args.run_name,
        "weights": str(weights),
        "crop_manifest": str(crop_manifest),
        "assignment_csv": str(assignment_csv),
        "output_dir": str(output_dir),
        "candidate_name": candidate,
        "confidence_threshold": float(args.confidence),
        "polygon_iou_nms_threshold": float(args.polygon_iou_nms),
        "minimum_retained_area_fraction": float(args.retained_fraction),
        "predict_imgsz": int(args.predict_imgsz),
        "edge_contact_min_px": float(args.edge_contact_min_px),
        "window_size_px": 1000,
        "stride_px": 500,
        "phase_offsets": ["0", "250"],
        "no_split_rule": True,
    }

    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    prediction_rows = []
    clipped_rows = []
    started = time.time()

    try:
        for index, crop in enumerate(crops, start=1):
            crop_assignment = assignment[assignment["crop_id"] == int(crop["crop_id"])].copy()

            if crop_assignment.empty:
                continue

            outputs = output_paths(
                output_dir=output_dir,
                crop=crop,
                candidate=candidate,
                confidence=args.confidence,
                nms=args.polygon_iou_nms,
                retained=args.retained_fraction,
                edge_contact_min_px=args.edge_contact_min_px,
            )

            outputs["final_geojson"].parent.mkdir(parents=True, exist_ok=True)

            heading(f"PREDICT CROP {index}/{len(crops)}: {crop['crop_name']}")
            print(f"Crop TIFF: {crop['crop_tif']}")
            print(f"Tiles assigned to crop: {len(crop_assignment)}")
            print(f"Final GeoJSON: {outputs['final_geojson']}")

            status = "pending"
            message = ""
            crop_started = time.time()

            try:
                if (
                    not args.overwrite
                    and outputs["final_geojson"].is_file()
                    and outputs["summary_csv"].is_file()
                ):
                    status = "skipped_existing"
                else:
                    pipeline.predict_phase_ensemble(
                        model=model,
                        tif_path=crop["crop_tif"],
                        final_geojson=outputs["final_geojson"],
                        deleted_phase0_geojson=outputs["deleted_phase0_geojson"],
                        deleted_phase250_geojson=outputs["deleted_phase250_geojson"],
                        deleted_merged_geojson=outputs["deleted_merged_geojson"],
                        final_png=outputs["final_png"],
                        summary_csv=outputs["summary_csv"],
                        run_name=args.run_name,
                        predict_imgsz=args.predict_imgsz,
                        device=args.device,
                    )
                    status = "completed"

                clipped_rows.extend(
                    clip_crop_predictions_to_tiles(
                        crop_prediction_geojson=outputs["final_geojson"],
                        crop_assignment=crop_assignment,
                        output_dir=output_dir,
                        candidate=candidate,
                    )
                )

            except Exception as exc:
                traceback.print_exc()
                status = "failed"
                message = repr(exc)

            seconds = time.time() - crop_started

            prediction_rows.append(
                {
                    "crop_id": int(crop["crop_id"]),
                    "source_key": str(crop["source_key"]),
                    "crop_name": str(crop["crop_name"]),
                    "candidate_name": candidate,
                    "status": status,
                    "seconds": round(seconds, 2),
                    "summary_csv": str(outputs["summary_csv"]),
                    "final_geojson": str(outputs["final_geojson"]),
                    "message": message,
                }
            )

            print(f"Status: {status}; seconds={seconds:.1f}")

    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pd.DataFrame(prediction_rows).to_csv(
        output_dir / "prediction_crop_summary.csv",
        index=False,
    )

    pd.DataFrame(clipped_rows).to_csv(
        output_dir / "clipped_tile_prediction_summary.csv",
        index=False,
    )

    heading("DONE")
    print(f"Candidate:             {candidate}")
    print(f"Crops handled:         {len(prediction_rows)}")
    print(f"Clipped tile files:    {len(clipped_rows)}")
    print(f"Elapsed hours:         {(time.time() - started) / 3600:.2f}")
    print(f"Output directory:      {output_dir}")


if __name__ == "__main__":
    main()
