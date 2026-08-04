#!/usr/bin/env python3
"""
Predict the final Leipzig-wide tree-crown map district by district.

This cleaned publication script reproduces the final district-wise Leipzig map
production workflow. It builds a temporary RGBI mosaic crop for each district,
runs the selected phase-ensemble prediction workflow and writes three vector
outputs per district:

- post-processed buffered predictions,
- centroid-in-district predictions,
- clipped-to-district display predictions.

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

  uv run python scripts/06_predict_leipzig_map.py \
    --weights metadata/final_model/placeholder_best.pt \
    --district mitte \
    --dry-run
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

os.environ.setdefault("MPLBACKEND", "Agg")


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


ROOT = repository_root()
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.windows import Window
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union
from ultralytics import YOLO

try:
    from shapely.validation import make_valid
except Exception:
    make_valid = None


DISTRICT_NAMES = {
    "mitte": "Mitte",
    "nordost": "Nordost",
    "ost": "Ost",
    "suedost": "Südost",
    "sued": "Süd",
    "suedwest": "Südwest",
    "west": "West",
    "alt_west": "Alt-West",
    "nordwest": "Nordwest",
    "nord": "Nord",
}

TARGET_CRS = "EPSG:25833"

DEFAULT_RUN_NAME = "final_tuned_yolo26x_rgbi_areastratified"
DEFAULT_CONFIDENCE = 0.16
DEFAULT_MODEL_NMS_IOU = 0.50
DEFAULT_POLYGON_IOU_NMS = 0.50
DEFAULT_RETAINED_FRACTION = 0.70
DEFAULT_EDGE_CONTACT_MIN_PX = 15.0
DEFAULT_PREDICT_IMGSZ = 2048
DEFAULT_DEVICE = "0"

RES_M = 0.20
WINDOW_PX = 1000
WINDOW_M = WINDOW_PX * RES_M
MIN_AREA_M2 = 1.0
MOSAIC_CHUNK_PX = 2000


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
        description="Predict the final Leipzig tree-crown map district by district."
    )

    parser.add_argument(
        "--weights",
        required=True,
        help="Path to trained YOLO weights, usually weights/best.pt.",
    )
    parser.add_argument(
        "--tile-base",
        default="data/tiles_leipzig_map",
        help="Directory containing district input folders and tile manifests.",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/final_tuned_yolo26x_rgbi_areastratified/06_leipzig_map_predictions",
        help="Output directory for district-wise map predictions.",
    )
    parser.add_argument(
        "--district",
        required=True,
        choices=list(DISTRICT_NAMES) + ["all"],
        help="District slug to process, or 'all'.",
    )
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--model-nms-iou", type=float, default=DEFAULT_MODEL_NMS_IOU)
    parser.add_argument("--polygon-iou-nms", type=float, default=DEFAULT_POLYGON_IOU_NMS)
    parser.add_argument("--retained-fraction", type=float, default=DEFAULT_RETAINED_FRACTION)
    parser.add_argument("--edge-contact-min-px", type=float, default=DEFAULT_EDGE_CONTACT_MIN_PX)
    parser.add_argument("--predict-imgsz", type=int, default=DEFAULT_PREDICT_IMGSZ)
    parser.add_argument("--crop-expand-m", type=float, default=WINDOW_M)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--rebuild-crop", action="store_true")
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
            if make_valid is not None:
                geometry = make_valid(geometry)
            else:
                geometry = geometry.buffer(0)

        parts = polygonal_parts(geometry)
        if not parts:
            return None

        combined = unary_union(parts)

        if not combined.is_valid:
            if make_valid is not None:
                combined = make_valid(combined)
            else:
                combined = combined.buffer(0)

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


def polygonal_part(geom):
    if geom is None or geom.is_empty:
        return None

    try:
        if make_valid is not None:
            geom = make_valid(geom)
        else:
            geom = geom.buffer(0)
    except Exception:
        geom = geom.buffer(0)

    if geom.is_empty:
        return None

    if isinstance(geom, Polygon):
        return geom if geom.area > 0 else None

    if isinstance(geom, MultiPolygon):
        parts = [g for g in geom.geoms if isinstance(g, Polygon) and g.area > 0]
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else MultiPolygon(parts)

    if geom.geom_type == "GeometryCollection":
        parts = []
        for g in geom.geoms:
            pg = polygonal_part(g)
            if pg is None:
                continue
            if isinstance(pg, Polygon):
                parts.append(pg)
            elif isinstance(pg, MultiPolygon):
                parts.extend(list(pg.geoms))

        if not parts:
            return None

        return parts[0] if len(parts) == 1 else MultiPolygon(parts)

    return None


def align_bounds(bounds, expand_m: float) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = bounds

    minx = math.floor((minx - expand_m) / RES_M) * RES_M
    miny = math.floor((miny - expand_m) / RES_M) * RES_M
    maxx = math.ceil((maxx + expand_m) / RES_M) * RES_M
    maxy = math.ceil((maxy + expand_m) / RES_M) * RES_M

    return float(minx), float(miny), float(maxx), float(maxy)


def open_sources(manifest_csv: Path) -> tuple[list, list]:
    frame = pd.read_csv(manifest_csv)

    if "vsizip_path" not in frame.columns:
        stop(f"Manifest has no vsizip_path column: {manifest_csv}")

    if "status" in frame.columns:
        frame = frame[frame["status"].astype(str) == "ok"].copy()

    if frame.empty:
        stop(f"No readable ZIP sources in {manifest_csv}")

    datasets = []
    dataset_boxes = []

    for value in frame["vsizip_path"].astype(str):
        ds = rasterio.open(value)

        if ds.count < 4:
            ds.close()
            stop(f"Expected at least 4 bands, got {ds.count}: {value}")

        if str(ds.crs) != TARGET_CRS:
            ds.close()
            stop(f"Unexpected CRS {ds.crs}: {value}")

        datasets.append(ds)
        b = ds.bounds
        dataset_boxes.append(box(b.left, b.bottom, b.right, b.top))

    return datasets, dataset_boxes


def ensure_shape(arr: np.ndarray, expected: tuple[int, int, int]) -> np.ndarray:
    if hasattr(arr, "filled"):
        arr = arr.filled(0)

    arr = np.asarray(arr)

    if arr.shape == expected:
        return arr

    fixed = np.zeros(expected, dtype=arr.dtype)
    c = min(arr.shape[0], expected[0])
    h = min(arr.shape[1], expected[1])
    w = min(arr.shape[2], expected[2])
    fixed[:c, :h, :w] = arr[:c, :h, :w]
    return fixed


def build_district_crop(
    *,
    manifest_csv: Path,
    crop_tif: Path,
    crop_bounds: tuple[float, float, float, float],
    overwrite: bool,
) -> dict:
    if crop_tif.exists() and not overwrite:
        with rasterio.open(crop_tif) as ds:
            return {
                "crop_tif": str(crop_tif),
                "reused_existing": True,
                "width": int(ds.width),
                "height": int(ds.height),
                "bounds": tuple(float(x) for x in ds.bounds),
            }

    if crop_tif.exists() and overwrite:
        crop_tif.unlink()

    crop_tif.parent.mkdir(parents=True, exist_ok=True)

    xmin, ymin, xmax, ymax = crop_bounds
    width = int(round((xmax - xmin) / RES_M))
    height = int(round((ymax - ymin) / RES_M))
    transform = from_origin(xmin, ymax, RES_M, RES_M)

    heading("BUILD DISTRICT MOSAIC CROP")
    print(f"Manifest: {manifest_csv}")
    print(f"Crop:     {crop_tif}")
    print(f"Bounds:   {(xmin, ymin, xmax, ymax)}")
    print(f"Size:     {width} x {height} px")
    print(f"Res:      {RES_M} m")
    print(f"Chunks:   {math.ceil(width / MOSAIC_CHUNK_PX)} x {math.ceil(height / MOSAIC_CHUNK_PX)}")

    datasets = []

    try:
        datasets, dataset_boxes = open_sources(manifest_csv)

        profile = {
            "driver": "GTiff",
            "width": width,
            "height": height,
            "count": 4,
            "dtype": "uint8",
            "crs": TARGET_CRS,
            "transform": transform,
            "compress": "deflate",
            "predictor": 2,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "BIGTIFF": "IF_SAFER",
            "nodata": 0,
        }

        with rasterio.open(crop_tif, "w", **profile) as dst:
            n_x = math.ceil(width / MOSAIC_CHUNK_PX)
            n_y = math.ceil(height / MOSAIC_CHUNK_PX)

            for iy in range(n_y):
                for ix in range(n_x):
                    col0 = ix * MOSAIC_CHUNK_PX
                    row0 = iy * MOSAIC_CHUNK_PX
                    col1 = min(col0 + MOSAIC_CHUNK_PX, width)
                    row1 = min(row0 + MOSAIC_CHUNK_PX, height)

                    chunk_w = col1 - col0
                    chunk_h = row1 - row0

                    bxmin = xmin + col0 * RES_M
                    bxmax = xmin + col1 * RES_M
                    bymax = ymax - row0 * RES_M
                    bymin = ymax - row1 * RES_M
                    bounds = (bxmin, bymin, bxmax, bymax)
                    window_geom = box(*bounds)

                    active = [
                        ds for ds, geom in zip(datasets, dataset_boxes)
                        if geom.intersects(window_geom)
                    ]

                    if active:
                        arr, _ = merge(
                            active,
                            bounds=bounds,
                            res=(RES_M, RES_M),
                            indexes=[1, 2, 3, 4],
                            nodata=0,
                        )
                        arr = ensure_shape(arr, (4, chunk_h, chunk_w))
                        if arr.dtype != np.uint8:
                            arr = np.clip(arr, 0, 255).astype(np.uint8)
                    else:
                        arr = np.zeros((4, chunk_h, chunk_w), dtype=np.uint8)

                    dst.write(arr, window=Window(col0, row0, chunk_w, chunk_h))

                    print(
                        f"  chunk x={ix + 1}/{n_x}, y={iy + 1}/{n_y}, "
                        f"px=({col0}:{col1}, {row0}:{row1})",
                        flush=True,
                    )

    finally:
        for ds in datasets:
            ds.close()

    return {
        "crop_tif": str(crop_tif),
        "reused_existing": False,
        "width": int(width),
        "height": int(height),
        "bounds": (float(xmin), float(ymin), float(xmax), float(ymax)),
    }


def empty_prediction_gdf(target_crs: str = TARGET_CRS) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        columns=[
            "prediction_id",
            "district",
            "confidence",
            "area_m2",
            "geometry",
        ],
        geometry="geometry",
        crs=target_crs,
    )


def read_prediction_geojson(path: Path) -> gpd.GeoDataFrame:
    if not path.is_file():
        stop(f"Missing prediction GeoJSON: {path}")

    try:
        text = path.read_text(encoding="utf-8", errors="ignore")[:1000]
        if '"features": []' in text or '"features":[]' in text:
            return empty_prediction_gdf()
    except Exception:
        pass

    gdf = gpd.read_file(path)
    return gdf.set_crs(TARGET_CRS, allow_override=True)


def assign_and_write_layers(
    *,
    final_geojson: Path,
    out_dir: Path,
    district_slug: str,
    exact_geom,
    buffer_geom,
    overwrite: bool,
) -> dict:
    buffered_gpkg = out_dir / f"{district_slug}_predictions_postprocessed_buffered.gpkg"
    centroid_gpkg = out_dir / f"{district_slug}_predictions_centroid_in_district.gpkg"
    clipped_gpkg = out_dir / f"{district_slug}_predictions_clipped_to_district.gpkg"

    for path in [buffered_gpkg, centroid_gpkg, clipped_gpkg]:
        if path.exists() and overwrite:
            path.unlink()
        elif path.exists() and not overwrite:
            stop(f"Output exists. Use --overwrite: {path}")

    pred = read_prediction_geojson(final_geojson)
    pred = pred[pred.geometry.notna() & ~pred.geometry.is_empty].copy()

    buffered_rows = []
    centroid_rows = []
    clipped_rows = []

    for _, row in pred.iterrows():
        geom = polygonal_part(row.geometry)

        if geom is None or geom.is_empty or geom.area < MIN_AREA_M2:
            continue

        if not buffer_geom.covers(geom.centroid):
            continue

        attrs = row.drop(labels=["geometry"], errors="ignore").to_dict()
        attrs["prediction_id"] = int(len(buffered_rows))
        attrs["district"] = district_slug
        attrs["area_m2"] = float(geom.area)

        buffered_rows.append({**attrs, "geometry": geom})

        if exact_geom.covers(geom.centroid):
            centroid_rows.append({**attrs, "geometry": geom})

            clipped_geom = polygonal_part(geom.intersection(exact_geom))
            if clipped_geom is not None and clipped_geom.area >= MIN_AREA_M2:
                clipped_attrs = dict(attrs)
                clipped_attrs["area_m2"] = float(clipped_geom.area)
                clipped_rows.append({**clipped_attrs, "geometry": clipped_geom})

    buffered_gdf = (
        gpd.GeoDataFrame(buffered_rows, geometry="geometry", crs=TARGET_CRS)
        if buffered_rows else empty_prediction_gdf()
    )
    centroid_gdf = (
        gpd.GeoDataFrame(centroid_rows, geometry="geometry", crs=TARGET_CRS)
        if centroid_rows else empty_prediction_gdf()
    )
    clipped_gdf = (
        gpd.GeoDataFrame(clipped_rows, geometry="geometry", crs=TARGET_CRS)
        if clipped_rows else empty_prediction_gdf()
    )

    buffered_gdf.to_file(buffered_gpkg, driver="GPKG")
    centroid_gdf.to_file(centroid_gpkg, driver="GPKG")
    clipped_gdf.to_file(clipped_gpkg, driver="GPKG")

    return {
        "buffered_gpkg": str(buffered_gpkg),
        "centroid_gpkg": str(centroid_gpkg),
        "clipped_gpkg": str(clipped_gpkg),
        "n_buffered": int(len(buffered_gdf)),
        "n_centroid": int(len(centroid_gdf)),
        "n_clipped": int(len(clipped_gdf)),
        "buffered_area_m2": float(buffered_gdf.geometry.area.sum()) if len(buffered_gdf) else 0.0,
        "centroid_area_m2": float(centroid_gdf.geometry.area.sum()) if len(centroid_gdf) else 0.0,
        "clipped_area_m2": float(clipped_gdf.geometry.area.sum()) if len(clipped_gdf) else 0.0,
    }


def district_paths(tile_base: Path, district_slug: str) -> dict[str, Path]:
    district_dir = tile_base / district_slug

    return {
        "district_dir": district_dir,
        "manifest_csv": district_dir / f"{district_slug}_tile_manifest.csv",
        "boundary_gpkg": district_dir / f"{district_slug}_boundary.gpkg",
        "buffer_gpkg": district_dir / f"{district_slug}_boundary_buffer250m.gpkg",
    }


def print_dry_run(args: argparse.Namespace) -> None:
    weights = resolve_path(args.weights)
    tile_base = resolve_path(args.tile_base)
    output_dir = resolve_path(args.output_dir)
    cand = candidate_name(args.confidence, args.polygon_iou_nms, args.retained_fraction)
    districts = list(DISTRICT_NAMES) if args.district == "all" else [args.district]

    print("=" * 100)
    print("LEIPZIG MAP PREDICTION DRY RUN")
    print("=" * 100)
    print(f"weights:                  {weights}")
    print(f"tile_base:                {tile_base}")
    print(f"output_dir:               {output_dir}")
    print(f"candidate_name:           {cand}")
    print(f"districts:                {districts}")
    print(f"confidence:               {args.confidence}")
    print(f"model_nms_iou:            {args.model_nms_iou}")
    print(f"polygon_iou_nms:          {args.polygon_iou_nms}")
    print(f"retained_fraction:        {args.retained_fraction}")
    print(f"predict_imgsz:            {args.predict_imgsz}")
    print(f"device:                   {args.device}")
    print(f"edge_contact_min_px:      {args.edge_contact_min_px}")
    print(f"crop_expand_m:            {args.crop_expand_m}")
    print("window_size_px:           1000")
    print("stride_px:                500")
    print("phase_offsets:            0 and 250 px")
    print("no_split_rule:            enabled")
    print("=" * 100)
    print("Dry run only. Prediction was not started.")
    print("=" * 100)


def run_one_district(
    *,
    district_slug: str,
    args: argparse.Namespace,
    weights: Path,
    tile_base: Path,
    output_base: Path,
    cand: str,
) -> dict:
    district_name = DISTRICT_NAMES[district_slug]
    paths = district_paths(tile_base, district_slug)

    for key in ("manifest_csv", "boundary_gpkg", "buffer_gpkg"):
        if not paths[key].is_file():
            stop(f"Missing {key}: {paths[key]}")

    out_dir = output_base / cand / district_slug
    work_dir = out_dir / "_phase_ensemble_pipeline_work"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    exact_gdf = gpd.read_file(paths["boundary_gpkg"]).to_crs(TARGET_CRS)
    buffer_gdf = gpd.read_file(paths["buffer_gpkg"]).to_crs(TARGET_CRS)

    exact_geom = unary_union(exact_gdf.geometry)
    buffer_geom = unary_union(buffer_gdf.geometry)

    crop_bounds = align_bounds(buffer_geom.bounds, args.crop_expand_m)
    crop_tif = work_dir / f"{district_slug}_phase_ensemble_pipeline_crop.tif"

    crop_info = build_district_crop(
        manifest_csv=paths["manifest_csv"],
        crop_tif=crop_tif,
        crop_bounds=crop_bounds,
        overwrite=args.overwrite or args.rebuild_crop,
    )

    pipeline = load_legacy_pipeline()
    install_no_split_rule(pipeline)

    pipeline.CONFIDENCE = float(args.confidence)
    pipeline.MODEL_NMS_IOU = float(args.model_nms_iou)
    pipeline.GLOBAL_IOU_NMS_THR = float(args.polygon_iou_nms)
    pipeline.GLOBAL_LEFTOVER_FRACTION = float(args.retained_fraction)
    pipeline.EDGE_CONTACT_MIN_PX = float(args.edge_contact_min_px)

    final_geojson = work_dir / f"{district_slug}_phase_ensemble_pipeline_final.geojson"
    deleted_phase0_geojson = work_dir / f"{district_slug}_phase_ensemble_pipeline_deleted_phase0.geojson"
    deleted_phase250_geojson = work_dir / f"{district_slug}_phase_ensemble_pipeline_deleted_phase250.geojson"
    deleted_merged_geojson = work_dir / f"{district_slug}_phase_ensemble_pipeline_deleted_merged.geojson"
    final_png = work_dir / f"{district_slug}_phase_ensemble_pipeline_final.png"
    summary_csv = work_dir / f"{district_slug}_phase_ensemble_pipeline_summary.csv"

    for path in [
        final_geojson,
        deleted_phase0_geojson,
        deleted_phase250_geojson,
        deleted_merged_geojson,
        final_png,
        summary_csv,
    ]:
        if path.exists() and args.overwrite:
            path.unlink()

    heading(f"PREDICT LEIPZIG DISTRICT: {district_name} [{district_slug}]")
    print(f"Weights:            {weights}")
    print(f"Crop TIFF:          {crop_tif}")
    print(f"Output dir:         {out_dir}")
    print(f"Work dir:           {work_dir}")
    print(f"Device:             {args.device}")
    print(f"Confidence:         {pipeline.CONFIDENCE}")
    print(f"Model NMS IoU:      {pipeline.MODEL_NMS_IOU}")
    print(f"Global IoU NMS:     {pipeline.GLOBAL_IOU_NMS_THR}")
    print(f"Leftover fraction:  {pipeline.GLOBAL_LEFTOVER_FRACTION}")
    print(f"Edge contact px:    {pipeline.EDGE_CONTACT_MIN_PX}")
    print(f"Predict imgsz:      {args.predict_imgsz}")
    print("No-split rule:      enabled")

    model = YOLO(str(weights))

    try:
        if (
            not args.overwrite
            and final_geojson.is_file()
            and summary_csv.is_file()
        ):
            print("Existing legacy prediction found; reusing it.")
        else:
            pipeline.predict_phase_ensemble(
                model=model,
                tif_path=crop_tif,
                final_geojson=final_geojson,
                deleted_phase0_geojson=deleted_phase0_geojson,
                deleted_phase250_geojson=deleted_phase250_geojson,
                deleted_merged_geojson=deleted_merged_geojson,
                final_png=final_png,
                summary_csv=summary_csv,
                run_name=args.run_name,
                predict_imgsz=args.predict_imgsz,
                device=args.device,
            )
    finally:
        del model

    fixed_outputs = assign_and_write_layers(
        final_geojson=final_geojson,
        out_dir=out_dir,
        district_slug=district_slug,
        exact_geom=exact_geom,
        buffer_geom=buffer_geom,
        overwrite=args.overwrite,
    )

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": "06_predict_leipzig_map.py",
        "purpose": "District-wise Leipzig tree-crown map production using the selected phase-ensemble prediction workflow.",
        "run_name": args.run_name,
        "weights": str(weights),
        "candidate_name": cand,
        "district_slug": district_slug,
        "district_name": district_name,
        "tile_manifest_csv": str(paths["manifest_csv"]),
        "boundary_gpkg": str(paths["boundary_gpkg"]),
        "buffer_gpkg": str(paths["buffer_gpkg"]),
        "out_dir": str(out_dir),
        "work_dir": str(work_dir),
        "crop_info": crop_info,
        "prediction_settings": {
            "confidence": float(args.confidence),
            "model_nms_iou": float(args.model_nms_iou),
            "global_iou_nms_threshold": float(args.polygon_iou_nms),
            "global_leftover_fraction": float(args.retained_fraction),
            "edge_contact_min_px": float(args.edge_contact_min_px),
            "predict_imgsz": int(args.predict_imgsz),
            "window_size_px": 1000,
            "stride_px": 500,
            "phase_offsets": ["0", "250"],
            "split_rule": "preserve_all_post_subtraction_components",
        },
        "legacy_pipeline_outputs": {
            "final_geojson": str(final_geojson),
            "deleted_phase0_geojson": str(deleted_phase0_geojson),
            "deleted_phase250_geojson": str(deleted_phase250_geojson),
            "deleted_merged_geojson": str(deleted_merged_geojson),
            "final_png": str(final_png),
            "summary_csv": str(summary_csv),
        },
        "district_outputs": fixed_outputs,
    }

    metadata_json = out_dir / f"{district_slug}_prediction_metadata.json"
    metadata_json.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print()
    print("DONE")
    print(f"Buffered predictions: {fixed_outputs['buffered_gpkg']}")
    print(f"Centroid predictions: {fixed_outputs['centroid_gpkg']}")
    print(f"Clipped predictions:  {fixed_outputs['clipped_gpkg']}")
    print(f"Metadata:             {metadata_json}")

    return {
        "district_slug": district_slug,
        "district_name": district_name,
        "metadata": str(metadata_json),
        **fixed_outputs,
    }


def main() -> None:
    args = parse_args()

    if args.dry_run:
        print_dry_run(args)
        return

    weights = resolve_path(args.weights)
    tile_base = resolve_path(args.tile_base)
    output_base = resolve_path(args.output_dir)
    cand = candidate_name(args.confidence, args.polygon_iou_nms, args.retained_fraction)

    if not weights.is_file():
        stop(f"Missing model weights: {weights}")

    if not tile_base.is_dir():
        stop(f"Missing tile-base directory: {tile_base}")

    districts = list(DISTRICT_NAMES) if args.district == "all" else [args.district]

    rows = []

    for district_slug in districts:
        rows.append(
            run_one_district(
                district_slug=district_slug,
                args=args,
                weights=weights,
                tile_base=tile_base,
                output_base=output_base,
                cand=cand,
            )
        )

    summary = pd.DataFrame(rows)
    summary_path = output_base / cand / "leipzig_district_prediction_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)

    heading("LEIPZIG MAP PREDICTION DONE")
    print(f"Districts processed: {len(rows)}")
    print(f"Summary CSV:         {summary_path}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
