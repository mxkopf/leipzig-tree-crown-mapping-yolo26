#!/usr/bin/env python3
"""
Evaluate the final district-wise Leipzig map against Leipzig/Auwald test tiles.

This is a map-consistency evaluation, not the main formal prediction-performance
evaluation. The formal performance evaluation is produced by:

  scripts/05_evaluate_predictions.py

This script clips the final Leipzig map polygons back to the same Leipzig/Auwald
test-tile extents used in the formal evaluation and compares the resulting
metrics.

Default inputs:
- formal tile metrics from 05_evaluate_predictions.py,
- district-wise Leipzig map outputs from 06_predict_leipzig_map.py.

Main outputs:
- per-tile Leipzig-map metrics,
- aggregate comparison with the formal evaluation workflow,
- metadata JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import geopandas as gpd
import pandas as pd
from shapely.geometry import box


EXPECTED_CRS = "EPSG:25833"
DEFAULT_CANDIDATE = "c0p16_nms0p5_ret0p7"
DEFAULT_IOU_THRESHOLD = 0.50
MAP_EVALUATION_AREAS = {"Leipzig", "Auwald"}

METRIC_ORDER = [
    ("Precision", "precision"),
    ("Recall", "recall"),
    ("F1", "f1"),
    ("Mean matched IoU", "mean_matched_iou"),
    ("Crown-count ratio", "count_ratio"),
    ("Crown-area ratio", "area_ratio"),
]


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


ROOT = repository_root()


def stop(message: str) -> None:
    raise SystemExit(f"STOP: {message}")


def resolve_path(value: str | Path, root: Path = ROOT) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the final Leipzig map against Leipzig/Auwald test tiles."
    )

    parser.add_argument(
        "--tile-metrics",
        default="runs/final_tuned_yolo26x_rgbi_areastratified/05_prediction_evaluation/selected_candidate_tile_metrics.csv",
        help="Tile-level formal prediction metrics from 05_evaluate_predictions.py.",
    )
    parser.add_argument(
        "--map-dir",
        default="runs/final_tuned_yolo26x_rgbi_areastratified/06_leipzig_map_predictions",
        help="Directory containing final Leipzig map GeoPackages.",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/final_tuned_yolo26x_rgbi_areastratified/07_leipzig_map_evaluation",
        help="Output directory.",
    )
    parser.add_argument(
        "--candidate-name",
        default=DEFAULT_CANDIDATE,
        help="Selected post-processing candidate name.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=DEFAULT_IOU_THRESHOLD,
        help="Greedy matching IoU threshold.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved settings and exit.",
    )

    return parser.parse_args()


def clean_text(value) -> str:
    text = str(value).strip()
    text = text.replace("(", "").replace(")", "").replace(",", "").replace("'", "")
    return text.strip()


def clean_split(value) -> str:
    text = clean_text(value).lower()
    if "test" in text:
        return "test"
    if "val" in text:
        return "val"
    return text


def clean_area(value) -> str:
    text = clean_text(value)
    for area in [
        "Leipzig",
        "Auwald",
        "Chemnitz",
        "Hohes_Holz",
        "Kalebsberg",
        "Rostock",
        "Tharandter_Wald",
    ]:
        if area in text:
            return area
    return text


def norm_col(name: str) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def find_col(df: pd.DataFrame, options: list[str]) -> str:
    lookup = {norm_col(c): c for c in df.columns}
    for opt in options:
        key = norm_col(opt)
        if key in lookup:
            return lookup[key]
    raise KeyError(f"Could not find any of {options}. Available columns: {list(df.columns)}")


def list_tree_files(map_dir: Path, candidate_name: str) -> list[Path]:
    candidate_dir = map_dir / candidate_name

    search_roots = []
    if candidate_dir.is_dir():
        search_roots.append(candidate_dir)
    if map_dir.is_dir():
        search_roots.append(map_dir)

    files = []

    for root in search_roots:
        files.extend(sorted(root.rglob("*_predictions_centroid_in_district.gpkg")))
        files.extend(sorted(root.rglob("*_predictions_centroid_in_district_fixed.gpkg")))

    if not files and map_dir.is_dir():
        files = sorted(map_dir.glob("*.gpkg"))

    unique = []
    seen = set()
    for path in files:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)

    return unique


def empty_gdf() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs=EXPECTED_CRS)


def read_vector(path: Path, bbox_tuple=None) -> gpd.GeoDataFrame:
    kwargs = {}

    if bbox_tuple is not None:
        kwargs["bbox"] = bbox_tuple

    try:
        gdf = gpd.read_file(path, **kwargs)
    except Exception:
        kwargs.pop("bbox", None)
        gdf = gpd.read_file(path, **kwargs)

    if gdf.empty:
        return empty_gdf()

    if gdf.crs is None:
        gdf = gdf.set_crs(EXPECTED_CRS)
    elif gdf.crs.to_string() != EXPECTED_CRS:
        gdf = gdf.to_crs(EXPECTED_CRS)

    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()

    if gdf.empty:
        return empty_gdf()

    try:
        gdf["geometry"] = gdf.geometry.make_valid()
    except Exception:
        gdf["geometry"] = gdf.geometry.buffer(0)

    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    gdf = gdf.reset_index(drop=True)

    if gdf.empty:
        return empty_gdf()

    return gdf


def clip_to_tile(gdf: gpd.GeoDataFrame, tile_geom) -> gpd.GeoDataFrame:
    if gdf.empty:
        return empty_gdf()

    sub = gdf[gdf.geometry.intersects(tile_geom)].copy()

    if sub.empty:
        return empty_gdf()

    sub["geometry"] = sub.geometry.intersection(tile_geom)
    sub = sub[sub.geometry.notna()].copy()
    sub = sub[~sub.geometry.is_empty].copy()

    if sub.empty:
        return empty_gdf()

    try:
        sub["geometry"] = sub.geometry.make_valid()
    except Exception:
        sub["geometry"] = sub.geometry.buffer(0)

    sub = sub[sub.geometry.notna()].copy()
    sub = sub[~sub.geometry.is_empty].copy()
    sub = sub.reset_index(drop=True)

    if sub.empty:
        return empty_gdf()

    return gpd.GeoDataFrame(sub, geometry="geometry", crs=EXPECTED_CRS)


def read_map_predictions_for_tile(tree_files: list[Path], tile_geom) -> gpd.GeoDataFrame:
    frames = []
    bbox_tuple = tile_geom.bounds

    for path in tree_files:
        gdf = read_vector(path, bbox_tuple=bbox_tuple)

        if gdf.empty:
            continue

        clipped = clip_to_tile(gdf, tile_geom)

        if clipped.empty:
            continue

        clipped["source_map_file"] = path.name
        frames.append(clipped)

    if not frames:
        return empty_gdf()

    out = pd.concat(frames, ignore_index=True)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=EXPECTED_CRS)

    out["__wkb__"] = out.geometry.apply(lambda geom: geom.wkb_hex)
    out = out.drop_duplicates("__wkb__").drop(columns=["__wkb__"])
    out = out.reset_index(drop=True)

    return out


def iou(a, b) -> float:
    if a is None or b is None or a.is_empty or b.is_empty:
        return 0.0
    if not a.intersects(b):
        return 0.0

    inter = a.intersection(b).area
    if inter <= 0:
        return 0.0

    union = a.area + b.area - inter
    if union <= 0:
        return 0.0

    return float(inter / union)


def greedy_match(refs: gpd.GeoDataFrame, preds: gpd.GeoDataFrame, iou_threshold: float) -> list[float]:
    if refs.empty or preds.empty:
        return []

    refs = refs.reset_index(drop=True)
    preds = preds.reset_index(drop=True)

    pairs: list[tuple[float, int, int]] = []

    try:
        sindex = preds.sindex

        for ref_idx, ref_geom in enumerate(refs.geometry):
            candidate_idx = list(sindex.query(ref_geom, predicate="intersects"))

            for pred_idx in candidate_idx:
                value = iou(ref_geom, preds.geometry.iloc[int(pred_idx)])
                if value >= iou_threshold:
                    pairs.append((value, ref_idx, int(pred_idx)))

    except Exception:
        for ref_idx, ref_geom in enumerate(refs.geometry):
            for pred_idx, pred_geom in enumerate(preds.geometry):
                value = iou(ref_geom, pred_geom)
                if value >= iou_threshold:
                    pairs.append((value, ref_idx, pred_idx))

    pairs.sort(key=lambda x: x[0], reverse=True)

    used_refs = set()
    used_preds = set()
    matched_ious = []

    for value, ref_idx, pred_idx in pairs:
        if ref_idx in used_refs or pred_idx in used_preds:
            continue

        used_refs.add(ref_idx)
        used_preds.add(pred_idx)
        matched_ious.append(float(value))

    return matched_ious


def geometry_area_sum(gdf: gpd.GeoDataFrame) -> float:
    if gdf.empty:
        return 0.0
    return float(gdf.geometry.area.sum())


def safe_div(num: float, den: float) -> float:
    if den == 0:
        return float("nan")
    return float(num / den)


def metrics_from_objects(
    refs: gpd.GeoDataFrame,
    preds: gpd.GeoDataFrame,
    iou_threshold: float,
) -> dict[str, float]:
    matched_ious = greedy_match(refs, preds, iou_threshold=iou_threshold)

    tp = len(matched_ious)
    fp = len(preds) - tp
    fn = len(refs) - tp

    pred_count = len(preds)
    ref_count = len(refs)

    pred_area = geometry_area_sum(preds)
    ref_area = geometry_area_sum(refs)

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)

    if math.isnan(precision) or math.isnan(recall) or precision + recall == 0:
        f1 = float("nan")
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "pred_count": int(pred_count),
        "ref_count": int(ref_count),
        "pred_area_m2": float(pred_area),
        "ref_area_m2": float(ref_area),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": float(sum(matched_ious) / len(matched_ious)) if matched_ious else float("nan"),
        "count_ratio": safe_div(pred_count, ref_count),
        "area_ratio": safe_div(pred_area, ref_area),
    }


def aggregate_tile_metrics(df: pd.DataFrame) -> dict[str, float]:
    tp = float(pd.to_numeric(df["tp"], errors="coerce").fillna(0).sum())
    fp = float(pd.to_numeric(df["fp"], errors="coerce").fillna(0).sum())
    fn = float(pd.to_numeric(df["fn"], errors="coerce").fillna(0).sum())

    pred_count = float(pd.to_numeric(df["pred_count"], errors="coerce").fillna(0).sum())
    ref_count = float(pd.to_numeric(df["ref_count"], errors="coerce").fillna(0).sum())
    pred_area = float(pd.to_numeric(df["pred_area_m2"], errors="coerce").fillna(0).sum())
    ref_area = float(pd.to_numeric(df["ref_area_m2"], errors="coerce").fillna(0).sum())

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)

    if math.isnan(precision) or math.isnan(recall) or precision + recall == 0:
        f1 = float("nan")
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    iou_col = "mean_matched_iou" if "mean_matched_iou" in df.columns else "iou"

    if iou_col in df.columns and tp:
        iou_values = pd.to_numeric(df[iou_col], errors="coerce").fillna(0)
        weights = pd.to_numeric(df["tp"], errors="coerce").fillna(0)
        mean_iou = float((iou_values * weights).sum() / tp)
    else:
        mean_iou = float("nan")

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "pred_count": pred_count,
        "ref_count": ref_count,
        "pred_area_m2": pred_area,
        "ref_area_m2": ref_area,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": mean_iou,
        "count_ratio": safe_div(pred_count, ref_count),
        "area_ratio": safe_div(pred_area, ref_area),
        "n_tiles": int(len(df)),
    }


def fmt2(value) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):.2f}"


def fmt4(value) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):.4f}"


def prepare_test_tiles(tile_metrics_csv: Path) -> pd.DataFrame:
    if not tile_metrics_csv.is_file():
        stop(f"Missing tile metrics CSV: {tile_metrics_csv}")

    df = pd.read_csv(tile_metrics_csv)

    split_col = find_col(df, ["split"])
    area_col = find_col(df, ["area", "region", "study_area"])
    stem_col = find_col(df, ["tile_stem", "val_stem", "stem", "image_stem", "label_stem"])

    ref_col = find_col(df, ["reference_path", "ref_path", "label_path", "label_file"])
    left_col = find_col(df, ["tile_left", "left", "xmin", "minx"])
    bottom_col = find_col(df, ["tile_bottom", "bottom", "ymin", "miny"])
    right_col = find_col(df, ["tile_right", "right", "xmax", "maxx"])
    top_col = find_col(df, ["tile_top", "top", "ymax", "maxy"])

    df = df.copy()
    df["split_clean"] = df[split_col].apply(clean_split)
    df["area_clean"] = df[area_col].apply(clean_area)
    df["tile_stem_clean"] = df[stem_col].astype(str)
    df["reference_path_clean"] = df[ref_col].astype(str)

    for new_col, old_col in [
        ("tile_left_clean", left_col),
        ("tile_bottom_clean", bottom_col),
        ("tile_right_clean", right_col),
        ("tile_top_clean", top_col),
    ]:
        df[new_col] = pd.to_numeric(df[old_col], errors="coerce")

    sub = df[
        (df["split_clean"] == "test")
        & (df["area_clean"].isin(MAP_EVALUATION_AREAS))
    ].copy()

    sub = sub.drop_duplicates(["area_clean", "tile_stem_clean"]).reset_index(drop=True)

    if sub.empty:
        stop("No Leipzig/Auwald test tiles found.")

    bounds_cols = [
        "tile_left_clean",
        "tile_bottom_clean",
        "tile_right_clean",
        "tile_top_clean",
    ]
    if sub[bounds_cols].isna().any().any():
        stop("Some tile bounds are missing or non-numeric.")

    return sub


def evaluate_map(
    *,
    tile_df: pd.DataFrame,
    tree_files: list[Path],
    iou_threshold: float,
) -> pd.DataFrame:
    rows = []

    for i, row in tile_df.iterrows():
        stem = str(row["tile_stem_clean"])
        area = str(row["area_clean"])
        ref_path = resolve_path(str(row["reference_path_clean"]))

        if not ref_path.exists():
            raise FileNotFoundError(ref_path)

        tile_geom = box(
            float(row["tile_left_clean"]),
            float(row["tile_bottom_clean"]),
            float(row["tile_right_clean"]),
            float(row["tile_top_clean"]),
        )

        print(f"[tile {i + 1:02d}/{len(tile_df):02d}] {area} {stem}")

        refs = read_vector(ref_path, bbox_tuple=tile_geom.bounds)
        refs = clip_to_tile(refs, tile_geom)

        preds = read_map_predictions_for_tile(tree_files, tile_geom)

        metrics = metrics_from_objects(refs, preds, iou_threshold=iou_threshold)

        out = {
            "area": area,
            "tile_stem": stem,
            "tile_left": float(row["tile_left_clean"]),
            "tile_bottom": float(row["tile_bottom_clean"]),
            "tile_right": float(row["tile_right_clean"]),
            "tile_top": float(row["tile_top_clean"]),
            "reference_path": str(ref_path),
        }
        out.update(metrics)
        rows.append(out)

    return pd.DataFrame(rows)


def make_comparison(old_tile_df: pd.DataFrame, map_tile_df: pd.DataFrame) -> pd.DataFrame:
    old_agg = aggregate_tile_metrics(old_tile_df)
    map_agg = aggregate_tile_metrics(map_tile_df)

    rows = []

    for label, key in METRIC_ORDER:
        old_value = old_agg[key]
        map_value = map_agg[key]

        rows.append(
            {
                "metric": label,
                "formal_evaluation_workflow": old_value,
                "leipzig_map_clipped_to_same_tiles": map_value,
                "delta_map_minus_formal": (
                    map_value - old_value
                    if pd.notna(map_value) and pd.notna(old_value)
                    else float("nan")
                ),
                "formal_rounded_2dp": fmt2(old_value),
                "map_rounded_2dp": fmt2(map_value),
            }
        )

    return pd.DataFrame(rows)


def print_dry_run(args: argparse.Namespace) -> None:
    tile_metrics = resolve_path(args.tile_metrics)
    map_dir = resolve_path(args.map_dir)
    output_dir = resolve_path(args.output_dir)
    tree_files = list_tree_files(map_dir, args.candidate_name)

    print("=" * 100)
    print("LEIPZIG MAP EVALUATION DRY RUN")
    print("=" * 100)
    print(f"tile_metrics:      {tile_metrics}")
    print(f"map_dir:           {map_dir}")
    print(f"output_dir:        {output_dir}")
    print(f"candidate_name:    {args.candidate_name}")
    print(f"tree_files_found:  {len(tree_files)}")
    for path in tree_files[:12]:
        print(f"  - {path}")
    print(f"iou_threshold:     {args.iou_threshold}")
    print(f"areas:             {sorted(MAP_EVALUATION_AREAS)}")
    print("=" * 100)
    print("Dry run only. Evaluation was not started.")
    print("=" * 100)


def main() -> None:
    args = parse_args()

    if args.dry_run:
        print_dry_run(args)
        return

    tile_metrics = resolve_path(args.tile_metrics)
    map_dir = resolve_path(args.map_dir)
    output_dir = resolve_path(args.output_dir)

    tree_files = list_tree_files(map_dir, args.candidate_name)

    if not tree_files:
        stop(f"No final Leipzig map GeoPackages found in: {map_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Formal tile metrics: {tile_metrics}")
    print(f"Leipzig map files:   {len(tree_files)}")
    print(f"Map dir:             {map_dir}")
    print(f"Output dir:          {output_dir}")

    tile_df = prepare_test_tiles(tile_metrics)

    print(f"Leipzig/Auwald test tiles: {len(tile_df)}")

    map_tile_df = evaluate_map(
        tile_df=tile_df,
        tree_files=tree_files,
        iou_threshold=args.iou_threshold,
    )

    comparison = make_comparison(tile_df, map_tile_df)

    old_agg = aggregate_tile_metrics(tile_df)
    map_agg = aggregate_tile_metrics(map_tile_df)

    per_tile_path = output_dir / "leipzig_map_test_tile_metrics.csv"
    comparison_path = output_dir / "leipzig_map_test_consistency_comparison.csv"
    metadata_path = output_dir / "leipzig_map_test_consistency_metadata.json"

    map_tile_df.to_csv(per_tile_path, index=False)
    comparison.to_csv(comparison_path, index=False)

    metadata = {
        "n_tiles": int(len(tile_df)),
        "areas": sorted(MAP_EVALUATION_AREAS),
        "iou_threshold": float(args.iou_threshold),
        "formal_tile_metrics_csv": str(tile_metrics),
        "map_dir": str(map_dir),
        "tree_files": [str(path) for path in tree_files],
        "method": (
            "Reference crowns and final Leipzig-map predicted crowns were clipped "
            "to the same test-tile extents stored in selected_candidate_tile_metrics.csv. "
            "Object matching used greedy one-to-one IoU matching."
        ),
        "formal_evaluation_workflow": old_agg,
        "leipzig_map_clipped_to_same_tiles": map_agg,
        "outputs": {
            "per_tile_metrics": str(per_tile_path),
            "comparison": str(comparison_path),
            "metadata": str(metadata_path),
        },
    }

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== Leipzig/Auwald test consistency check ===")
    print(f"Tiles:            {len(tile_df)}")
    print(f"Formal ref_count: {old_agg['ref_count']:.0f}")
    print(f"Map ref_count:    {map_agg['ref_count']:.0f}")
    print(f"Formal pred_count:{old_agg['pred_count']:.0f}")
    print(f"Map pred_count:   {map_agg['pred_count']:.0f}")

    print("\nMetric comparison:")
    show = comparison[
        [
            "metric",
            "formal_rounded_2dp",
            "map_rounded_2dp",
            "delta_map_minus_formal",
        ]
    ].copy()
    show["delta_map_minus_formal"] = show["delta_map_minus_formal"].map(fmt4)
    print(show.to_string(index=False))

    print("\nOutputs:")
    print(f"  {per_tile_path}")
    print(f"  {comparison_path}")
    print(f"  {metadata_path}")


if __name__ == "__main__":
    main()
