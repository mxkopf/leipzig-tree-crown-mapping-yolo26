#!/usr/bin/env python3
"""
Evaluate final post-processed validation/test predictions.

This script evaluates clipped per-tile prediction GeoJSONs against georeferenced
reference crown polygons. It reproduces the formal prediction-performance
evaluation used for the final workflow.

Main outputs:
- tile-level metrics,
- pooled complete validation/test metrics,
- pooled Leipzig evaluation-area metrics,
- urban/non-forest versus forest test-context metrics,
- compact LaTeX tables.

The script expects predictions from:

  scripts/04_predict_evaluation_tiles.py

Default selected candidate:
  c0p16_nms0p5_ret0p7
"""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import geopandas as gpd
import pandas as pd
from shapely.geometry import MultiPolygon, box
from shapely.ops import unary_union

try:
    from shapely.validation import make_valid
except ImportError:
    def make_valid(geometry):
        return geometry.buffer(0)


IOU_THRESHOLD = 0.50
MIN_CLIPPED_PRED_AREA_M2 = 1.0

LEIPZIG_EVALUATION_AREAS = ["Leipzig", "Auwald"]

URBAN_NONFOREST_CONTEXT_AREAS = ["Leipzig", "Chemnitz", "Rostock"]
FOREST_CONTEXT_AREAS = ["Auwald", "Hohes_Holz", "Kalebsberg", "Tharandter_Wald"]


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


ROOT = repository_root()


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


def candidate_name_from_values(conf: float, nms: float, retained: float) -> str:
    return f"c{token(conf)}_nms{token(nms)}_ret{token(retained)}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate final post-processed validation/test predictions."
    )

    parser.add_argument(
        "--prediction-dir",
        default="runs/final_tuned_yolo26x_rgbi_areastratified/04_evaluation_tile_predictions",
        help="Directory created by 04_predict_evaluation_tiles.py.",
    )
    parser.add_argument(
        "--assignment-csv",
        default="data/source_full_tiles_crop_val_test/validation_test_crop_assignment.csv",
        help="Validation/test tile assignment CSV.",
    )
    parser.add_argument(
        "--label-base-dir",
        default="data",
        help="Base data directory containing val/test georeferenced label folders.",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/final_tuned_yolo26x_rgbi_areastratified/05_prediction_evaluation",
        help="Output directory for evaluation metrics and tables.",
    )
    parser.add_argument("--candidate-name", default=None)
    parser.add_argument("--confidence", type=float, default=0.16)
    parser.add_argument("--nms", type=float, default=0.50)
    parser.add_argument("--retained", type=float, default=0.70)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")

    return parser.parse_args()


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


def read_polygons_from_file(path: Path, forced_crs: str, min_area_m2: float = 0.0) -> list:
    if not path.is_file():
        raise FileNotFoundError(f"Missing polygon file: {path}")

    try:
        text = path.read_text(encoding="utf-8", errors="ignore")[:1000]
        if '"features": []' in text or '"features":[]' in text:
            return []
    except Exception:
        pass

    gdf = gpd.read_file(path)

    if gdf.empty or "geometry" not in gdf.columns:
        return []

    gdf = gdf.set_crs(forced_crs, allow_override=True)

    geoms = []
    for geom in gdf.geometry:
        cleaned = clean_geometry(geom)
        if cleaned is None:
            continue
        if cleaned.area < min_area_m2:
            continue
        geoms.append(cleaned)

    return geoms


def load_assignment(path: Path) -> pd.DataFrame:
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
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        stop("Assignment CSV missing columns:\n- " + "\n- ".join(missing))

    frame = frame.copy()
    frame["split"] = frame["split"].astype(str)
    frame["area"] = frame["area"].astype(str)
    frame["val_stem"] = frame["val_stem"].astype(str)

    return frame.sort_values(["split", "area", "val_stem"]).reset_index(drop=True)


def resolve_label_path(row: pd.Series, label_base_dir: Path) -> Path:
    value = row.get("label_file", None)

    if value is not None and not pd.isna(value) and str(value).strip():
        path = resolve_path(str(value))
        if path.is_file():
            return path

    fallback = (
        label_base_dir
        / f"{row['split']}_labels_areastratified_georef"
        / f"{row['val_stem']}.geojson"
    )

    if fallback.is_file():
        return fallback

    raise FileNotFoundError(
        f"Could not resolve label file for split={row['split']} "
        f"stem={row['val_stem']}"
    )


def prediction_path(prediction_dir: Path, candidate_name: str, row: pd.Series) -> Path:
    return (
        prediction_dir
        / "clipped_to_119_tiles"
        / "per_tile_native_crs"
        / candidate_name
        / str(row["split"])
        / str(row["area"])
        / f"{row['val_stem']}__{candidate_name}__clipped_native.geojson"
    )


def greedy_iou_match(pred_geoms: list, ref_geoms: list, threshold: float) -> dict:
    if not pred_geoms and not ref_geoms:
        return {"tp": 0, "fp": 0, "fn": 0, "iou_sum": 0.0, "mean_matched_iou": 0.0}

    if not pred_geoms:
        return {"tp": 0, "fp": 0, "fn": len(ref_geoms), "iou_sum": 0.0, "mean_matched_iou": 0.0}

    if not ref_geoms:
        return {"tp": 0, "fp": len(pred_geoms), "fn": 0, "iou_sum": 0.0, "mean_matched_iou": 0.0}

    candidate_pairs = []

    try:
        ref_gdf = gpd.GeoDataFrame(
            {"ref_index": list(range(len(ref_geoms)))},
            geometry=ref_geoms,
            crs=None,
        )
        sindex = ref_gdf.sindex

        def possible_refs(pred_geom):
            return list(sindex.query(pred_geom, predicate="intersects"))

    except Exception:
        def possible_refs(pred_geom):
            return range(len(ref_geoms))

    for pred_index, pred_geom in enumerate(pred_geoms):
        if pred_geom is None or pred_geom.is_empty:
            continue

        for ref_index in possible_refs(pred_geom):
            ref_geom = ref_geoms[int(ref_index)]
            if ref_geom is None or ref_geom.is_empty:
                continue
            if not pred_geom.intersects(ref_geom):
                continue

            inter_area = pred_geom.intersection(ref_geom).area
            if inter_area <= 0:
                continue

            union_area = pred_geom.area + ref_geom.area - inter_area
            if union_area <= 0:
                continue

            iou = inter_area / union_area
            if iou >= threshold:
                candidate_pairs.append((iou, pred_index, int(ref_index)))

    candidate_pairs.sort(key=lambda x: (-x[0], x[1], x[2]))

    matched_preds = set()
    matched_refs = set()
    iou_sum = 0.0

    for iou, pred_index, ref_index in candidate_pairs:
        if pred_index in matched_preds or ref_index in matched_refs:
            continue
        matched_preds.add(pred_index)
        matched_refs.add(ref_index)
        iou_sum += float(iou)

    tp = len(matched_preds)
    fp = len(pred_geoms) - tp
    fn = len(ref_geoms) - tp
    mean_iou = iou_sum / tp if tp > 0 else 0.0

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "iou_sum": float(iou_sum),
        "mean_matched_iou": float(mean_iou),
    }


def fbeta(precision: float, recall: float, beta: float) -> float:
    if precision <= 0 or recall <= 0:
        return 0.0

    beta2 = beta * beta
    denom = beta2 * precision + recall

    if denom <= 0:
        return 0.0

    return (1.0 + beta2) * precision * recall / denom


def ratio(pred_value: float, ref_value: float) -> float:
    if ref_value == 0 and pred_value == 0:
        return 1.0
    if ref_value == 0 and pred_value > 0:
        return math.inf
    return float(pred_value / ref_value)


def metrics_from_counts(
    *,
    tp: int,
    fp: int,
    fn: int,
    pred_count: int,
    ref_count: int,
    pred_area_m2: float,
    ref_area_m2: float,
    iou_sum: float,
) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    f1 = fbeta(precision, recall, 1.0)
    f2 = fbeta(precision, recall, 2.0)
    f3 = fbeta(precision, recall, 3.0)

    mean_iou = iou_sum / tp if tp > 0 else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f2": float(f2),
        "f3": float(f3),
        "mean_matched_iou": float(mean_iou),
        "iou": float(mean_iou),
        "count_ratio": ratio(float(pred_count), float(ref_count)),
        "area_ratio": ratio(float(pred_area_m2), float(ref_area_m2)),
    }


def evaluate_tile(
    *,
    candidate_name: str,
    row: pd.Series,
    prediction_dir: Path,
    label_base_dir: Path,
) -> dict:
    source_crs = str(row["source_crs"])

    tile_geom = box(
        float(row["tile_left"]),
        float(row["tile_bottom"]),
        float(row["tile_right"]),
        float(row["tile_top"]),
    )
    tile_area_m2 = float(tile_geom.area)

    label_path = resolve_label_path(row, label_base_dir)
    pred_path = prediction_path(prediction_dir, candidate_name, row)

    ref_raw = read_polygons_from_file(label_path, forced_crs=source_crs)
    pred_raw = read_polygons_from_file(
        pred_path,
        forced_crs=source_crs,
        min_area_m2=MIN_CLIPPED_PRED_AREA_M2,
    )

    ref_geoms = []
    for geom in ref_raw:
        if geom is None or geom.is_empty or not geom.intersects(tile_geom):
            continue
        clipped = clean_geometry(geom.intersection(tile_geom))
        if clipped is not None and clipped.area > 0:
            ref_geoms.append(clipped)

    pred_geoms = []
    for geom in pred_raw:
        if geom is None or geom.is_empty or not geom.intersects(tile_geom):
            continue
        clipped = clean_geometry(geom.intersection(tile_geom))
        if clipped is not None and clipped.area >= MIN_CLIPPED_PRED_AREA_M2:
            pred_geoms.append(clipped)

    match = greedy_iou_match(
        pred_geoms=pred_geoms,
        ref_geoms=ref_geoms,
        threshold=IOU_THRESHOLD,
    )

    pred_count = len(pred_geoms)
    ref_count = len(ref_geoms)
    pred_area_m2 = float(sum(g.area for g in pred_geoms))
    ref_area_m2 = float(sum(g.area for g in ref_geoms))

    metrics = metrics_from_counts(
        tp=match["tp"],
        fp=match["fp"],
        fn=match["fn"],
        pred_count=pred_count,
        ref_count=ref_count,
        pred_area_m2=pred_area_m2,
        ref_area_m2=ref_area_m2,
        iou_sum=match["iou_sum"],
    )

    ref_cover = ref_area_m2 / tile_area_m2 if tile_area_m2 > 0 else math.nan
    pred_cover = pred_area_m2 / tile_area_m2 if tile_area_m2 > 0 else math.nan

    out = {
        "candidate_name": candidate_name,
        "split": str(row["split"]),
        "area": str(row["area"]),
        "val_stem": str(row["val_stem"]),
        "source_crs": source_crs,
        "tile_left": float(row["tile_left"]),
        "tile_bottom": float(row["tile_bottom"]),
        "tile_right": float(row["tile_right"]),
        "tile_top": float(row["tile_top"]),
        "tile_area_m2": tile_area_m2,
        "label_file": str(label_path),
        "prediction_file": str(pred_path),
        "tp": int(match["tp"]),
        "fp": int(match["fp"]),
        "fn": int(match["fn"]),
        "iou_sum": float(match["iou_sum"]),
        "pred_count": int(pred_count),
        "ref_count": int(ref_count),
        "pred_area_m2": pred_area_m2,
        "ref_area_m2": ref_area_m2,
        "reference_crown_area_cover": float(ref_cover),
        "reference_crown_area_cover_percent": float(ref_cover * 100.0),
        "predicted_crown_area_cover": float(pred_cover),
        "predicted_crown_area_cover_percent": float(pred_cover * 100.0),
    }
    out.update(metrics)

    return out


def aggregate_subset(df: pd.DataFrame, *, label: str, split: str | None = None) -> dict:
    sub = df.copy()

    if split is not None:
        sub = sub[sub["split"] == split].copy()

    tp = int(sub["tp"].sum())
    fp = int(sub["fp"].sum())
    fn = int(sub["fn"].sum())
    pred_count = int(sub["pred_count"].sum())
    ref_count = int(sub["ref_count"].sum())
    pred_area_m2 = float(sub["pred_area_m2"].sum())
    ref_area_m2 = float(sub["ref_area_m2"].sum())
    iou_sum = float(sub["iou_sum"].sum())

    metrics = metrics_from_counts(
        tp=tp,
        fp=fp,
        fn=fn,
        pred_count=pred_count,
        ref_count=ref_count,
        pred_area_m2=pred_area_m2,
        ref_area_m2=ref_area_m2,
        iou_sum=iou_sum,
    )

    return {
        "scope": label,
        "split": split if split is not None else "all",
        "n_tiles": int(len(sub)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "pred_count": pred_count,
        "ref_count": ref_count,
        "pred_area_m2": pred_area_m2,
        "ref_area_m2": ref_area_m2,
        **metrics,
    }


def aggregate_by_group(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []

    for key, sub in df.groupby(group_cols, dropna=False, sort=False):
        if len(group_cols) == 1:
            key = (key,)

        values = dict(zip(group_cols, key))
        rows.append({**values, **aggregate_subset(sub, label="group")})

    return pd.DataFrame(rows)


def make_formal_summary(tile_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for split in ["val", "test"]:
        rows.append(aggregate_subset(tile_df, label="complete_evaluation_set", split=split))

        leipzig = tile_df[
            (tile_df["split"] == split)
            & (tile_df["area"].isin(LEIPZIG_EVALUATION_AREAS))
        ].copy()
        rows.append(aggregate_subset(leipzig, label="leipzig_evaluation_area", split=split))

    return pd.DataFrame(rows)


def make_region_context_summary(tile_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    definitions = {
        "urban_nonforest_context": URBAN_NONFOREST_CONTEXT_AREAS,
        "forest_context": FOREST_CONTEXT_AREAS,
    }

    for split in ["val", "test"]:
        for context, areas in definitions.items():
            sub = tile_df[
                (tile_df["split"] == split)
                & (tile_df["area"].isin(areas))
            ].copy()
            rows.append(aggregate_subset(sub, label=context, split=split))

    return pd.DataFrame(rows)


def fmt(value: float) -> str:
    if value is None or not math.isfinite(float(value)):
        return "--"
    return f"{float(value):.2f}"


def write_formal_latex_table(summary: pd.DataFrame, path: Path) -> None:
    metric_rows = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("mean_matched_iou", "Mean matched IoU"),
        ("count_ratio", "Crown-count ratio"),
        ("area_ratio", "Crown-area ratio"),
    ]

    def get(scope: str, split: str, metric: str) -> float:
        row = summary[
            (summary["scope"] == scope)
            & (summary["split"] == split)
        ]
        if row.empty:
            return math.nan
        return float(row.iloc[0][metric])

    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \caption{Performance of the final post-processed prediction workflow for the complete evaluation set and the Leipzig evaluation area.}",
        r"    \label{tab:final_prediction_performance}",
        r"    \begin{tabularx}{\textwidth}{@{}Xrrrr@{}}",
        r"        \toprule",
        r"        & \multicolumn{2}{c}{\textbf{Complete evaluation set}}",
        r"        & \multicolumn{2}{c}{\textbf{Leipzig evaluation area}} \\",
        r"        \cmidrule(lr){2-3}",
        r"        \cmidrule(lr){4-5}",
        r"        \textbf{Metric}",
        r"        & \textbf{Validation}",
        r"        & \textbf{Test}",
        r"        & \textbf{Validation}",
        r"        & \textbf{Test} \\",
        r"        \midrule",
    ]

    for metric, label in metric_rows:
        lines.append(
            f"        {label:<20} & "
            f"{fmt(get('complete_evaluation_set', 'val', metric))} & "
            f"{fmt(get('complete_evaluation_set', 'test', metric))} & "
            f"{fmt(get('leipzig_evaluation_area', 'val', metric))} & "
            f"{fmt(get('leipzig_evaluation_area', 'test', metric))} \\\\"
        )

    lines.extend(
        [
            r"        \bottomrule",
            r"    \end{tabularx}",
            r"\end{table}",
            "",
            r"\FloatBarrier",
            "",
        ]
    )

    path.write_text("\n".join(lines), encoding="utf-8")


def write_region_context_latex_table(summary: pd.DataFrame, path: Path) -> None:
    metric_rows = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("mean_matched_iou", "Mean matched IoU"),
        ("count_ratio", "Crown-count ratio"),
        ("area_ratio", "Crown-area ratio"),
    ]

    test = summary[summary["split"] == "test"].copy()

    def get(scope: str, metric: str) -> float:
        row = test[test["scope"] == scope]
        if row.empty:
            return math.nan
        return float(row.iloc[0][metric])

    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \caption{Performance of the final post-processed prediction workflow for the urban / non-forest and forest test contexts.}",
        r"    \label{tab:test_region_context_prediction_performance}",
        r"    \begin{tabularx}{\textwidth}{@{}Xrr@{}}",
        r"        \toprule",
        r"        \textbf{Metric}",
        r"        & \textbf{Urban / non-forest test context}",
        r"        & \textbf{Forest test context} \\",
        r"        \midrule",
    ]

    for metric, label in metric_rows:
        lines.append(
            f"        {label:<20} & "
            f"{fmt(get('urban_nonforest_context', metric))} & "
            f"{fmt(get('forest_context', metric))} \\\\"
        )

    lines.extend(
        [
            r"        \bottomrule",
            r"    \end{tabularx}",
            r"\end{table}",
            "",
            r"\FloatBarrier",
            "",
        ]
    )

    path.write_text("\n".join(lines), encoding="utf-8")


def check_inputs(
    *,
    assignment: pd.DataFrame,
    candidate_name: str,
    prediction_dir: Path,
    label_base_dir: Path,
) -> dict:
    missing_labels = []
    missing_predictions = []

    for _, row in assignment.iterrows():
        try:
            resolve_label_path(row, label_base_dir)
        except FileNotFoundError as exc:
            missing_labels.append(str(exc))

        pred_path = prediction_path(prediction_dir, candidate_name, row)
        if not pred_path.is_file():
            missing_predictions.append(str(pred_path))

    return {
        "expected_tiles": int(len(assignment)),
        "missing_labels": missing_labels,
        "missing_predictions": missing_predictions,
    }


def print_dry_run(args: argparse.Namespace, candidate: str) -> None:
    print("=" * 100)
    print("PREDICTION EVALUATION DRY RUN")
    print("=" * 100)
    print(f"prediction_dir:   {resolve_path(args.prediction_dir)}")
    print(f"assignment_csv:   {resolve_path(args.assignment_csv)}")
    print(f"label_base_dir:   {resolve_path(args.label_base_dir)}")
    print(f"output_dir:       {resolve_path(args.output_dir)}")
    print(f"candidate_name:   {candidate}")
    print(f"IoU threshold:    {IOU_THRESHOLD}")
    print(f"min pred area m2: {MIN_CLIPPED_PRED_AREA_M2}")
    print("=" * 100)
    print("Dry run only. Evaluation was not started.")
    print("=" * 100)


def json_clean(value):
    if isinstance(value, dict):
        return {str(k): json_clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_clean(v) for v in value]
    if hasattr(value, "item"):
        return json_clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> None:
    args = parse_args()

    candidate = args.candidate_name or candidate_name_from_values(
        args.confidence,
        args.nms,
        args.retained,
    )

    if args.dry_run:
        print_dry_run(args, candidate)
        return

    prediction_dir = resolve_path(args.prediction_dir)
    assignment_csv = resolve_path(args.assignment_csv)
    label_base_dir = resolve_path(args.label_base_dir)
    output_dir = resolve_path(args.output_dir)

    assignment = load_assignment(assignment_csv)

    heading("CHECK INPUT FILES")
    check = check_inputs(
        assignment=assignment,
        candidate_name=candidate,
        prediction_dir=prediction_dir,
        label_base_dir=label_base_dir,
    )

    print(f"Expected tiles:       {check['expected_tiles']}")
    print(f"Missing labels:       {len(check['missing_labels'])}")
    print(f"Missing predictions:  {len(check['missing_predictions'])}")

    if check["missing_labels"]:
        print("\nFirst missing labels:")
        for item in check["missing_labels"][:20]:
            print(f"  {item}")

    if check["missing_predictions"]:
        print("\nFirst missing predictions:")
        for item in check["missing_predictions"][:20]:
            print(f"  {item}")

    if check["missing_labels"] or check["missing_predictions"]:
        stop("Input files are incomplete.")

    if args.check_only:
        heading("CHECK ONLY DONE")
        return

    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        stop(f"Output directory exists and is not empty. Use --overwrite: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    heading("EVALUATE TILE PREDICTIONS")

    rows = []
    for i, (_, row) in enumerate(assignment.iterrows(), start=1):
        rows.append(
            evaluate_tile(
                candidate_name=candidate,
                row=row,
                prediction_dir=prediction_dir,
                label_base_dir=label_base_dir,
            )
        )

        if i % 20 == 0 or i == len(assignment):
            print(f"  evaluated {i}/{len(assignment)} tiles", flush=True)

    tile_df = pd.DataFrame(rows)

    pooled_by_split = aggregate_by_group(tile_df, ["split"])
    pooled_by_split_area = aggregate_by_group(tile_df, ["split", "area"])
    pooled_all = pd.DataFrame([aggregate_subset(tile_df, label="all_tiles")])

    formal_summary = make_formal_summary(tile_df)
    region_context_summary = make_region_context_summary(tile_df)

    heading("WRITE OUTPUTS")

    paths = {
        "tile_metrics": output_dir / "selected_candidate_tile_metrics.csv",
        "pooled_by_split": output_dir / "selected_candidate_pooled_by_split.csv",
        "pooled_by_split_area": output_dir / "selected_candidate_pooled_by_split_area.csv",
        "pooled_all": output_dir / "selected_candidate_pooled_all.csv",
        "formal_summary": output_dir / "formal_prediction_performance_summary.csv",
        "region_context_summary": output_dir / "region_context_prediction_performance_summary.csv",
        "formal_latex": output_dir / "formal_prediction_performance_table.tex",
        "region_context_latex": output_dir / "region_context_prediction_performance_table.tex",
    }

    tile_df.to_csv(paths["tile_metrics"], index=False)
    pooled_by_split.to_csv(paths["pooled_by_split"], index=False)
    pooled_by_split_area.to_csv(paths["pooled_by_split_area"], index=False)
    pooled_all.to_csv(paths["pooled_all"], index=False)
    formal_summary.to_csv(paths["formal_summary"], index=False)
    region_context_summary.to_csv(paths["region_context_summary"], index=False)

    write_formal_latex_table(formal_summary, paths["formal_latex"])
    write_region_context_latex_table(region_context_summary, paths["region_context_latex"])

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": "05_evaluate_predictions.py",
        "candidate_name": candidate,
        "prediction_dir": str(prediction_dir),
        "assignment_csv": str(assignment_csv),
        "label_base_dir": str(label_base_dir),
        "output_dir": str(output_dir),
        "iou_threshold": IOU_THRESHOLD,
        "min_clipped_prediction_area_m2": MIN_CLIPPED_PRED_AREA_M2,
        "leipzig_evaluation_areas": LEIPZIG_EVALUATION_AREAS,
        "urban_nonforest_context_areas": URBAN_NONFOREST_CONTEXT_AREAS,
        "forest_context_areas": FOREST_CONTEXT_AREAS,
        "outputs": {key: str(path) for key, path in paths.items()},
    }

    metadata_path = output_dir / "prediction_evaluation_metadata.json"
    metadata_path.write_text(
        json.dumps(json_clean(metadata), indent=2) + "\n",
        encoding="utf-8",
    )

    for label, path in paths.items():
        print(f"{label:32s}: {path}")
    print(f"{'metadata':32s}: {metadata_path}")

    heading("SUMMARY")
    print("Formal performance summary:")
    print(formal_summary.to_string(index=False))
    print()
    print("Region-context performance summary:")
    print(region_context_summary.to_string(index=False))

    heading("DONE")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
