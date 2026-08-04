# =============================================================================
# 04_predict_rostock_post_tilebytile_tilebytile.py
# =============================================================================
#
# Diagnostic full-Rostock prediction script.
#
# Goal:
#   Compare two input paths for the SAME RGBI4 model:
#
#     1. NumPy HWC path:
#        source=image_uint8_hwc
#
#     2. Tensor BCHW path:
#        source=tensor_float_bchw
#
# Both use:
#   - RGBI4 only: [Red, Green, Blue, NIR]
#   - end2end=False
#   - F3 confidence from eval_final_ALL_end2endF/operating_point_summary.csv
#   - IoU NMS 0.5
#   - no_overlap_subtract_leftover_0.5
#
# Outputs:
#   runs/<run_name>/predict_rostock_post_tilebytile_tilebytile/
#     rostock_tree_crowns_f3_iou_nms_0p5_leftover_0p5_numpy.geojson
#     rostock_tree_crowns_f3_iou_nms_0p5_leftover_0p5_tensor.geojson
#     rostock_post_tilebytile_compare_summary.csv
#
# Run:
#   uv run python scripts/04_predict_rostock_post_tilebytile_tilebytile.py
#
# =============================================================================

from pathlib import Path
import sys
import math
import warnings
import zipfile
import shutil
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import rasterio
from rasterio.enums import Resampling

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Prepared YOLO train/val tiles intentionally have no map transform.
# Their F3 matching is pixel-based, so this warning is irrelevant here.
from rasterio.errors import NotGeoreferencedWarning
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
from rasterio.windows import Window
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid
import geopandas as gpd
from ultralytics import YOLO

from src.utils import load_config, get_project_paths, print_section
from src.channels import apply_channel_strategy


# =============================================================================
# User settings
# =============================================================================

# Create one output per validation-selected operating point.
# Both values are read from the matching NumPy 04_2 outputs on VAL.
THRESHOLD_METRICS = ("f2", "f3")
THRESHOLD_METRIC = None  # Assigned inside main() for each prediction.
THRESHOLD_SPLIT = "val"

# Final custom polygon post-processing for this mapping run.
IOU_NMS_THR = 0.4
LEFTOVER_FRACTION = 0.6
RETINA_MASKS = True

# Keep the original 500 px -> 1024 scale:
# 1000 raw pixels are predicted at imgsz=2048.
PREDICT_IMGSZ = 2048

# Dense 1000 px windows can contain far more crowns than the usual default.
MAX_DET = 1000

# The e2eF threshold is read from the *_end2endF_iou05_numpy evaluation,
# therefore its model-level Ultralytics NMS IoU must remain 0.50 here.
E2EF_MODEL_NMS_IOU = 0.5


# =============================================================================
# Window helpers
# =============================================================================

def make_starts(length, window_size):
    """
    Create window starts. Final window is shifted to cover raster border.
    """
    if length <= window_size:
        return [0]

    starts = list(range(0, length - window_size + 1, window_size))
    final_start = length - window_size

    if starts[-1] != final_start:
        starts.append(final_start)

    return starts


def read_rgbi_window(src, row_off, col_off, window_size):
    """
    Read one raw RGBI raster window.

    Returns:
        img_rgbi: H x W x 4 uint8, channels [R, G, B, NIR]
        actual_h, actual_w
    """
    actual_w = min(window_size, src.width - col_off)
    actual_h = min(window_size, src.height - row_off)

    window = Window(
        col_off=col_off,
        row_off=row_off,
        width=actual_w,
        height=actual_h,
    )

    red = src.read(1, window=window)
    green = src.read(2, window=window)
    blue = src.read(3, window=window)
    nir = src.read(4, window=window)

    img_rgbi = np.dstack([red, green, blue, nir]).astype(np.uint8)

    return img_rgbi, actual_h, actual_w


def make_numpy_image(img_rgbi, actual_h, actual_w, window_size, channel_strategy):
    """
    Make HWC uint8 NumPy image for YOLO.

    For RGBI4, this should be H x W x 4 with channel order:
        [R, G, B, NIR]

    No 3-channel BGR reversal is used here because this diagnostic is RGBI4-only.
    """
    image_selected = apply_channel_strategy(img_rgbi, channel_strategy)

    if image_selected.ndim != 3:
        raise ValueError(
            f"Channel strategy {channel_strategy} returned invalid shape: "
            f"{image_selected.shape}"
        )

    if image_selected.shape[2] != 4:
        raise ValueError(
            "This diagnostic script is RGBI4-only. "
            f"Expected 4 channels after strategy {channel_strategy}, "
            f"got shape {image_selected.shape}."
        )

    if image_selected.dtype != np.uint8:
        image_selected = np.clip(image_selected, 0, 255).astype(np.uint8)

    image_for_yolo = np.ascontiguousarray(image_selected)

    if actual_h < window_size or actual_w < window_size:
        padded = np.zeros((window_size, window_size, 4), dtype=np.uint8)
        padded[:actual_h, :actual_w, :] = image_for_yolo
        image_for_yolo = padded

    return image_for_yolo


def make_tensor_image(img_rgbi, actual_h, actual_w, window_size, predict_imgsz, channel_strategy):
    """
    Make BCHW float32 tensor for YOLO.

    For RGBI4:
        input window H x W x 4 uint8 [R, G, B, NIR]
        output tensor 1 x 4 x predict_imgsz x predict_imgsz float32 in 0..1

    Returns:
        tensor, scale_x_back, scale_y_back

    Mask coordinates from tensor prediction are expected in resized-imgsz space,
    so we convert them back to local window coordinates using:
        x_window = x_pred * scale_x_back
        y_window = y_pred * scale_y_back
    """
    import torch.nn.functional as F

    image_selected = apply_channel_strategy(img_rgbi, channel_strategy)

    if image_selected.ndim != 3:
        raise ValueError(
            f"Channel strategy {channel_strategy} returned invalid shape: "
            f"{image_selected.shape}"
        )

    if image_selected.shape[2] != 4:
        raise ValueError(
            "This diagnostic script is RGBI4-only. "
            f"Expected 4 channels after strategy {channel_strategy}, "
            f"got shape {image_selected.shape}."
        )

    if image_selected.dtype != np.uint8:
        image_selected = np.clip(image_selected, 0, 255).astype(np.uint8)

    if actual_h < window_size or actual_w < window_size:
        padded = np.zeros((window_size, window_size, 4), dtype=np.uint8)
        padded[:actual_h, :actual_w, :] = image_selected
        image_selected = padded

    # HWC uint8 -> BCHW float32 0..1
    arr = image_selected.astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))  # C,H,W
    tensor = torch.from_numpy(arr).unsqueeze(0).contiguous()

    _, _, h, w = tensor.shape

    tensor = F.interpolate(
        tensor,
        size=(int(predict_imgsz), int(predict_imgsz)),
        mode="bilinear",
        align_corners=False,
    ).contiguous()

    scale_x_back = w / float(predict_imgsz)
    scale_y_back = h / float(predict_imgsz)

    return tensor, scale_x_back, scale_y_back


# =============================================================================
# Threshold helper
# =============================================================================

def find_f3_conf(run_dir, eval_subdir):
    """
    Read best_f3_conf from an existing evaluation CSV.

    This does not run evaluation or generate a new threshold.
    Called once per head:
      - e2eT: eval_final_ALL
      - e2eF: eval_final_ALL_end2endF
    """
    csv_path = run_dir / eval_subdir / "operating_point_summary.csv"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing F3 threshold CSV: {csv_path}\n"
            "Run the matching 03_6 evaluation script first."
        )

    df = pd.read_csv(csv_path)

    if "split" not in df.columns:
        raise KeyError(f"No split column in {csv_path}")

    row = df[df["split"].astype(str) == THRESHOLD_SPLIT]

    if row.empty:
        raise KeyError(f"No split == {THRESHOLD_SPLIT!r} in {csv_path}")

    if "best_f3_conf" not in row.columns:
        raise KeyError(f"No best_f3_conf column in {csv_path}")

    conf = float(row.iloc[0]["best_f3_conf"])

    if not math.isfinite(conf):
        raise ValueError(f"Invalid best_f3_conf={conf} in {csv_path}")

    print_section("F3 CONFIDENCE")
    print(f"Source CSV:      {csv_path}")
    print(f"Threshold split: {THRESHOLD_SPLIT}")
    print(f"best_f3_conf:    {conf:.6f}")

    return conf, csv_path

# =============================================================================
# Validation-selected threshold reader
# =============================================================================

def _normalize_token(value):
    return "".join(ch for ch in str(value).lower() if ch.isalnum())


def read_selected_grid_threshold(run_dir, eval_dir_candidates, expected_head, metric_name):
    """
    Read one validation-selected F2/F3 confidence from a NumPy 04_2 output.

    The normal NumPy grid contains both heads, so it is filtered to `normal`.
    The e2eF_iou05 NumPy grid is filtered to `end2endF`.
    """
    metric_name = str(metric_name).lower().strip()

    if metric_name not in {"f2", "f3"}:
        raise ValueError(
            f"metric_name must be 'f2' or 'f3', got {metric_name!r}"
        )

    csv_path = None
    tried = []

    for eval_dir_name in eval_dir_candidates:
        candidate = run_dir / eval_dir_name / "thresholds_used.csv"
        tried.append(candidate)

        if candidate.is_file():
            csv_path = candidate
            break

    if csv_path is None:
        tried_text = "\n".join(f"  - {path}" for path in tried)
        raise FileNotFoundError(
            "Could not find NumPy threshold-calibration CSV. Tried:\n"
            f"{tried_text}"
        )

    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError(f"Threshold CSV is empty: {csv_path}")

    selected = df.copy()

    if "threshold_split" in selected.columns:
        selected = selected[
            selected["threshold_split"].astype(str).str.lower() == THRESHOLD_SPLIT
        ]

    head_columns = [
        col for col in ["head", "head_name", "head_tag"]
        if col in selected.columns
    ]

    if head_columns:
        expected = _normalize_token(expected_head)
        head_mask = np.zeros(len(selected), dtype=bool)

        for col in head_columns:
            head_mask |= (
                selected[col]
                .astype(str)
                .map(_normalize_token)
                .eq(expected)
                .to_numpy()
            )

        selected = selected.loc[head_mask]

    elif "end2end_false" in selected.columns:
        expected_e2ef = _normalize_token(expected_head) == "end2endf"
        values = selected["end2end_false"].astype(str).str.lower()
        is_e2ef = values.isin({"true", "1", "yes"})
        selected = selected.loc[is_e2ef if expected_e2ef else ~is_e2ef]

    if selected.empty:
        raise KeyError(
            f"No rows for head={expected_head!r}, split={THRESHOLD_SPLIT!r} "
            f"in {csv_path}. Columns: {list(df.columns)}"
        )

    # 04_2 thresholds_used.csv stores the selected metric directly in:
    # strategy = f1 / f2 / f3
    if "strategy" not in selected.columns:
        raise KeyError(
            f"No 'strategy' column in {csv_path}. "
            f"Available columns: {list(df.columns)}"
        )

    selected = selected[
        selected["strategy"].astype(str).str.strip().str.lower() == metric_name
    ]

    if selected.empty:
        raise KeyError(
            f"Could not find strategy={metric_name!r} row in {csv_path}. "
            f"Available strategies: "
            f"{sorted(df['strategy'].dropna().astype(str).unique())}"
        )

    if "confidence" not in selected.columns:
        raise KeyError(f"No 'confidence' column in {csv_path}")

    confidences = pd.to_numeric(selected["confidence"], errors="coerce").dropna()
    unique_confidences = sorted(set(float(value) for value in confidences))

    if len(unique_confidences) != 1:
        raise ValueError(
            f"Expected one {metric_name} confidence for head={expected_head!r} "
            f"in {csv_path}, got {unique_confidences}"
        )

    conf = float(unique_confidences[0])

    if not math.isfinite(conf):
        raise ValueError(f"Invalid selected confidence {conf} from {csv_path}")

    print_section(f"{metric_name.upper()} CONFIDENCE FROM NUMPY 04_2")
    print(f"Source CSV:      {csv_path}")
    print(f"Threshold split: {THRESHOLD_SPLIT}")
    print(f"Head:            {expected_head}")
    print(f"{metric_name}:             {conf:.6f}")

    return conf, csv_path

# =============================================================================
# Geometry helpers
# =============================================================================

def clean_polygon_result(geom):
    """
    Convert shapely result into one valid Polygon or None.
    If MultiPolygon appears, keep the largest polygon.
    """
    if geom is None:
        return None

    try:
        if not geom.is_valid:
            geom = make_valid(geom)

        if geom.is_empty:
            return None

        if geom.geom_type == "Polygon":
            poly = geom

        elif geom.geom_type == "MultiPolygon":
            if len(geom.geoms) == 0:
                return None
            poly = max(geom.geoms, key=lambda g: g.area)

        elif geom.geom_type == "GeometryCollection":
            polys = [g for g in geom.geoms if g.geom_type == "Polygon" and not g.is_empty]
            if not polys:
                return None
            poly = max(polys, key=lambda g: g.area)

        else:
            return None

        if not poly.is_valid:
            poly = make_valid(poly)

        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)

        if poly.is_empty or poly.area <= 0:
            return None

        return poly

    except Exception:
        return None


def mask_to_map_polygon(mask_xy, col_off, row_off, actual_w, actual_h, transform):
    """
    Convert local window pixel mask polygon to map-coordinate polygon.
    """
    if mask_xy is None or len(mask_xy) < 3:
        return None

    local_xy = np.asarray(mask_xy, dtype=float)

    local_xy[:, 0] = np.clip(local_xy[:, 0], 0, actual_w)
    local_xy[:, 1] = np.clip(local_xy[:, 1], 0, actual_h)

    cleaned_xy = []
    previous = None

    for x, y in local_xy:
        point = (float(x), float(y))
        if point != previous:
            cleaned_xy.append(point)
        previous = point

    if len(cleaned_xy) < 3:
        return None

    map_xy = [
        transform * (col_off + x, row_off + y)
        for x, y in cleaned_xy
    ]

    poly = clean_polygon_result(Polygon(map_xy))

    return poly


def polygon_iou(poly_a, poly_b):
    inter = poly_a.intersection(poly_b).area
    if inter <= 0:
        return 0.0

    union = poly_a.union(poly_b).area
    if union <= 0:
        return 0.0

    return float(inter / union)


def suppress_iou_nms_records(records, iou_thr):
    """
    Confidence-sorted polygon IoU NMS on map-coordinate records.
    """
    items = sorted(records, key=lambda r: r["confidence"], reverse=True)
    keep = []

    for cand in items:
        suppress = False

        for kept in keep:
            if cand["class_id"] != kept["class_id"]:
                continue

            iou = polygon_iou(cand["geometry"], kept["geometry"])

            if iou >= float(iou_thr):
                suppress = True
                break

        if not suppress:
            keep.append(cand)

    return keep


def no_overlap_subtract_leftover_records(records, min_leftover_fraction):
    """
    Confidence-sorted no-overlap subtraction with leftover filtering.

    Lower-confidence polygons lose areas already occupied by higher-confidence
    polygons of the same class. Keep only if cleaned_area/original_area >= threshold.
    """
    items = sorted(records, key=lambda r: r["confidence"], reverse=True)
    keep = []

    for cand in items:
        geom = cand["geometry"]
        original_area = float(geom.area)

        if original_area <= 0:
            continue

        same_class_kept = [
            kept["geometry"]
            for kept in keep
            if cand["class_id"] == kept["class_id"]
        ]

        if same_class_kept:
            occupied = unary_union(same_class_kept)
            cleaned = geom.difference(occupied)
        else:
            cleaned = geom

        cleaned = clean_polygon_result(cleaned)

        if cleaned is None:
            continue

        leftover_fraction = float(cleaned.area) / original_area

        if leftover_fraction < float(min_leftover_fraction):
            continue

        out = dict(cand)
        out["geometry"] = cleaned
        out["area_m2"] = float(cleaned.area)
        out["leftover_fraction"] = float(leftover_fraction)
        keep.append(out)

    return keep


def postprocess_records(records):
    """
    Apply:
      IoU NMS 0.5
      then no_overlap_subtract_leftover_0.5
    """
    after_nms = suppress_iou_nms_records(records, iou_thr=IOU_NMS_THR)

    after_leftover = no_overlap_subtract_leftover_records(
        after_nms,
        min_leftover_fraction=LEFTOVER_FRACTION,
    )

    return after_leftover, len(after_nms)


# =============================================================================
# Prediction
# =============================================================================

def records_from_result(
    result,
    source_mode,
    col_off,
    row_off,
    actual_w,
    actual_h,
    transform,
    conf_used,
    scale_x_back=None,
    scale_y_back=None,
):
    """
    Convert one YOLO result into map-coordinate prediction records.
    """
    records = []

    if result.masks is None or result.boxes is None:
        return records

    masks_xy = result.masks.xy
    confidences = result.boxes.conf.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy().astype(int)

    for det_id, mask_xy in enumerate(masks_xy):
        local_xy = np.asarray(mask_xy, dtype=float)

        if source_mode == "tensor":
            if scale_x_back is None or scale_y_back is None:
                raise ValueError("Tensor mode needs scale_x_back and scale_y_back.")

            local_xy[:, 0] = local_xy[:, 0] * float(scale_x_back)
            local_xy[:, 1] = local_xy[:, 1] * float(scale_y_back)

        poly = mask_to_map_polygon(
            mask_xy=local_xy,
            col_off=col_off,
            row_off=row_off,
            actual_w=actual_w,
            actual_h=actual_h,
            transform=transform,
        )

        if poly is None:
            continue

        records.append({
            "geometry": poly,
            "confidence": float(confidences[det_id]),
            "class_id": int(classes[det_id]),
            "area_m2": float(poly.area),
            "window_row": int(row_off),
            "window_col": int(col_off),
            "conf_threshold": float(conf_used),
            "source_mode": source_mode,
        })

    return records




def predict_with_selected_head(
    model,
    source,
    imgsz,
    conf,
    device,
    end2end,
    model_nms_iou,
):
    """
    Predict using the exact requested head mode.

    Normal e2eT: do not pass `end2end`.
    e2eF_iou05: pass end2end=False and model-level NMS IoU 0.50.
    """
    kwargs = {
        "source": source,
        "imgsz": imgsz,
        "conf": float(conf),
        "task": "segment",
        "device": device,
        "retina_masks": RETINA_MASKS,
        "save": False,
        "verbose": False,
    }

    if end2end is False:
        kwargs["end2end"] = False
        kwargs["iou"] = float(model_nms_iou)

    return model.predict(**kwargs)


def predict_full_tif(
    model,
    tif_path,
    out_geojson,
    source_mode,
    conf,
    threshold_metric,
    window_size,
    predict_imgsz,
    device,
    channel_strategy,
    head_tag,
    end2end,
    run_name,
    threshold_source_csv,
):
    """
    Predict full Leipzig GeoTIFF with one source mode.
    """
    raw_records = []
    n_raw_predictions = 0
    n_after_nms = 0

    with rasterio.open(tif_path) as src:
        if src.count < 4:
            raise ValueError(
                f"Expected at least 4 bands Red/Green/Blue/NIR, got {src.count}: {tif_path}"
            )

        row_starts = make_starts(src.height, window_size)
        col_starts = make_starts(src.width, window_size)
        total_windows = len(row_starts) * len(col_starts)

        print_section(f"PREDICT LEIPZIG {source_mode.upper()}")
        print(f"Input GeoTIFF:       {tif_path}")
        print(f"Output GeoJSON:      {out_geojson}")
        print(f"Raster size:         {src.width} x {src.height}")
        print(f"Bands:               {src.count}")
        print(f"CRS:                 {src.crs}")
        print(f"Resolution:          {src.res}")
        print(f"Window size:         {window_size}")
        print(f"YOLO predict imgsz:  {predict_imgsz}")
        print(f"Channel strategy:    {channel_strategy}")
        print(f"Source mode:         {source_mode}")
        print(f"Confidence {str(threshold_metric).upper()}:       {conf:.6f}")
        print(f"Head:                {head_tag}")
        print(
            "end2end:             "
            + ("False" if end2end is False else "not passed (normal e2eT)")
        )
        print(
            "Model NMS IoU:       "
            + (f"{E2EF_MODEL_NMS_IOU:.2f}" if end2end is False else "NMS-free")
        )
        print(f"retina_masks:        {RETINA_MASKS}")
        print(f"Postprocess:         IoU NMS {IOU_NMS_THR} -> leftover {LEFTOVER_FRACTION}")
        print(f"Total windows:       {total_windows}")

        window_idx = 0

        for row_off in row_starts:
            for col_off in col_starts:
                window_idx += 1

                print(
                    f"[{source_mode}] [{window_idx}/{total_windows}] "
                    f"row={row_off}, col={col_off}"
                )

                img_rgbi, actual_h, actual_w = read_rgbi_window(
                    src=src,
                    row_off=row_off,
                    col_off=col_off,
                    window_size=window_size,
                )

                if source_mode == "numpy":
                    source = make_numpy_image(
                        img_rgbi=img_rgbi,
                        actual_h=actual_h,
                        actual_w=actual_w,
                        window_size=window_size,
                        channel_strategy=channel_strategy,
                    )

                    results = predict_with_selected_head(
                        model=model,
                        source=source,
                        imgsz=predict_imgsz,
                        conf=conf,
                        device=device,
                        end2end=end2end,
                        model_nms_iou=E2EF_MODEL_NMS_IOU,
                    )

                    if not results:
                        continue

                    window_records = records_from_result(
                        result=results[0],
                        source_mode=source_mode,
                        col_off=col_off,
                        row_off=row_off,
                        actual_w=actual_w,
                        actual_h=actual_h,
                        transform=src.transform,
                        conf_used=conf,
                    )

                    n_raw_predictions += len(window_records)
                    window_records, n_window_after_nms = postprocess_records(window_records)
                    n_after_nms += n_window_after_nms
                    raw_records.extend(window_records)

                elif source_mode == "tensor":
                    source, scale_x_back, scale_y_back = make_tensor_image(
                        img_rgbi=img_rgbi,
                        actual_h=actual_h,
                        actual_w=actual_w,
                        window_size=window_size,
                        predict_imgsz=predict_imgsz,
                        channel_strategy=channel_strategy,
                    )

                    results = predict_with_selected_head(
                        model=model,
                        source=source,
                        imgsz=predict_imgsz,
                        conf=conf,
                        device=device,
                        end2end=end2end,
                        model_nms_iou=E2EF_MODEL_NMS_IOU,
                    )

                    if not results:
                        continue

                    window_records = records_from_result(
                        result=results[0],
                        source_mode=source_mode,
                        col_off=col_off,
                        row_off=row_off,
                        actual_w=actual_w,
                        actual_h=actual_h,
                        transform=src.transform,
                        conf_used=conf,
                        scale_x_back=scale_x_back,
                        scale_y_back=scale_y_back,
                    )

                    n_raw_predictions += len(window_records)
                    window_records, n_window_after_nms = postprocess_records(window_records)
                    n_after_nms += n_window_after_nms
                    raw_records.extend(window_records)

                else:
                    raise ValueError(f"Unknown source_mode: {source_mode}")

        # Predictions were already post-processed per window.
        # This is much faster than global polygon NMS over the whole 10000x10000 raster.
        post_records = raw_records

        if post_records:
            gdf = gpd.GeoDataFrame(post_records, geometry="geometry", crs=src.crs)
        else:
            gdf = gpd.GeoDataFrame(
                columns=[
                    "geometry",
                    "confidence",
                    "class_id",
                    "area_m2",
                    "window_row",
                    "window_col",
                    "conf_threshold",
                    "source_mode",
                    "leftover_fraction",
                ],
                geometry="geometry",
                crs=src.crs,
            )

        # Store reproducibility metadata inside every GeoJSON feature.
        gdf["run_name"] = str(run_name)
        gdf["head_tag"] = str(head_tag)
        gdf["end2end"] = bool(end2end)
        gdf["model_iou_setting"] = (
            "iou_0p50" if end2end is False else "nms_free"
        )
        gdf["threshold_source_csv"] = str(threshold_source_csv)
        gdf["postprocess_set"] = (
            f"tilewise_iou_nms_{IOU_NMS_THR:g}_leftover_{LEFTOVER_FRACTION:g}"
        )
        gdf["post_iou_nms"] = float(IOU_NMS_THR)
        gdf["post_leftover_fraction"] = float(LEFTOVER_FRACTION)

        out_geojson.parent.mkdir(parents=True, exist_ok=True)
        gdf.to_file(out_geojson, driver="GeoJSON")

    print_section(f"SUMMARY {source_mode.upper()}")
    print(f"Raw predictions:            {n_raw_predictions}")
    print(f"After tilewise IoU NMS {IOU_NMS_THR:g}: {n_after_nms}")
    print(f"After tilewise leftover {LEFTOVER_FRACTION:g}: {len(gdf)}")
    print(f"Saved:                 {out_geojson}")

    return {
        "run_name": str(run_name),
        "head_tag": str(head_tag),
        "end2end": bool(end2end),
        "model_iou_setting": "iou_0p50" if end2end is False else "nms_free",
        "threshold_source_csv": str(threshold_source_csv),
        "postprocess_set": (
            f"tilewise_iou_nms_{IOU_NMS_THR:g}_leftover_{LEFTOVER_FRACTION:g}"
        ),
        "source_mode": source_mode,
        "conf_used": float(conf),
        "raw_predictions": int(n_raw_predictions),
        "after_iou_nms": int(n_after_nms),
        "after_leftover": int(len(gdf)),
        "mean_confidence": None if len(gdf) == 0 else float(gdf["confidence"].mean()),
        "median_confidence": None if len(gdf) == 0 else float(gdf["confidence"].median()),
        "mean_area_m2": None if len(gdf) == 0 else float(gdf["area_m2"].mean()),
        "median_area_m2": None if len(gdf) == 0 else float(gdf["area_m2"].median()),
        "output_geojson": str(out_geojson),
    }



# =============================================================================
# Inline validation: calculate best F3 confidence inside this script
# =============================================================================

F3_BETA = 3.0
F3_MATCH_IOU = 0.5
F3_CACHE_CONF = 0.001


def image_to_label_path(image_path):
    """
    Convert .../images/val/name.tif -> .../labels/val/name.txt.
    """
    parts = list(image_path.parts)

    image_indices = [i for i, part in enumerate(parts) if part == "images"]
    if not image_indices:
        raise ValueError(f"Could not derive label path from image path: {image_path}")

    idx = image_indices[-1]

    return Path(
        *parts[:idx],
        "labels",
        *parts[idx + 1:],
    ).with_suffix(".txt")


def find_val_images(data_yaml):
    """
    Read data.yaml and return validation TIFF paths.
    Supports the usual Ultralytics format:
      path: /dataset/root
      val: images/val
    """
    data_yaml = Path(data_yaml)

    with data_yaml.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid data YAML: {data_yaml}")

    dataset_root = Path(data.get("path", data_yaml.parent))
    if not dataset_root.is_absolute():
        dataset_root = (data_yaml.parent / dataset_root).resolve()

    val_spec = data.get("val")
    if val_spec is None:
        raise KeyError(f"No 'val:' entry in {data_yaml}")

    if isinstance(val_spec, (str, Path)):
        val_specs = [val_spec]
    elif isinstance(val_spec, list):
        val_specs = val_spec
    else:
        raise TypeError(f"Unsupported val entry in {data_yaml}: {val_spec!r}")

    images = []

    for val_entry in val_specs:
        val_path = Path(val_entry)

        if not val_path.is_absolute():
            val_path = dataset_root / val_path

        if val_path.is_dir():
            images.extend(sorted(val_path.glob("*.tif")))
            images.extend(sorted(val_path.glob("*.tiff")))
        elif val_path.is_file():
            images.append(val_path)
        else:
            raise FileNotFoundError(
                f"Validation path from data.yaml does not exist: {val_path}"
            )

    images = sorted(set(path.resolve() for path in images))

    if not images:
        raise FileNotFoundError(
            f"No validation TIFFs found via data YAML: {data_yaml}"
        )

    return images


def read_yolo_segmentation_labels(label_path, width, height):
    """
    Read YOLO segmentation TXT labels as pixel-coordinate Shapely polygons.
    """
    label_path = Path(label_path)

    if not label_path.exists():
        return []

    records = []

    for line_no, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        values = line.strip().split()

        if not values:
            continue

        if len(values) < 7:
            raise ValueError(
                f"Expected YOLO segmentation polygon at {label_path}:{line_no}, "
                f"got {len(values)} values."
            )

        class_id = int(float(values[0]))
        coords = np.asarray(values[1:], dtype=float)

        if len(coords) % 2 != 0:
            raise ValueError(
                f"Uneven coordinate count at {label_path}:{line_no}"
            )

        xy = coords.reshape(-1, 2)
        xy[:, 0] *= float(width)
        xy[:, 1] *= float(height)

        poly = clean_polygon_result(Polygon(xy))

        if poly is None:
            continue

        records.append({
            "class_id": class_id,
            "geometry": poly,
        })

    return records


def mask_to_pixel_polygon(mask_xy, actual_w, actual_h, scale_x_back=1.0, scale_y_back=1.0):
    """
    Convert one predicted local mask to a valid pixel-coordinate polygon.
    """
    if mask_xy is None or len(mask_xy) < 3:
        return None

    xy = np.asarray(mask_xy, dtype=float).copy()

    xy[:, 0] *= float(scale_x_back)
    xy[:, 1] *= float(scale_y_back)

    xy[:, 0] = np.clip(xy[:, 0], 0, actual_w)
    xy[:, 1] = np.clip(xy[:, 1], 0, actual_h)

    cleaned_xy = []
    previous = None

    for x, y in xy:
        point = (float(x), float(y))

        if point != previous:
            cleaned_xy.append(point)

        previous = point

    if len(cleaned_xy) < 3:
        return None

    return clean_polygon_result(Polygon(cleaned_xy))


def prediction_records_for_val_image(
    model,
    image_path,
    source_mode,
    end2end,
    predict_imgsz,
    device,
    channel_strategy,
):
    """
    Run one validation image once at conf=0.001 and return raw prediction records.

    No custom polygon post-processing occurs here because the threshold is selected
    from model output first; final Leipzig output still gets the requested:
    IoU NMS 0.5 -> leftover 0.5.
    """
    with rasterio.open(image_path) as src:
        if src.count < 4:
            raise ValueError(
                f"Expected 4-band RGBI image, got {src.count} bands: {image_path}"
            )

        img_rgbi, actual_h, actual_w = read_rgbi_window(
            src=src,
            row_off=0,
            col_off=0,
            window_size=max(src.width, src.height),
        )

    # make_* helpers pad to the requested window size; for normal 500x500 val
    # tiles this remains a direct 500x500 input.
    window_size = max(actual_h, actual_w)

    if source_mode == "numpy":
        source = make_numpy_image(
            img_rgbi=img_rgbi,
            actual_h=actual_h,
            actual_w=actual_w,
            window_size=window_size,
            channel_strategy=channel_strategy,
        )

        results = model.predict(
            source=source,
            imgsz=predict_imgsz,
            conf=F3_CACHE_CONF,
            task="segment",
            device=device,
            end2end=bool(end2end),
            retina_masks=RETINA_MASKS,
            save=False,
            verbose=False,
        )

        scale_x_back = 1.0
        scale_y_back = 1.0

    elif source_mode == "tensor":
        source, scale_x_back, scale_y_back = make_tensor_image(
            img_rgbi=img_rgbi,
            actual_h=actual_h,
            actual_w=actual_w,
            window_size=window_size,
            predict_imgsz=predict_imgsz,
            channel_strategy=channel_strategy,
        )

        results = model.predict(
            source=source,
            imgsz=predict_imgsz,
            conf=F3_CACHE_CONF,
            task="segment",
            device=device,
            end2end=bool(end2end),
            retina_masks=RETINA_MASKS,
            save=False,
            verbose=False,
        )

    else:
        raise ValueError(f"Unknown source_mode: {source_mode}")

    records = []

    if not results:
        return records, actual_w, actual_h

    result = results[0]

    if result.masks is None or result.boxes is None:
        return records, actual_w, actual_h

    masks_xy = result.masks.xy
    confidences = result.boxes.conf.detach().cpu().numpy()
    classes = result.boxes.cls.detach().cpu().numpy().astype(int)

    for det_id, mask_xy in enumerate(masks_xy):
        poly = mask_to_pixel_polygon(
            mask_xy=mask_xy,
            actual_w=actual_w,
            actual_h=actual_h,
            scale_x_back=scale_x_back,
            scale_y_back=scale_y_back,
        )

        if poly is None:
            continue

        records.append({
            "confidence": float(confidences[det_id]),
            "class_id": int(classes[det_id]),
            "geometry": poly,
        })

    return records, actual_w, actual_h


def fbeta_score(precision, recall, beta=F3_BETA):
    beta_sq = float(beta) ** 2
    denominator = beta_sq * precision + recall

    if denominator <= 0:
        return 0.0

    return float((1.0 + beta_sq) * precision * recall / denominator)


def compute_best_f3_conf(
    model,
    data_yaml,
    source_mode,
    end2end,
    head_tag,
    predict_imgsz,
    device,
    channel_strategy,
):
    """
    Run validation inference at conf=0.001 and find the exact best F3 threshold.

    Confidence is processed from high to low. Therefore matching each prediction
    only once produces the same confidence-sorted TP/FP/FN behaviour as evaluating
    each threshold separately, but much faster.
    """
    val_images = find_val_images(data_yaml)

    print_section(f"INLINE F3 VALIDATION {head_tag} {source_mode.upper()}")
    print(f"Validation images:    {len(val_images)}")
    print(f"Prediction cache conf:{F3_CACHE_CONF}")
    print(f"Match IoU:            {F3_MATCH_IOU}")
    print(f"F beta:               {F3_BETA}")
    print(f"end2end:              {end2end}")
    print(
        "Model NMS IoU:        "
        + ("default (not passed)" if not end2end else "not applicable / NMS-free")
    )

    gt_by_image = {}
    all_predictions = []

    total_gt = 0

    for idx, image_path in enumerate(val_images, start=1):
        print(f"[F3 {head_tag} {source_mode}] [{idx}/{len(val_images)}] {image_path.name}")

        pred_records, width, height = prediction_records_for_val_image(
            model=model,
            image_path=image_path,
            source_mode=source_mode,
            end2end=end2end,
            predict_imgsz=predict_imgsz,
            device=device,
            channel_strategy=channel_strategy,
        )

        label_path = image_to_label_path(image_path)

        gt_records = read_yolo_segmentation_labels(
            label_path=label_path,
            width=width,
            height=height,
        )

        image_key = str(image_path)
        gt_by_image[image_key] = gt_records
        total_gt += len(gt_records)

        for pred in pred_records:
            pred["image_key"] = image_key
            all_predictions.append(pred)

    if total_gt == 0:
        raise ValueError("Validation set contains zero ground-truth objects.")

    all_predictions.sort(
        key=lambda record: record["confidence"],
        reverse=True,
    )

    unmatched_gt_indices = {
        image_key: set(range(len(gt_records)))
        for image_key, gt_records in gt_by_image.items()
    }

    tp = 0
    fp = 0
    fn = total_gt

    best = {
        "best_f3_conf": float(F3_CACHE_CONF),
        "best_f3": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "tp": 0,
        "fp": 0,
        "fn": int(total_gt),
    }

    pos = 0

    while pos < len(all_predictions):
        conf_value = float(all_predictions[pos]["confidence"])
        group_end = pos

        while (
            group_end < len(all_predictions)
            and float(all_predictions[group_end]["confidence"]) == conf_value
        ):
            group_end += 1

        for pred in all_predictions[pos:group_end]:
            image_key = pred["image_key"]
            available_gt = unmatched_gt_indices[image_key]
            gt_records = gt_by_image[image_key]

            best_gt_index = None
            best_iou = 0.0

            for gt_index in available_gt:
                gt = gt_records[gt_index]

                if pred["class_id"] != gt["class_id"]:
                    continue

                iou = polygon_iou(pred["geometry"], gt["geometry"])

                if iou >= F3_MATCH_IOU and iou > best_iou:
                    best_iou = iou
                    best_gt_index = gt_index

            if best_gt_index is not None:
                available_gt.remove(best_gt_index)
                tp += 1
                fn -= 1
            else:
                fp += 1

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f3 = fbeta_score(precision, recall, beta=F3_BETA)

        # Strictly > means ties retain the higher threshold encountered first.
        if f3 > best["best_f3"]:
            best = {
                "best_f3_conf": conf_value,
                "best_f3": float(f3),
                "precision": float(precision),
                "recall": float(recall),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
            }

        pos = group_end

    result = {
        "head_tag": str(head_tag),
        "source_mode": str(source_mode),
        "end2end": bool(end2end),
        "validation_images": int(len(val_images)),
        "ground_truth_objects": int(total_gt),
        "cached_predictions_conf_0p001": int(len(all_predictions)),
        "match_iou": float(F3_MATCH_IOU),
        "f_beta": float(F3_BETA),
        **best,
    }

    print()
    print(f"Best F3 confidence:  {result['best_f3_conf']:.6f}")
    print(f"Best F3:             {result['best_f3']:.6f}")
    print(f"Precision:           {result['precision']:.6f}")
    print(f"Recall:              {result['recall']:.6f}")
    print(f"TP / FP / FN:        {result['tp']} / {result['fp']} / {result['fn']}")

    return float(result["best_f3_conf"]), result




# =============================================================================
# Leipzig source-raster helper
# =============================================================================

LEIPZIG_PREDICTION_TILE_STEMS = (
    "dop20rgbi_33316_5692_2_sn",
    "dop20rgbi_33318_5688_2_sn",
    "dop20rgbi_33320_5692_2_sn",
)


def ensure_leipzig_prediction_tif(leipzig_dir, tile_stem):
    """Return one Leipzig prediction TIFF, restoring it from its ZIP if needed."""
    leipzig_dir = Path(leipzig_dir)
    tif_path = leipzig_dir / f"{tile_stem}.tif"

    if tif_path.is_file():
        return tif_path

    zip_path = leipzig_dir / f"{tile_stem}_tiff.zip"

    if not zip_path.is_file():
        raise FileNotFoundError(
            "Leipzig prediction source is missing.\n"
            f"Expected TIFF: {tif_path}\n"
            f"Also expected ZIP for automatic restore: {zip_path}"
        )

    print_section("RESTORE MISSING LEIPZIG SOURCE TIFF")
    print(f"ZIP source:          {zip_path}")
    print(f"Restoring TIFF to:   {tif_path}")

    with zipfile.ZipFile(zip_path) as zf:
        member = next(
            (
                name
                for name in zf.namelist()
                if Path(name).name == tif_path.name
            ),
            None,
        )

        if member is None:
            raise FileNotFoundError(
                f"ZIP does not contain expected TIFF {tif_path.name}: {zip_path}"
            )

        tif_path.parent.mkdir(parents=True, exist_ok=True)

        with zf.open(member) as source_fp, tif_path.open("wb") as target_fp:
            shutil.copyfileobj(source_fp, target_fp, length=1024 * 1024)

    if not tif_path.is_file():
        raise FileNotFoundError(f"Automatic restore failed: {tif_path}")

    print("Restore complete.")
    return tif_path




# =============================================================================
# Leipzig prediction, normal head: all views + hard filter for strong crop-edge artifacts
# =============================================================================

LEIPZIG_PREDICTION_TILES_RELATIVE = Path("data/Leipzig_prediction_tiles")

# Model inference
CONFIDENCE = 0.05
MODEL_NMS_IOU = 0.50
RETINA_MASKS = True

# Sliding windows: every prediction sees a 500 x 500 px tile.
WINDOW_SIZE_PX = 500
# Legacy defaults remain for unused older helper functions.
WINDOW_OVERLAP_PX = 50
WINDOW_STRIDE_PX = WINDOW_SIZE_PX - WINDOW_OVERLAP_PX

# Both grids are predicted completely, edge-filtered independently, then merged.
OVERLAP_VALUES_PX = (50, 250)

# Global post-processing after suspicious edge masks are deleted.
GLOBAL_IOU_NMS_THR = 0.50
GLOBAL_LEFTOVER_FRACTION = 0.50
GLOBAL_INDEX_CELL_M = 10.0

# Hard edge-artifact filter.
#
# A candidate is deleted only when its polygon has a long boundary segment
# precisely on an INTERNAL crop edge. The segment must be at least as long
# as the polygon's area-equivalent diameter.
EDGE_TOLERANCE_PX = 2.0
EDGE_CONTACT_MIN_PX = 15.0
EDGE_CONTACT_TO_EQ_DIAMETER_RATIO = 1.0

# PNG previews
PREVIEW_MAX_SIDE_PX = 2500


def benchmark_window_starts(length, window_size, overlap_px):
    """Fixed-stride overlapping starts; final window may be smaller at raster edge."""
    if not 0 <= overlap_px < window_size:
        raise ValueError(
            f"Overlap must be in [0, {window_size - 1}], got {overlap_px}."
        )

    if length <= window_size:
        return [0]

    return list(range(0, length, window_size - overlap_px))


def _bounds_intersect(bounds_a, bounds_b):
    minx_a, miny_a, maxx_a, maxy_a = bounds_a
    minx_b, miny_b, maxx_b, maxy_b = bounds_b

    return not (
        maxx_a < minx_b
        or maxx_b < minx_a
        or maxy_a < miny_b
        or maxy_b < miny_a
    )


class _SpatialHash:
    """Dynamic spatial index for efficient global polygon comparisons."""

    def __init__(self, cell_size):
        self.cell_size = float(cell_size)
        self.records = []
        self.cells = {}

    def _keys(self, bounds):
        minx, miny, maxx, maxy = bounds
        ix0 = math.floor(minx / self.cell_size)
        ix1 = math.floor(maxx / self.cell_size)
        iy0 = math.floor(miny / self.cell_size)
        iy1 = math.floor(maxy / self.cell_size)

        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                yield ix, iy

    def add(self, record):
        index = len(self.records)
        self.records.append(record)

        for key in self._keys(record["geometry"].bounds):
            self.cells.setdefault(key, []).append(index)

    def query(self, geometry, class_id):
        candidate_indices = set()

        for key in self._keys(geometry.bounds):
            candidate_indices.update(self.cells.get(key, ()))

        return [
            self.records[index]
            for index in candidate_indices
            if self.records[index]["class_id"] == class_id
            and _bounds_intersect(
                geometry.bounds,
                self.records[index]["geometry"].bounds,
            )
        ]


def global_iou_nms(records, iou_thr):
    """Confidence-sorted global polygon NMS."""
    index = _SpatialHash(GLOBAL_INDEX_CELL_M)
    kept = []

    for candidate in sorted(records, key=lambda item: item["confidence"], reverse=True):
        suppress = any(
            polygon_iou(candidate["geometry"], existing["geometry"]) >= iou_thr
            for existing in index.query(candidate["geometry"], candidate["class_id"])
        )

        if not suppress:
            kept.append(candidate)
            index.add(candidate)

    return kept


def global_leftover(records, min_leftover_fraction):
    """Confidence-ordered global overlap subtraction."""
    index = _SpatialHash(GLOBAL_INDEX_CELL_M)
    kept = []

    for candidate in sorted(records, key=lambda item: item["confidence"], reverse=True):
        original = candidate["geometry"]
        original_area = float(original.area)

        if original_area <= 0:
            continue

        earlier = index.query(original, candidate["class_id"])

        if earlier:
            occupied = unary_union([record["geometry"] for record in earlier])
            cleaned = original.difference(occupied)
        else:
            cleaned = original

        cleaned = clean_polygon_result(cleaned)

        if cleaned is None:
            continue

        leftover_fraction = float(cleaned.area) / original_area

        if leftover_fraction < min_leftover_fraction:
            continue

        output = dict(candidate)
        output["geometry"] = cleaned
        output["area_m2"] = float(cleaned.area)
        output["leftover_fraction"] = float(leftover_fraction)

        kept.append(output)
        index.add(output)

    return kept


def edge_contact_lengths_px(
    geometry,
    transform,
    col_off,
    row_off,
    actual_w,
    actual_h,
    raster_width,
    raster_height,
    tolerance_px,
):
    """
    Measure polygon-boundary length running directly along INTERNAL crop edges.

    All calculations are in pixel coordinates. The outer raster boundary is
    excluded because a crown there is not a tile-seam artifact.
    """
    contacts = {
        "left": 0.0,
        "right": 0.0,
        "top": 0.0,
        "bottom": 0.0,
    }

    if geometry is None or geometry.is_empty or geometry.geom_type != "Polygon":
        return contacts

    inverse_transform = ~transform
    coordinates = list(geometry.exterior.coords)

    for (map_x1, map_y1), (map_x2, map_y2) in zip(
        coordinates[:-1],
        coordinates[1:],
    ):
        global_col1, global_row1 = inverse_transform * (map_x1, map_y1)
        global_col2, global_row2 = inverse_transform * (map_x2, map_y2)

        x1 = float(global_col1 - col_off)
        y1 = float(global_row1 - row_off)
        x2 = float(global_col2 - col_off)
        y2 = float(global_row2 - row_off)

        segment_length_px = math.hypot(x2 - x1, y2 - y1)

        if segment_length_px <= 0:
            continue

        # Only count artificial crop boundaries with another window beyond them.
        if col_off > 0 and max(abs(x1), abs(x2)) <= tolerance_px:
            contacts["left"] += segment_length_px

        if (
            col_off + actual_w < raster_width
            and max(abs(x1 - actual_w), abs(x2 - actual_w)) <= tolerance_px
        ):
            contacts["right"] += segment_length_px

        if row_off > 0 and max(abs(y1), abs(y2)) <= tolerance_px:
            contacts["top"] += segment_length_px

        if (
            row_off + actual_h < raster_height
            and max(abs(y1 - actual_h), abs(y2 - actual_h)) <= tolerance_px
        ):
            contacts["bottom"] += segment_length_px

    return contacts


def edge_artifact_metrics(
    record,
    transform,
    raster_width,
    raster_height,
):
    """
    Return crop-edge diagnostics and whether this candidate is hard-deleted.

    Equivalent diameter is calculated in pixels from polygon area:
        d_eq = 2 * sqrt(area_px / pi)
    """
    geometry = record["geometry"]

    contacts = edge_contact_lengths_px(
        geometry=geometry,
        transform=transform,
        col_off=record["window_col"],
        row_off=record["window_row"],
        actual_w=record["window_actual_w"],
        actual_h=record["window_actual_h"],
        raster_width=raster_width,
        raster_height=raster_height,
        tolerance_px=EDGE_TOLERANCE_PX,
    )

    edge_name = max(contacts, key=contacts.get)
    max_contact_px = float(contacts[edge_name])

    pixel_area_m2 = abs(
        transform.a * transform.e - transform.b * transform.d
    )

    if pixel_area_m2 <= 0:
        raise ValueError("Could not derive positive pixel area from transform.")

    area_px = float(geometry.area) / pixel_area_m2
    equivalent_diameter_px = (
        2.0 * math.sqrt(area_px / math.pi)
        if area_px > 0
        else 0.0
    )

    ratio = (
        max_contact_px / equivalent_diameter_px
        if equivalent_diameter_px > 0
        else 0.0
    )

    # Hard delete based only on substantial contact with an internal crop edge.
    # Equivalent diameter remains exported as a diagnostic only.
    is_suspicious = max_contact_px >= EDGE_CONTACT_MIN_PX

    return {
        "edge_contact_left_px": float(contacts["left"]),
        "edge_contact_right_px": float(contacts["right"]),
        "edge_contact_top_px": float(contacts["top"]),
        "edge_contact_bottom_px": float(contacts["bottom"]),
        "edge_contact_max_px": max_contact_px,
        "edge_contact_edge": str(edge_name),
        "equivalent_diameter_px": float(equivalent_diameter_px),
        "edge_contact_to_diameter": float(ratio),
        "edge_filter_flagged": bool(is_suspicious),
    }


def _normalise_rgb(rgb):
    rgb = rgb.astype(np.float32, copy=False)
    output = np.zeros_like(rgb, dtype=np.float32)

    for channel in range(3):
        low, high = np.percentile(rgb[..., channel], (1, 99))

        if high > low:
            output[..., channel] = np.clip(
                (rgb[..., channel] - low) / (high - low),
                0,
                1,
            )

    return output


def save_preview_png(tif_path, gdf, out_png, title, line_color):
    """Save an RGB preview with polygon outlines."""
    with rasterio.open(tif_path) as src:
        scale = min(1.0, PREVIEW_MAX_SIDE_PX / max(src.width, src.height))
        out_height = max(1, round(src.height * scale))
        out_width = max(1, round(src.width * scale))

        rgb = src.read(
            (1, 2, 3),
            out_shape=(3, out_height, out_width),
            resampling=Resampling.bilinear,
        )
        rgb = _normalise_rgb(np.moveaxis(rgb, 0, -1))
        bounds = src.bounds

    fig_width = 16
    fig_height = max(6, fig_width * out_height / out_width)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    ax.imshow(
        rgb,
        extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
        origin="upper",
        interpolation="nearest",
    )

    if not gdf.empty:
        gdf.boundary.plot(ax=ax, color=line_color, linewidth=0.35)

    ax.set_title(title)
    ax.set_axis_off()
    fig.tight_layout(pad=0)
    fig.savefig(out_png, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def records_to_gdf(records, crs):
    if records:
        return gpd.GeoDataFrame(records, geometry="geometry", crs=crs)

    return gpd.GeoDataFrame(
        columns=[
            "geometry",
            "confidence",
            "class_id",
            "area_m2",
            "window_row",
            "window_col",
            "window_actual_w",
            "window_actual_h",
            "edge_contact_left_px",
            "edge_contact_right_px",
            "edge_contact_top_px",
            "edge_contact_bottom_px",
            "edge_contact_max_px",
            "edge_contact_edge",
            "equivalent_diameter_px",
            "edge_contact_to_diameter",
            "edge_filter_flagged",
            "leftover_fraction",
        ],
        geometry="geometry",
        crs=crs,
    )


def add_metadata(gdf, run_name, map_kind):
    gdf["run_name"] = str(run_name)
    gdf["head_tag"] = "normal"
    gdf["end2end"] = "not_passed"
    gdf["confidence_threshold"] = float(CONFIDENCE)
    gdf["model_iou_setting"] = "nms_free"
    gdf["window_size_px"] = int(WINDOW_SIZE_PX)
    gdf["window_overlap_px"] = int(WINDOW_OVERLAP_PX)
    gdf["window_stride_px"] = int(WINDOW_STRIDE_PX)
    gdf["edge_filter_map_kind"] = str(map_kind)
    gdf["edge_tolerance_px"] = float(EDGE_TOLERANCE_PX)
    gdf["edge_contact_min_px"] = float(EDGE_CONTACT_MIN_PX)
    gdf["edge_contact_to_diameter_min"] = float(
        EDGE_CONTACT_TO_EQ_DIAMETER_RATIO
    )
    gdf["postprocess_scope"] = "global"
    gdf["post_iou_nms"] = float(GLOBAL_IOU_NMS_THR)
    gdf["post_leftover_fraction"] = float(GLOBAL_LEFTOVER_FRACTION)


def predict_benchmark(
    model,
    tif_path,
    final_geojson,
    deleted_geojson,
    final_png,
    deleted_png,
    summary_csv,
    run_name,
    predict_imgsz,
    device,
):
    """
    Keep predictions from all overlapping windows.

    Strong crop-edge artifacts are hard-deleted before global NMS and leftover.
    The deleted raw candidates are exported separately for visual inspection.
    """
    all_records = []
    survivor_records = []
    deleted_records = []

    with rasterio.open(tif_path) as src:
        if src.count < 4:
            raise ValueError(
                f"Expected at least four R/G/B/NIR bands, got {src.count}: {tif_path}"
            )

        row_starts = benchmark_window_starts(
            src.height,
            WINDOW_SIZE_PX,
            WINDOW_OVERLAP_PX,
        )
        col_starts = benchmark_window_starts(
            src.width,
            WINDOW_SIZE_PX,
            WINDOW_OVERLAP_PX,
        )
        total_windows = len(row_starts) * len(col_starts)

        print_section("BENCHMARK PREDICTION")
        print(f"Input TIFF:                {tif_path}")
        print(f"Raster:                    {src.width} x {src.height}")
        print(f"Window / overlap / stride: {WINDOW_SIZE_PX} / {WINDOW_OVERLAP_PX} / {WINDOW_STRIDE_PX} px")
        print("Ownership filtering:       none; retain all window views initially")
        print(f"Confidence:                {CONFIDENCE:.2f}")
        print("Head:                      end2end=False")
        print(f"Model NMS IoU:             {MODEL_NMS_IOU:.2f}")
        print(f"Edge tolerance:            {EDGE_TOLERANCE_PX:.1f} px")
        print(f"Min edge contact:          {EDGE_CONTACT_MIN_PX:.1f} px")
        print(
            "Delete rule:               internal edge contact "
            f">= {EDGE_CONTACT_MIN_PX:.1f} px (no diameter condition)"
        )
        print(f"Total windows:             {total_windows}")

        window_idx = 0

        for row_off in row_starts:
            for col_off in col_starts:
                window_idx += 1
                print(
                    f"[{window_idx}/{total_windows}] "
                    f"row={row_off}, col={col_off}"
                )

                img_rgbi, actual_h, actual_w = read_rgbi_window(
                    src=src,
                    row_off=row_off,
                    col_off=col_off,
                    window_size=WINDOW_SIZE_PX,
                )

                image = make_numpy_image(
                    img_rgbi=img_rgbi,
                    actual_h=actual_h,
                    actual_w=actual_w,
                    window_size=WINDOW_SIZE_PX,
                    channel_strategy="rgbi",
                )

                results = model.predict(
                    source=image,
                    imgsz=predict_imgsz,
                    conf=CONFIDENCE,
                    iou=MODEL_NMS_IOU,
                    task="segment",
                    device=device,
                    end2end=False,
                    retina_masks=RETINA_MASKS,
                    save=False,
                    verbose=False,
                )

                if not results:
                    continue

                window_records = records_from_result(
                    result=results[0],
                    source_mode="numpy",
                    col_off=col_off,
                    row_off=row_off,
                    actual_w=actual_w,
                    actual_h=actual_h,
                    transform=src.transform,
                    conf_used=CONFIDENCE,
                )

                for record in window_records:
                    enriched = dict(record)
                    enriched["window_actual_w"] = int(actual_w)
                    enriched["window_actual_h"] = int(actual_h)

                    metrics = edge_artifact_metrics(
                        record=enriched,
                        transform=src.transform,
                        raster_width=src.width,
                        raster_height=src.height,
                    )
                    enriched.update(metrics)

                    all_records.append(enriched)

                    if enriched["edge_filter_flagged"]:
                        enriched["edge_filter_status"] = "deleted_before_global_postprocess"
                        deleted_records.append(enriched)
                    else:
                        enriched["edge_filter_status"] = "kept_for_global_postprocess"
                        survivor_records.append(enriched)

        source_crs = src.crs

    print_section("EDGE FILTER + GLOBAL POST-PROCESSING")
    print(f"Raw predictions, all views:        {len(all_records)}")
    print(f"Hard-deleted edge candidates:      {len(deleted_records)}")
    print(f"Kept for global post-processing:   {len(survivor_records)}")

    after_nms = global_iou_nms(survivor_records, GLOBAL_IOU_NMS_THR)
    print(f"After global IoU NMS:              {len(after_nms)}")

    final_records = global_leftover(
        after_nms,
        GLOBAL_LEFTOVER_FRACTION,
    )
    print(f"After global leftover filtering:   {len(final_records)}")

    final_gdf = records_to_gdf(final_records, source_crs)
    deleted_gdf = records_to_gdf(deleted_records, source_crs)

    add_metadata(final_gdf, run_name, "final_after_edgefilter_globalpostprocess")
    add_metadata(deleted_gdf, run_name, "deleted_suspicious_internal_edge_masks")

    final_geojson.parent.mkdir(parents=True, exist_ok=True)
    final_gdf.to_file(final_geojson, driver="GeoJSON")
    deleted_gdf.to_file(deleted_geojson, driver="GeoJSON")

    save_preview_png(
        tif_path=tif_path,
        gdf=final_gdf,
        out_png=final_png,
        title=(
            "Final crowns | all views | edge-artifact filter | "
            "global NMS=0.50 | leftover=0.50"
        ),
        line_color="yellow",
    )

    save_preview_png(
        tif_path=tif_path,
        gdf=deleted_gdf,
        out_png=deleted_png,
        title=(
            "Hard-deleted candidates | long straight internal crop-edge contact"
        ),
        line_color="red",
    )

    summary = pd.DataFrame([{
        "run_name": str(run_name),
        "input_tif": str(tif_path),
        "window_size_px": int(WINDOW_SIZE_PX),
        "window_overlap_px": int(WINDOW_OVERLAP_PX),
        "window_stride_px": int(WINDOW_STRIDE_PX),
        "confidence": float(CONFIDENCE),
        "model_nms_iou": float(MODEL_NMS_IOU),
        "raw_all_window_predictions": int(len(all_records)),
        "deleted_suspicious_edge_candidates": int(len(deleted_records)),
        "kept_before_global_postprocess": int(len(survivor_records)),
        "after_global_iou_nms": int(len(after_nms)),
        "final_after_global_leftover": int(len(final_records)),
        "edge_tolerance_px": float(EDGE_TOLERANCE_PX),
        "edge_contact_min_px": float(EDGE_CONTACT_MIN_PX),
        "edge_contact_to_diameter_min": float(
            EDGE_CONTACT_TO_EQ_DIAMETER_RATIO
        ),
        "final_geojson": str(final_geojson),
        "deleted_geojson": str(deleted_geojson),
    }])
    summary.to_csv(summary_csv, index=False)

    print_section("DONE")
    print(f"Final GeoJSON:              {final_geojson}")
    print(f"Deleted-only GeoJSON:       {deleted_geojson}")
    print(f"Final PNG:                  {final_png}")
    print(f"Deleted-only PNG:           {deleted_png}")
    print(f"Summary CSV:                {summary_csv}")



def add_merged_metadata(gdf, run_name, map_kind):
    """Add shared reproducibility metadata to each exported layer."""
    gdf["run_name"] = str(run_name)
    gdf["head_tag"] = "normal"
    gdf["end2end"] = "not_passed"
    gdf["confidence_threshold"] = float(CONFIDENCE)
    gdf["model_iou_setting"] = "nms_free"
    gdf["window_size_px"] = int(WINDOW_SIZE_PX)
    gdf["prediction_overlap_values_px"] = ",".join(
        str(value) for value in OVERLAP_VALUES_PX
    )
    gdf["edge_filter_map_kind"] = str(map_kind)
    gdf["edge_tolerance_px"] = float(EDGE_TOLERANCE_PX)
    gdf["edge_contact_min_px"] = float(EDGE_CONTACT_MIN_PX)
    gdf["postprocess_scope"] = "global"
    gdf["post_iou_nms"] = float(GLOBAL_IOU_NMS_THR)
    gdf["post_leftover_fraction"] = float(GLOBAL_LEFTOVER_FRACTION)


def predict_merged_overlaps(
    model,
    tif_path,
    nms_geojson,
    leftover_geojson,
    deleted_geojson,
    nms_png,
    leftover_png,
    deleted_png,
    summary_csv,
    run_name,
    predict_imgsz,
    device,
):
    """
    Run both overlap grids independently.

    For each grid:
      1. predict every window,
      2. hard-delete only internal-edge-contact masks,
      3. retain every other candidate.

    Only then are survivors from BOTH grids merged and globally post-processed.
    No per-grid global NMS occurs before merging.
    """
    all_records = []
    survivors = []
    deleted_records = []
    per_overlap_rows = []

    with rasterio.open(tif_path) as src:
        if src.count < 4:
            raise ValueError(
                f"Expected at least four R/G/B/NIR bands, got {src.count}: "
                f"{tif_path}"
            )

        print_section("MERGED MULTI-OVERLAP PREDICTION")
        print(f"Input TIFF:         {tif_path}")
        print(f"Raster:             {src.width} x {src.height}")
        print(f"Window size:        {WINDOW_SIZE_PX}px")
        print(f"Overlap grids:      {OVERLAP_VALUES_PX}")
        print(f"Confidence:         {CONFIDENCE:.2f}")
        print("Head:               end2end=False")
        print(f"Model NMS IoU:      {MODEL_NMS_IOU:.2f}")
        print(
            "Edge delete rule:   internal edge contact "
            f">= {EDGE_CONTACT_MIN_PX:.1f}px"
        )
        print("Per-grid NMS:       none")
        print("Merge stage:        before global post-processing")

        for overlap_px in OVERLAP_VALUES_PX:
            stride_px = WINDOW_SIZE_PX - overlap_px

            row_starts = benchmark_window_starts(
                src.height,
                WINDOW_SIZE_PX,
                overlap_px,
            )
            col_starts = benchmark_window_starts(
                src.width,
                WINDOW_SIZE_PX,
                overlap_px,
            )

            total_windows = len(row_starts) * len(col_starts)
            raw_count = 0
            deleted_count = 0
            survivor_count = 0

            print_section(f"OVERLAP {overlap_px}px")
            print(f"Stride:             {stride_px}px")
            print(f"Windows:            {total_windows}")

            window_idx = 0

            for row_off in row_starts:
                for col_off in col_starts:
                    window_idx += 1

                    print(
                        f"[ov={overlap_px}] [{window_idx}/{total_windows}] "
                        f"row={row_off}, col={col_off}"
                    )

                    img_rgbi, actual_h, actual_w = read_rgbi_window(
                        src=src,
                        row_off=row_off,
                        col_off=col_off,
                        window_size=WINDOW_SIZE_PX,
                    )

                    image = make_numpy_image(
                        img_rgbi=img_rgbi,
                        actual_h=actual_h,
                        actual_w=actual_w,
                        window_size=WINDOW_SIZE_PX,
                        channel_strategy="rgbi",
                    )

                    results = model.predict(
                        source=image,
                        imgsz=predict_imgsz,
                        conf=CONFIDENCE,
                        task="segment",
                        device=device,
                        retina_masks=RETINA_MASKS,
                        max_det=MAX_DET,
                        save=False,
                        verbose=False,
                    )

                    if not results:
                        continue

                    window_records = records_from_result(
                        result=results[0],
                        source_mode="numpy",
                        col_off=col_off,
                        row_off=row_off,
                        actual_w=actual_w,
                        actual_h=actual_h,
                        transform=src.transform,
                        conf_used=CONFIDENCE,
                    )

                    for record in window_records:
                        enriched = dict(record)
                        enriched["prediction_overlap_px"] = int(overlap_px)
                        enriched["prediction_stride_px"] = int(stride_px)
                        enriched["window_actual_w"] = int(actual_w)
                        enriched["window_actual_h"] = int(actual_h)

                        metrics = edge_artifact_metrics(
                            record=enriched,
                            transform=src.transform,
                            raster_width=src.width,
                            raster_height=src.height,
                        )
                        enriched.update(metrics)

                        all_records.append(enriched)
                        raw_count += 1

                        if enriched["edge_filter_flagged"]:
                            enriched["edge_filter_status"] = (
                                "deleted_before_merged_global_postprocess"
                            )
                            deleted_records.append(enriched)
                            deleted_count += 1
                        else:
                            enriched["edge_filter_status"] = (
                                "kept_for_merged_global_postprocess"
                            )
                            survivors.append(enriched)
                            survivor_count += 1

            per_overlap_rows.append({
                "row_type": "per_overlap_after_edge_filter",
                "prediction_overlap_px": int(overlap_px),
                "prediction_stride_px": int(stride_px),
                "windows": int(total_windows),
                "raw_predictions": int(raw_count),
                "deleted_internal_edge_candidates": int(deleted_count),
                "survivors_before_merged_global_postprocess": int(survivor_count),
            })

        source_crs = src.crs

    print_section("MERGED GLOBAL POST-PROCESSING")
    print(f"Raw predictions, both grids:       {len(all_records)}")
    print(f"Deleted internal-edge candidates:  {len(deleted_records)}")
    print(f"Merged survivors before NMS:       {len(survivors)}")

    after_nms = global_iou_nms(survivors, GLOBAL_IOU_NMS_THR)
    print(f"After merged global IoU NMS:       {len(after_nms)}")

    after_leftover = global_leftover(
        after_nms,
        GLOBAL_LEFTOVER_FRACTION,
    )
    print(f"After merged global leftover:      {len(after_leftover)}")

    nms_gdf = records_to_gdf(after_nms, source_crs)
    leftover_gdf = records_to_gdf(after_leftover, source_crs)
    deleted_gdf = records_to_gdf(deleted_records, source_crs)

    add_merged_metadata(
        nms_gdf,
        run_name,
        "merged_overlaps_global_nms_only",
    )
    add_merged_metadata(
        leftover_gdf,
        run_name,
        "merged_overlaps_global_nms_then_leftover",
    )
    add_merged_metadata(
        deleted_gdf,
        run_name,
        "deleted_internal_edge_candidates_before_merge",
    )

    nms_geojson.parent.mkdir(parents=True, exist_ok=True)

    nms_gdf.to_file(nms_geojson, driver="GeoJSON")
    leftover_gdf.to_file(leftover_geojson, driver="GeoJSON")
    deleted_gdf.to_file(deleted_geojson, driver="GeoJSON")

    save_preview_png(
        tif_path=tif_path,
        gdf=nms_gdf,
        out_png=nms_png,
        title=(
            "Merged overlap 50 + 250 | edge filter | "
            "global NMS only"
        ),
        line_color="yellow",
    )

    save_preview_png(
        tif_path=tif_path,
        gdf=leftover_gdf,
        out_png=leftover_png,
        title=(
            "Merged overlap 50 + 250 | edge filter | "
            "global NMS + leftover"
        ),
        line_color="cyan",
    )

    save_preview_png(
        tif_path=tif_path,
        gdf=deleted_gdf,
        out_png=deleted_png,
        title=(
            "Deleted internal-edge candidates | "
            "merged overlap 50 + 250"
        ),
        line_color="red",
    )

    summary_rows = list(per_overlap_rows)
    summary_rows.extend([
        {
            "row_type": "merged_total",
            "prediction_overlap_px": "50,250",
            "prediction_stride_px": "450,250",
            "windows": sum(row["windows"] for row in per_overlap_rows),
            "raw_predictions": int(len(all_records)),
            "deleted_internal_edge_candidates": int(len(deleted_records)),
            "survivors_before_merged_global_postprocess": int(len(survivors)),
            "after_merged_global_nms": int(len(after_nms)),
            "after_merged_global_leftover": int(len(after_leftover)),
        }
    ])

    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)

    print_section("DONE")
    print(f"NMS-only GeoJSON:           {nms_geojson}")
    print(f"NMS+leftover GeoJSON:       {leftover_geojson}")
    print(f"Deleted-only GeoJSON:       {deleted_geojson}")
    print(f"NMS-only PNG:               {nms_png}")
    print(f"NMS+leftover PNG:           {leftover_png}")
    print(f"Deleted-only PNG:           {deleted_png}")
    print(f"Summary CSV:                {summary_csv}")


# =============================================================================
# Two-phase fixed-distance ensemble
# =============================================================================

# Both phases use identical 1000 px model windows and 500 px overlap / stride.
# Phase B shifts every crop border by exactly 125 px compared with phase A.
PHASE_WINDOW_SIZE_PX = 1000
PHASE_STRIDE_PX = 500
PHASE_OVERLAP_PX = PHASE_WINDOW_SIZE_PX - PHASE_STRIDE_PX

GRID_PHASES = (
    {
        "name": "phase0",
        "row_offset_px": 0,
        "col_offset_px": 0,
    },
    {
        "name": "phase250",
        "row_offset_px": 250,
        "col_offset_px": 250,
    },
)


def phase_window_starts(length, offset_px):
    """
    Return starts for one phase.

    phase0:   0, 500, 1000, 1500, ...
    phase250: 250, 750, 1250, 1750, ...

    The two sets of crop boundaries are therefore 250 px apart.
    """
    if offset_px < 0:
        raise ValueError(f"offset_px must be >= 0, got {offset_px}")

    if offset_px >= length:
        return []

    return list(range(int(offset_px), int(length), PHASE_STRIDE_PX))


def add_phase_metadata(gdf, run_name, map_kind, phase_name=None):
    """Attach reproducibility fields to an exported layer."""
    gdf["run_name"] = str(run_name)
    gdf["head_tag"] = "normal"
    gdf["end2end"] = "not_passed"
    gdf["confidence_threshold"] = float(CONFIDENCE)
    gdf["model_iou_setting"] = "nms_free"

    gdf["window_size_px"] = int(PHASE_WINDOW_SIZE_PX)
    gdf["window_overlap_px"] = int(PHASE_OVERLAP_PX)
    gdf["window_stride_px"] = int(PHASE_STRIDE_PX)
    gdf["phase_offsets_px"] = "phase0=0,phase250=250"

    gdf["edge_filter_map_kind"] = str(map_kind)
    gdf["edge_tolerance_px"] = float(EDGE_TOLERANCE_PX)
    gdf["edge_contact_min_px"] = float(EDGE_CONTACT_MIN_PX)

    gdf["postprocess_scope"] = "global"
    gdf["post_iou_nms"] = float(GLOBAL_IOU_NMS_THR)
    gdf["post_leftover_fraction"] = float(GLOBAL_LEFTOVER_FRACTION)

    if phase_name is not None:
        gdf["export_phase"] = str(phase_name)


def predict_phase_ensemble(
    model,
    tif_path,
    final_geojson,
    deleted_phase0_geojson,
    deleted_phase250_geojson,
    deleted_merged_geojson,
    final_png,
    summary_csv,
    run_name,
    predict_imgsz,
    device,
):
    """
    Run two shifted 250 px-overlap grids.

    Each phase:
      1. predicts every 500 px window;
      2. deletes candidates with >= 8 px boundary contact on an internal edge;
      3. keeps every other candidate.

    Both survivor sets are then merged before ONE global NMS and leftover pass.
    """
    all_records = []
    survivors = []
    deleted_by_phase = {phase["name"]: [] for phase in GRID_PHASES}
    phase_summary = []

    with rasterio.open(tif_path) as src:
        if src.count < 4:
            raise ValueError(
                f"Expected at least 4 R/G/B/NIR bands, got {src.count}: {tif_path}"
            )

        print_section("TWO-PHASE PREDICTION")
        print(f"Input TIFF:               {tif_path}")
        print(f"Raster:                   {src.width} x {src.height}")
        print(f"Window size:              {PHASE_WINDOW_SIZE_PX}px")
        print(f"Stride / overlap:         {PHASE_STRIDE_PX}px / {PHASE_OVERLAP_PX}px")
        print("Grid phases:              phase0=(0,0), phase250=(250,250)")
        print("Boundary-line spacing:    250px across both phases")
        print(f"Confidence:               {CONFIDENCE:.2f}")
        print(f"YOLO predict imgsz:       {predict_imgsz}")
        print(f"max_det per window:        {MAX_DET}")
        print("Head:                     normal (end2end not passed)")
        print("Model NMS IoU:            not passed (NMS-free)")
        print(
            "Edge delete rule:         internal edge contact "
            f">= {EDGE_CONTACT_MIN_PX:.1f}px"
        )
        print("Per-phase global NMS:     none")
        print("Merged global NMS:        yes")

        for phase in GRID_PHASES:
            phase_name = phase["name"]
            row_offset = int(phase["row_offset_px"])
            col_offset = int(phase["col_offset_px"])

            row_starts = phase_window_starts(src.height, row_offset)
            col_starts = phase_window_starts(src.width, col_offset)

            total_windows = len(row_starts) * len(col_starts)
            raw_count = 0
            deleted_count = 0
            survivor_count = 0

            print_section(
                f"{phase_name.upper()} "
                f"(row offset={row_offset}px, col offset={col_offset}px)"
            )
            print(f"Windows:                  {total_windows}")

            window_idx = 0

            for row_off in row_starts:
                for col_off in col_starts:
                    window_idx += 1

                    print(
                        f"[{phase_name}] [{window_idx}/{total_windows}] "
                        f"row={row_off}, col={col_off}"
                    )

                    img_rgbi, actual_h, actual_w = read_rgbi_window(
                        src=src,
                        row_off=row_off,
                        col_off=col_off,
                        window_size=PHASE_WINDOW_SIZE_PX,
                    )

                    image = make_numpy_image(
                        img_rgbi=img_rgbi,
                        actual_h=actual_h,
                        actual_w=actual_w,
                        window_size=PHASE_WINDOW_SIZE_PX,
                        channel_strategy="rgbi",
                    )

                    results = model.predict(
                        source=image,
                        imgsz=predict_imgsz,
                        conf=CONFIDENCE,
                        task="segment",
                        device=device,
                        retina_masks=RETINA_MASKS,
                        max_det=MAX_DET,
                        save=False,
                        verbose=False,
                    )

                    if not results:
                        continue

                    window_records = records_from_result(
                        result=results[0],
                        source_mode="numpy",
                        col_off=col_off,
                        row_off=row_off,
                        actual_w=actual_w,
                        actual_h=actual_h,
                        transform=src.transform,
                        conf_used=CONFIDENCE,
                    )

                    for record in window_records:
                        enriched = dict(record)
                        enriched["prediction_grid_phase"] = phase_name
                        enriched["grid_row_offset_px"] = row_offset
                        enriched["grid_col_offset_px"] = col_offset
                        enriched["prediction_overlap_px"] = PHASE_OVERLAP_PX
                        enriched["prediction_stride_px"] = PHASE_STRIDE_PX
                        enriched["window_actual_w"] = int(actual_w)
                        enriched["window_actual_h"] = int(actual_h)

                        metrics = edge_artifact_metrics(
                            record=enriched,
                            transform=src.transform,
                            raster_width=src.width,
                            raster_height=src.height,
                        )
                        enriched.update(metrics)

                        all_records.append(enriched)
                        raw_count += 1

                        if enriched["edge_filter_flagged"]:
                            enriched["edge_filter_status"] = (
                                "deleted_before_merged_global_postprocess"
                            )
                            deleted_by_phase[phase_name].append(enriched)
                            deleted_count += 1
                        else:
                            enriched["edge_filter_status"] = (
                                "kept_for_merged_global_postprocess"
                            )
                            survivors.append(enriched)
                            survivor_count += 1

            phase_summary.append({
                "row_type": "phase_after_edge_filter",
                "phase": phase_name,
                "row_offset_px": row_offset,
                "col_offset_px": col_offset,
                "window_size_px": PHASE_WINDOW_SIZE_PX,
                "window_stride_px": PHASE_STRIDE_PX,
                "window_overlap_px": PHASE_OVERLAP_PX,
                "windows": total_windows,
                "raw_predictions": raw_count,
                "deleted_internal_edge_candidates": deleted_count,
                "survivors_before_global_postprocess": survivor_count,
            })

        source_crs = src.crs

    deleted_merged_records = [
        record
        for phase in GRID_PHASES
        for record in deleted_by_phase[phase["name"]]
    ]

    print_section("MERGED GLOBAL POST-PROCESSING")
    print(f"Raw predictions, both phases:      {len(all_records)}")
    print(f"Deleted edge candidates:           {len(deleted_merged_records)}")
    print(f"Merged survivors before NMS:       {len(survivors)}")

    after_nms = global_iou_nms(survivors, GLOBAL_IOU_NMS_THR)
    print(f"After global IoU NMS:              {len(after_nms)}")

    final_records = global_leftover(
        after_nms,
        GLOBAL_LEFTOVER_FRACTION,
    )
    print(f"After global leftover filtering:   {len(final_records)}")

    final_gdf = records_to_gdf(final_records, source_crs)
    deleted_phase0_gdf = records_to_gdf(
        deleted_by_phase["phase0"],
        source_crs,
    )
    deleted_phase250_gdf = records_to_gdf(
        deleted_by_phase["phase250"],
        source_crs,
    )
    deleted_merged_gdf = records_to_gdf(
        deleted_merged_records,
        source_crs,
    )

    add_phase_metadata(
        final_gdf,
        run_name,
        "final_merged_phases_global_nms_then_leftover",
    )
    add_phase_metadata(
        deleted_phase0_gdf,
        run_name,
        "deleted_internal_edge_candidates",
        phase_name="phase0",
    )
    add_phase_metadata(
        deleted_phase250_gdf,
        run_name,
        "deleted_internal_edge_candidates",
        phase_name="phase250",
    )
    add_phase_metadata(
        deleted_merged_gdf,
        run_name,
        "deleted_internal_edge_candidates_merged",
    )

    final_geojson.parent.mkdir(parents=True, exist_ok=True)

    final_gdf.to_file(final_geojson, driver="GeoJSON")
    deleted_phase0_gdf.to_file(deleted_phase0_geojson, driver="GeoJSON")
    deleted_phase250_gdf.to_file(deleted_phase250_geojson, driver="GeoJSON")
    deleted_merged_gdf.to_file(deleted_merged_geojson, driver="GeoJSON")

    save_preview_png(
        tif_path=tif_path,
        gdf=final_gdf,
        out_png=final_png,
        title=(
            "Final crowns | phase 0 + phase 250 | "
            "edge filter | global NMS + leftover"
        ),
        line_color="yellow",
    )

    summary_rows = list(phase_summary)
    summary_rows.append({
        "row_type": "merged_total",
        "phase": "phase0+phase250",
        "row_offset_px": "0,250",
        "col_offset_px": "0,250",
        "window_size_px": PHASE_WINDOW_SIZE_PX,
        "window_stride_px": PHASE_STRIDE_PX,
        "window_overlap_px": PHASE_OVERLAP_PX,
        "windows": sum(row["windows"] for row in phase_summary),
        "raw_predictions": len(all_records),
        "deleted_internal_edge_candidates": len(deleted_merged_records),
        "survivors_before_global_postprocess": len(survivors),
        "after_global_iou_nms": len(after_nms),
        "final_after_global_leftover": len(final_records),
    })

    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)

    print_section("DONE")
    print(f"Final GeoJSON:              {final_geojson}")
    print(f"Final PNG:                  {final_png}")
    print(f"Deleted phase0 GeoJSON:     {deleted_phase0_geojson}")
    print(f"Deleted phase250 GeoJSON:   {deleted_phase250_geojson}")
    print(f"Deleted merged GeoJSON:     {deleted_merged_geojson}")
    print(f"Summary CSV:                {summary_csv}")



# =============================================================================
# Batch runner: all matching training configurations
# =============================================================================

TRAINING_CONFIG_DIR = PROJECT_ROOT / "configs" / "training"
TRAINING_CONFIG_PREFIX = (
    "final_clean_yolo26x_1024_16_rgbi4_70trn_tunedcssult2"
)


def build_output_paths(run_name, tif_path, runs_dir):
    """Build the usual per-run outputs with short filesystem-safe names."""
    out_dir = runs_dir / run_name / "final_prediction_leipzig_normal"

    token = (
        f"{tif_path.stem}"
        "__normal_c005_nmsfree"
        "__w1000_s500"
        "__phase0-250"
        "__edgeC15"
        "__nms05_left05"
    )

    return {
        "final_geojson": out_dir / f"{token}__final.geojson",
        "final_png": out_dir / f"{token}__final.png",
        "deleted_phase0_geojson": out_dir / f"{token}__deleted_phase0.geojson",
        "deleted_phase250_geojson": out_dir / f"{token}__deleted_phase250.geojson",
        "deleted_merged_geojson": out_dir / f"{token}__deleted_merged.geojson",
        "summary_csv": out_dir / f"{token}__summary.csv",
    }


def run_one_training_config(config_path):
    """Predict all three Leipzig source tiles with one trained model."""
    config = load_config(str(config_path))
    paths = get_project_paths(config)

    training_cfg = config["training"]
    inference_cfg = config.get("inference", {})
    dataset_cfg = config["dataset"]

    channel_strategy = dataset_cfg.get("image", {}).get(
        "recipe",
        dataset_cfg.get("channels"),
    )

    run_name = str(training_cfg["run_name"])
    model_path = paths["runs_dir"] / run_name / "weights" / "best.pt"
    tile_dir = PROJECT_ROOT / LEIPZIG_PREDICTION_TILES_RELATIVE

    configured_tif_paths = [
        tile_dir / f"{tile_stem}.tif"
        for tile_stem in LEIPZIG_PREDICTION_TILE_STEMS
    ]

    def make_row(tif_path, status=None, error=None, final_geojson=None):
        return {
            "config_file": str(config_path),
            "config_name": config_path.name,
            "run_name": run_name,
            "model_path": str(model_path),
            "tile_stem": tif_path.stem,
            "input_tif": str(tif_path),
            "status": status,
            "final_geojson": final_geojson,
            "error": error,
        }

    if channel_strategy != "rgbi":
        message = f"recipe={channel_strategy!r}"
        print(f"SKIP {config_path.name}: expected RGBI, got {channel_strategy!r}")
        return [
            make_row(path, status="skipped_non_rgbi", error=message)
            for path in configured_tif_paths
        ]

    if not model_path.is_file():
        message = str(model_path)
        print(f"SKIP {config_path.name}: missing model {model_path}")
        return [
            make_row(path, status="skipped_missing_best_pt", error=message)
            for path in configured_tif_paths
        ]

    tif_paths = [
        ensure_leipzig_prediction_tif(tile_dir, tile_stem)
        for tile_stem in LEIPZIG_PREDICTION_TILE_STEMS
    ]

    device = inference_cfg.get(
        "device",
        training_cfg.get("device", "cpu"),
    )

    print_section(f"BATCH RUN: {run_name}")
    print(f"Training config:           {config_path}")
    print(f"Model:                     {model_path}")
    print(f"Device:                    {device}")
    print(f"YOLO predict imgsz:        {PREDICT_IMGSZ}")
    print(f"max_det per window:        {MAX_DET}")
    print("Prediction tiles:")
    for tif_path in tif_paths:
        print(f"  - {tif_path}")

    try:
        model = YOLO(model_path)
    except Exception as exc:
        import traceback
        traceback.print_exc()

        return [
            make_row(path, status="failed_model_load", error=repr(exc))
            for path in tif_paths
        ]

    rows = []

    try:
        for tile_index, tif_path in enumerate(tif_paths, start=1):
            outputs = build_output_paths(
                run_name=run_name,
                tif_path=tif_path,
                runs_dir=paths["runs_dir"],
            )

            print_section(
                f"LEIPZIG TILE {tile_index}/{len(tif_paths)}: {tif_path.stem}"
            )

            row = make_row(tif_path)

            try:
                predict_phase_ensemble(
                    model=model,
                    tif_path=tif_path,
                    final_geojson=outputs["final_geojson"],
                    deleted_phase0_geojson=outputs["deleted_phase0_geojson"],
                    deleted_phase250_geojson=outputs["deleted_phase250_geojson"],
                    deleted_merged_geojson=outputs["deleted_merged_geojson"],
                    final_png=outputs["final_png"],
                    summary_csv=outputs["summary_csv"],
                    run_name=run_name,
                    predict_imgsz=PREDICT_IMGSZ,
                    device=device,
                )

                row["status"] = "completed"
                row["final_geojson"] = str(outputs["final_geojson"])

            except Exception as exc:
                import traceback
                traceback.print_exc()

                row["status"] = "failed"
                row["error"] = repr(exc)

            rows.append(row)

    finally:
        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return rows


def main():
    config_paths = sorted(
        TRAINING_CONFIG_DIR.glob(f"{TRAINING_CONFIG_PREFIX}*.yaml")
    )

    if not config_paths:
        raise FileNotFoundError(
            "No matching training YAMLs found in:\n"
            f"  {TRAINING_CONFIG_DIR}\n"
            "Pattern:\n"
            f"  {TRAINING_CONFIG_PREFIX}*.yaml"
        )

    tile_dir = PROJECT_ROOT / LEIPZIG_PREDICTION_TILES_RELATIVE

    print_section("BATCH CONFIGURATION")
    print(f"Config directory:          {TRAINING_CONFIG_DIR}")
    print(f"Config pattern:            {TRAINING_CONFIG_PREFIX}*.yaml")
    print(f"Matching configs:          {len(config_paths)}")
    print(f"Leipzig tile directory:    {tile_dir}")
    print("Configured Leipzig tiles:")

    for tile_stem in LEIPZIG_PREDICTION_TILE_STEMS:
        print(f"  - {tile_stem}.tif")

    print(f"Fixed prediction imgsz:    {PREDICT_IMGSZ}")
    print(f"Fixed max_det:             {MAX_DET}")
    print("")

    for index, config_path in enumerate(config_paths, start=1):
        print(f"[{index}/{len(config_paths)}] {config_path.name}")

    batch_rows = []
    seen_run_names = set()

    for index, config_path in enumerate(config_paths, start=1):
        print_section(f"BATCH ITEM {index}/{len(config_paths)}")

        try:
            preview_config = load_config(str(config_path))
            preview_run_name = str(preview_config["training"]["run_name"])

            if preview_run_name in seen_run_names:
                for tile_stem in LEIPZIG_PREDICTION_TILE_STEMS:
                    tif_path = tile_dir / f"{tile_stem}.tif"

                    batch_rows.append({
                        "config_file": str(config_path),
                        "config_name": config_path.name,
                        "run_name": preview_run_name,
                        "model_path": None,
                        "tile_stem": tile_stem,
                        "input_tif": str(tif_path),
                        "status": "skipped_duplicate_run_name",
                        "final_geojson": None,
                        "error": "Another matching config already used this run_name.",
                    })

                print(
                    f"SKIP {config_path.name}: duplicate run_name "
                    f"{preview_run_name!r}"
                )

            else:
                seen_run_names.add(preview_run_name)
                batch_rows.extend(run_one_training_config(config_path))

        except Exception as exc:
            import traceback
            traceback.print_exc()

            batch_rows.append({
                "config_file": str(config_path),
                "config_name": config_path.name,
                "run_name": None,
                "model_path": None,
                "tile_stem": None,
                "input_tif": None,
                "status": "failed",
                "final_geojson": None,
                "error": repr(exc),
            })

    batch_df = pd.DataFrame(batch_rows)

    batch_dir = PROJECT_ROOT / "runs" / "batch_prediction_summaries"
    batch_dir.mkdir(parents=True, exist_ok=True)

    batch_summary_csv = batch_dir / (
        "leipzig_3tiles"
        "__normal_c005_nmsfree_w1000_i2048_phase0-250_edgeC15"
        "__batch_summary.csv"
    )

    batch_df.to_csv(batch_summary_csv, index=False)

    print_section("BATCH DONE")
    print(batch_df.to_string(index=False))
    print()
    print(f"Batch summary CSV: {batch_summary_csv}")


if __name__ == "__main__":
    main()
