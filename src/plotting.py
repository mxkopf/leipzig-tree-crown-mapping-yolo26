# =============================================================================
# Plotting helpers for qualitative YOLO validation
# =============================================================================
#
# Creates visual comparison plots:
#
#   green solid outlines = hand-drawn ground-truth polygons
#   blue dashed outlines = YOLO predicted masks
#
# Output folder:
#
#   runs/<run_name>/qualitative_<split>/
#
# Example:
#
#   runs/yolo_first_try/qualitative_val/
#
# =============================================================================

from pathlib import Path
import random
import shutil

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image
import tifffile

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon

import torch
import torch.nn.functional as F


# =============================================================================
# DATASET IMAGE NAME HELPERS
# =============================================================================

def parse_dataset_image_name(image_path):
    """
    Parse dataset PNG name created during preprocessing.

    Example:
        Auwald__2023_dop20rgbi_leipzig_10_06_01_07.png

    Returns:
        area, tile_stem
    """
    stem = image_path.stem

    if "__" not in stem:
        raise ValueError(f"Could not parse area and tile name from: {image_path.name}")

    area, tile_stem = stem.split("__", 1)

    return area, tile_stem


def find_original_paths_from_dataset_image(image_path, data_source_dir):
    """
    Given a PNG inside data/yolo_dataset_all/images/train or val,
    find the original GeoTIFF and GeoJSON label file.
    """
    from src.dataset import find_matching_geojson

    area, tile_stem = parse_dataset_image_name(image_path)

    area_dir = Path(data_source_dir) / area
    tiles_dir = area_dir / "tiles"
    labels_dir = area_dir / "labels"

    tif_candidates = [
        tiles_dir / f"{tile_stem}.tif",
        tiles_dir / f"{tile_stem}.tiff",
    ]

    tif_path = None
    for candidate in tif_candidates:
        if candidate.exists():
            tif_path = candidate
            break

    if tif_path is None:
        raise FileNotFoundError(f"Could not find original GeoTIFF for {image_path.name}")

    geojson_path = find_matching_geojson(tif_path, labels_dir)

    if geojson_path is None:
        raise FileNotFoundError(f"Could not find GeoJSON label for {image_path.name}")

    return area, tif_path, geojson_path


# =============================================================================
# GEOMETRY CONVERSION
# =============================================================================

def geojson_polygons_to_pixel_coords(geojson_path, tif_path):
    """
    Convert hand-drawn GeoJSON polygons to pixel coordinates of the matching raster.
    """
    gdf = gpd.read_file(geojson_path)

    with rasterio.open(tif_path) as src:
        transform = src.transform
        raster_crs = src.crs
        width = src.width
        height = src.height

    if gdf.crs is None:
        raise ValueError(f"GeoJSON has no CRS: {geojson_path}")

    if gdf.crs != raster_crs:
        gdf = gdf.to_crs(raster_crs)

    polygons_px = []

    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue

        if not geom.is_valid:
            geom = geom.buffer(0)

        if geom.is_empty:
            continue

        if geom.geom_type == "Polygon":
            geoms = [geom]
        elif geom.geom_type == "MultiPolygon":
            geoms = list(geom.geoms)
        else:
            continue

        for poly in geoms:
            coords_px = []

            for x_map, y_map in list(poly.exterior.coords):
                row, col = rasterio.transform.rowcol(transform, x_map, y_map)

                col = min(max(col, 0), width)
                row = min(max(row, 0), height)

                coords_px.append([col, row])

            coords_px = np.array(coords_px)

            if coords_px.shape[0] >= 3:
                polygons_px.append(coords_px)

    return polygons_px


def yolo_prediction_masks_to_pixel_coords(result):
    """
    Extract YOLO predicted segmentation masks as polygons in pixel coordinates.
    """
    pred_polygons = []

    if result.masks is None:
        return pred_polygons

    for polygon in result.masks.xy:
        coords = np.array(polygon)

        if coords.shape[0] >= 3:
            pred_polygons.append(coords)

    return pred_polygons


def predict_image_path_tensor_safe(model, image_path, imgsz, conf, device):
    """
    Predict one prepared YOLO dataset image using tensor input.

    This avoids model.predict(source=str(image_path)), which can be unsafe for
    multichannel TIFFs. The returned polygons are scaled back to the original
    dataset image pixel coordinates.
    """
    arr = load_dataset_image_array(image_path)

    if arr.ndim == 2:
        arr = arr[:, :, None]

    if arr.ndim != 3:
        raise ValueError(f"Expected H,W,C image array, got {arr.shape}: {image_path}")

    h, w, c = arr.shape

    arr = arr.astype(np.float32)

    # Prepared dataset images are uint8-like. Convert to 0..1 like script 04.
    if arr.max() > 1.5:
        arr = arr / 255.0

    arr = np.clip(arr, 0.0, 1.0)

    # H,W,C -> 1,C,H,W
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()

    # Match training/validation/prediction geometry: 500x500 -> imgsz x imgsz.
    tensor = F.interpolate(
        tensor,
        size=(int(imgsz), int(imgsz)),
        mode="bilinear",
        align_corners=False,
    ).contiguous()

    scale_x_back = w / float(imgsz)
    scale_y_back = h / float(imgsz)

    results = model.predict(
        source=tensor,
        imgsz=imgsz,
        conf=float(conf),
        task="segment",
        device=device,
        verbose=False,
    )

    if not results:
        return []

    result = results[0]

    if result.masks is None:
        return []

    pred_polygons = []

    for polygon in result.masks.xy:
        coords = np.asarray(polygon)

        if coords.shape[0] < 3:
            continue

        coords_back = coords.copy()
        coords_back[:, 0] *= scale_x_back
        coords_back[:, 1] *= scale_y_back

        pred_polygons.append(coords_back)

    return pred_polygons



# =============================================================================
# IMAGE LOADING / DISPLAY HELPERS
# =============================================================================

def list_dataset_images(images_dir):
    """
    Return supported YOLO dataset image paths.

    Supports:
        .png, .jpg, .jpeg, .tif, .tiff
    """
    images_dir = Path(images_dir)

    image_paths = []
    for pattern in ["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"]:
        image_paths.extend(images_dir.glob(pattern))

    return sorted(image_paths)


def load_dataset_image_array(image_path):
    """
    Load dataset image as numpy array.

    Handles:
        PNG/JPG: usually H x W x 3
        TIFF: can be H x W x C or C x H x W
    """
    image_path = Path(image_path)
    suffix = image_path.suffix.lower()

    if suffix in [".tif", ".tiff"]:
        arr = tifffile.imread(image_path)

        # Convert C x H x W to H x W x C if needed.
        if arr.ndim == 3 and arr.shape[0] in [3, 4, 5] and arr.shape[-1] not in [3, 4, 5]:
            arr = np.moveaxis(arr, 0, -1)

        if arr.ndim == 2:
            arr = arr[:, :, None]

        return arr

    image = Image.open(image_path)
    return np.array(image)


def normalize_to_uint8(arr):
    """
    Convert image array to uint8 for plotting.
    """
    arr = np.asarray(arr)

    if arr.dtype == np.uint8:
        return arr

    arr = arr.astype(np.float32)

    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros(arr.shape, dtype=np.uint8)

    vmin = np.nanmin(arr)
    vmax = np.nanmax(arr)

    if vmax <= vmin:
        return np.zeros(arr.shape, dtype=np.uint8)

    arr = (arr - vmin) / (vmax - vmin)
    arr = np.clip(arr, 0.0, 1.0)

    return (arr * 255.0).astype(np.uint8)


def make_display_rgb(image_path):
    """
    Convert any dataset image to a 3-channel RGB-like visualization.

    The actual model prediction still uses the original image_path.
    This function is only for matplotlib display.

    Channel assumptions after script 01 recipes:
        rgb:        [Red, Green, Blue]
        cir:        [NIR, Red, Green]
        rgbi:       [Red, Green, Blue, NIR]
        rgb_ndvi:   [Red, Green, Blue, NDVI]
        cir_ndvi:   [NIR, Red, Green, NDVI]
        rgbi_ndvi:  [Red, Green, Blue, NIR, NDVI]

    Since the plotter only receives the image file, not the recipe, we use
    a safe generic display rule:
        - 3-channel images: show channels 0,1,2
        - 4/5-channel images: show channels 0,1,2
    This displays RGB correctly for rgbi/rgb_ndvi/rgbi_ndvi.
    It displays false-colour correctly for cir/cir_ndvi because their first
    three channels are already [NIR, Red, Green].
    """
    arr = load_dataset_image_array(image_path)

    if arr.ndim == 2:
        rgb = np.stack([arr, arr, arr], axis=-1)

    elif arr.ndim == 3:
        if arr.shape[2] == 1:
            rgb = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] >= 3:
            rgb = arr[:, :, :3]
        else:
            raise ValueError(f"Unsupported image shape for display: {arr.shape}")

    else:
        raise ValueError(f"Unsupported image shape for display: {arr.shape}")

    return normalize_to_uint8(rgb)


def save_display_original(image_path, out_path):
    """
    Save a displayable 3-channel PNG copy of the original dataset image.
    Useful for multichannel TIFFs.
    """
    image_arr = make_display_rgb(image_path)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    Image.fromarray(image_arr).save(out_path)

# =============================================================================
# PLOTTING
# =============================================================================

def plot_ground_truth_vs_prediction(
    image_path,
    gt_polygons,
    pred_polygons,
    out_path,
    conf_threshold,
    iou_threshold,
):
    """
    Plot one image with ground-truth polygons and predicted masks.
    """
    image_arr = make_display_rgb(image_path)
    split_name = Path(image_path).parent.name

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(image_arr)

    # Ground truth: green solid polygons
    for coords in gt_polygons:
        patch = MplPolygon(
            coords,
            closed=True,
            fill=False,
            linewidth=1.2,
            edgecolor="lime",
        )
        ax.add_patch(patch)

    # Prediction: blue dashed polygons
    for coords in pred_polygons:
        patch = MplPolygon(
            coords,
            closed=True,
            fill=False,
            linewidth=1.2,
            linestyle="--",
            edgecolor="blue",
        )
        ax.add_patch(patch)

    ax.set_title(
        f"{image_path.name}\n"
        f"split={split_name} | green = ground truth | blue dashed = prediction\n"
        f"conf={conf_threshold}, NMS IoU={iou_threshold} | "
        f"GT={len(gt_polygons)}, pred={len(pred_polygons)}"
    )
    ax.axis("off")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# QUALITATIVE VALIDATION
# =============================================================================

def create_qualitative_validation_plots(
    model,
    out_dir,
    data_source_dir,
    run_dir,
    split,
    imgsz,
    device,
    conf_threshold,
    iou_threshold,
    sample_count=10,
    seed=42,
):
    """
    Create qualitative validation plots for random images from a split
    using one confidence threshold.

    Output:
        runs/<run_name>/qualitative_<split>/
    """
    images_dir = Path(out_dir) / "images" / split
    image_paths = list_dataset_images(images_dir)

    if len(image_paths) == 0:
        print(f"No images found for qualitative plotting: {images_dir}")
        return []

    random.seed(seed)
    selected_paths = random.sample(image_paths, min(sample_count, len(image_paths)))

    qualitative_dir = Path(run_dir) / f"qualitative_{split}"

    saved_paths = []

    print(f"\nCreating qualitative plots for {len(selected_paths)} {split} images")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"Output directory: {qualitative_dir}")

    for image_path in selected_paths:
        area, tif_path, geojson_path = find_original_paths_from_dataset_image(
            image_path=image_path,
            data_source_dir=data_source_dir,
        )

        gt_polygons = geojson_polygons_to_pixel_coords(
            geojson_path=geojson_path,
            tif_path=tif_path,
        )

        pred_polygons = predict_image_path_tensor_safe(
            model=model,
            image_path=image_path,
            imgsz=imgsz,
            conf=conf_threshold,
            device=device,
        )

        out_path = qualitative_dir / f"{image_path.stem}_conf_{conf_threshold}.png"

        plot_ground_truth_vs_prediction(
            image_path=image_path,
            gt_polygons=gt_polygons,
            pred_polygons=pred_polygons,
            out_path=out_path,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )

        saved_paths.append(out_path)

        print(
            f"saved: {out_path.name} | "
            f"GT={len(gt_polygons)} | pred={len(pred_polygons)}"
        )

    return saved_paths


def create_confidence_comparison_plots(
    model,
    out_dir,
    data_source_dir,
    run_dir,
    split,
    imgsz,
    device,
    conf_thresholds,
    iou_threshold,
    sample_count=10,
    seed=42,
):
    """
    Create qualitative plots for several confidence thresholds on the same images.

    Example:
        sample_count = 10
        conf_thresholds = [0.10, 0.25, 0.50]

    Result:
        30 PNG files in:
        runs/<run_name>/qualitative_<split>/
    """
    images_dir = Path(out_dir) / "images" / split
    image_paths = list_dataset_images(images_dir)

    if len(image_paths) == 0:
        print(f"No images found for confidence comparison: {images_dir}")
        return []

    random.seed(seed)
    selected_paths = random.sample(image_paths, min(sample_count, len(image_paths)))

    qualitative_dir = Path(run_dir) / f"qualitative_{split}"

    saved_paths = []

    print(f"\nCreating confidence comparison plots for {len(selected_paths)} {split} images")
    print(f"Confidence thresholds: {conf_thresholds}")
    print(f"Output directory: {qualitative_dir}")

    for image_path in selected_paths:
        area, tif_path, geojson_path = find_original_paths_from_dataset_image(
            image_path=image_path,
            data_source_dir=data_source_dir,
        )

        gt_polygons = geojson_polygons_to_pixel_coords(
            geojson_path=geojson_path,
            tif_path=tif_path,
        )

        for conf in conf_thresholds:
            pred_polygons = predict_image_path_tensor_safe(
                model=model,
                image_path=image_path,
                imgsz=imgsz,
                conf=conf,
                device=device,
            )

            out_path = qualitative_dir / f"{image_path.stem}_conf_{conf}.png"

            plot_ground_truth_vs_prediction(
                image_path=image_path,
                gt_polygons=gt_polygons,
                pred_polygons=pred_polygons,
                out_path=out_path,
                conf_threshold=conf,
                iou_threshold=iou_threshold,
            )

            saved_paths.append(out_path)

            print(
                f"saved: {out_path.name} | "
                f"conf={conf} | GT={len(gt_polygons)} | pred={len(pred_polygons)}"
            )

    return saved_paths




def image_to_yolo_label_path(image_path):
    """
    Convert YOLO image path to matching YOLO label path.

    Expected:
      .../images/train/example.png or example.tif
      .../labels/train/example.txt
    """
    image_path = Path(image_path)
    parts = list(image_path.parts)

    if "images" not in parts:
        raise ValueError(f"Could not find 'images' in image path: {image_path}")

    image_index = parts.index("images")
    parts[image_index] = "labels"

    return Path(*parts).with_suffix(".txt")


def has_non_empty_yolo_label(image_path):
    """
    Return True if the matching YOLO label txt exists and contains labels.
    Empty txt files are treated as background/negative tiles.
    """
    label_path = image_to_yolo_label_path(image_path)

    if not label_path.exists():
        return False

    return bool(label_path.read_text().strip())


# =============================================================================
# CONFIDENCE GRID QUALITATIVE PLOTS
# =============================================================================

def format_threshold_for_filename(value):
    """
    Format threshold values consistently for folder and file names.
    Example: 0.1 -> 0.10
    """
    return f"{float(value):.2f}"


def create_confidence_grid_qualitative_plots(
    model,
    out_dir,
    data_source_dir,
    eval_new_dir,
    splits,
    imgsz,
    device,
    conf_thresholds,
    sample_count=3,
    seed=42,
):
    """
    Create qualitative plots for all split/confidence-threshold combinations.

    Folder structure:
        eval_new/qualitative/
        ├── selected_images_train.txt
        ├── selected_images_val.txt
        ├── selected_images_test.txt
        ├── train/
        │   ├── image_001/
        │   │   ├── original.png
        │   │   ├── conf0.10.png
        │   │   ├── conf0.25.png
        │   │   └── ...
        │   ├── image_002/
        │   └── image_003/
        ├── val/
        └── test/

    Plot content:
        green solid outlines = original hand-drawn ground-truth polygons
        blue dashed outlines = YOLO predicted segmentation polygons
    """
    out_dir = Path(out_dir)
    data_source_dir = Path(data_source_dir)
    eval_new_dir = Path(eval_new_dir)

    qualitative_root = eval_new_dir / "qualitative"
    qualitative_root.mkdir(parents=True, exist_ok=True)

    saved_paths = []

    for split in splits:
        images_dir = out_dir / "images" / split
        image_paths = list_dataset_images(images_dir)

        if len(image_paths) == 0:
            print(f"No images found for qualitative plotting: {images_dir}")
            continue

        positive_image_paths = [
            image_path for image_path in image_paths
            if has_non_empty_yolo_label(image_path)
        ]

        background_count = len(image_paths) - len(positive_image_paths)

        if len(positive_image_paths) == 0:
            print(
                f"No positive labelled images found for qualitative plotting in {images_dir}. "
                f"Total images={len(image_paths)}, backgrounds={background_count}"
            )
            continue

        rng = random.Random(seed)
        selected_paths = rng.sample(
            positive_image_paths,
            min(sample_count, len(positive_image_paths)),
        )

        print(
            f"Qualitative sampling for split={split}: "
            f"{len(positive_image_paths)} positive labelled images, "
            f"{background_count} background images excluded"
        )

        selected_txt = qualitative_root / f"selected_images_{split}.txt"
        with selected_txt.open("w") as f:
            for image_path in selected_paths:
                f.write(str(image_path) + "\n")

        print(f"\nCreating qualitative threshold-grid plots for {len(selected_paths)} {split} images")
        print(f"Confidence thresholds: {conf_thresholds}")
        print(f"Output directory: {qualitative_root / split}")

        for image_index, image_path in enumerate(selected_paths, start=1):
            image_dir = qualitative_root / split / f"image_{image_index:03d}"
            image_dir.mkdir(parents=True, exist_ok=True)

            # Save displayable 3-channel original image for reference.
            # For multichannel TIFFs, this writes a PNG visualization.
            original_out = image_dir / "original.png"
            if not original_out.exists():
                save_display_original(image_path, original_out)

            area, tif_path, geojson_path = find_original_paths_from_dataset_image(
                image_path=image_path,
                data_source_dir=data_source_dir,
            )

            gt_polygons = geojson_polygons_to_pixel_coords(
                geojson_path=geojson_path,
                tif_path=tif_path,
            )

            print(f"{split} image_{image_index:03d}: {image_path.name} | GT={len(gt_polygons)}")

            for conf in conf_thresholds:
                pred_polygons = predict_image_path_tensor_safe(
                    model=model,
                    image_path=image_path,
                    imgsz=imgsz,
                    conf=conf,
                    device=device,
                )

                conf_str = format_threshold_for_filename(conf)

                out_path = image_dir / f"conf{conf_str}.png"

                plot_ground_truth_vs_prediction(
                    image_path=image_path,
                    gt_polygons=gt_polygons,
                    pred_polygons=pred_polygons,
                    out_path=out_path,
                    conf_threshold=conf_str,
                    iou_threshold="not used",
                )

                saved_paths.append(out_path)

                print(
                    f"  saved: {out_path.name} | "
                    f"conf={conf_str} | "
                    f"pred={len(pred_polygons)}"
                )

    return saved_paths

