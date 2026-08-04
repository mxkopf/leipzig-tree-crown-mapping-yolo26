# =============================================================================
# Dataset preparation helpers
# =============================================================================
#
# Handles:
#   - finding matching GeoTIFF / GeoJSON pairs
#   - collecting positive labelled tiles
#   - collecting negative pool tiles
#   - converting GeoTIFFs to PNGs
#   - creating YOLO train/val folders
#   - writing data.yaml
#   - checking image sizes and matching label files
#
# =============================================================================

from pathlib import Path
import random
import shutil
from collections import Counter

import yaml
import rasterio
from rasterio.plot import reshape_as_image
from PIL import Image
import tifffile

from src.channels import apply_channel_strategy, get_channel_count
from src.labels import geojson_to_yolo_labels


# =============================================================================
# FILE MATCHING
# =============================================================================

def find_matching_geojson(tile_path, labels_dir):
    """
    Find the GeoJSON label file matching one raster tile.

    Supported patterns:
        tile_name.geojson
        label_tile_name.geojson
        tile_name.json
        label_tile_name.json
    """
    candidates = [
        labels_dir / f"{tile_path.stem}.geojson",
        labels_dir / f"label_{tile_path.stem}.geojson",
        labels_dir / f"{tile_path.stem}.json",
        labels_dir / f"label_{tile_path.stem}.json",
    ]

    for path in candidates:
        if path.exists():
            return path

    return None


def collect_dataset_items(data_source_dir, areas):
    """
    Collect all positive tile-label pairs and all negative pool tiles.
    """
    positive_items = []
    negative_items = []

    data_source_dir = Path(data_source_dir)

    for area in areas:
        area_dir = data_source_dir / area
        tiles_dir = area_dir / "tiles"
        labels_dir = area_dir / "labels"
        pool_tiles_dir = area_dir / "pool_tiles"

        if not area_dir.exists():
            print(f"WARNING: missing area folder: {area_dir}")
            continue

        if not tiles_dir.exists():
            print(f"WARNING: missing tiles folder: {tiles_dir}")
            continue

        if not labels_dir.exists():
            print(f"WARNING: missing labels folder: {labels_dir}")
            continue

        tile_paths = sorted(
            list(tiles_dir.glob("*.tif")) +
            list(tiles_dir.glob("*.tiff"))
        )

        for tif_path in tile_paths:
            geojson_path = find_matching_geojson(tif_path, labels_dir)

            if geojson_path is None:
                print(f"WARNING: no matching label found for {area}/{tif_path.name}")
                continue

            positive_items.append({
                "area": area,
                "tif_path": tif_path,
                "geojson_path": geojson_path,
            })

        if pool_tiles_dir.exists():
            pool_tile_paths = sorted(
                list(pool_tiles_dir.glob("*.tif")) +
                list(pool_tiles_dir.glob("*.tiff"))
            )

            for tif_path in pool_tile_paths:
                negative_items.append({
                    "area": area,
                    "tif_path": tif_path,
                    "geojson_path": None,
                })

    return positive_items, negative_items


# =============================================================================
# IMAGE CONVERSION
# =============================================================================

def make_safe_name(area, tif_path):
    """
    Create unique output filename by prefixing the study area.
    """
    return f"{area}__{tif_path.stem}"


def geotiff_to_yolo_image(tif_path, out_path, channel_strategy, output_format):
    """
    Convert source RGBI GeoTIFF to YOLO image using selected channel recipe.

    Source band assumption:
        Band 1 = Red
        Band 2 = Green
        Band 3 = Blue
        Band 4 = NIR

    Supported output:
        png: 3-channel only
        tif: 3, 4, or 5 channels
    """
    output_format = output_format.lower().lstrip(".")

    with rasterio.open(tif_path) as src:
        arr = src.read()

    # rasterio: (bands, height, width)
    # numpy image: (height, width, bands)
    img = reshape_as_image(arr)

    img_out = apply_channel_strategy(
        img=img,
        strategy_name=channel_strategy,
    )

    if img_out.dtype != "uint8":
        img_out = img_out.clip(0, 255).astype("uint8")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if output_format == "png":
        if img_out.shape[2] != 3:
            raise ValueError(
                f"PNG output only supports 3 channels, got {img_out.shape[2]}. "
                "Use output_format: tif for multichannel input."
            )
        Image.fromarray(img_out).save(out_path)

    elif output_format in {"tif", "tiff"}:
        # Write as H x W x C TIFF. Ultralytics can read multichannel TIFFs.
        tifffile.imwrite(out_path, img_out)

    else:
        raise ValueError(
            f"Unsupported output_format: {output_format}. "
            "Use 'png' or 'tif'."
        )


# =============================================================================
# OUTPUT STRUCTURE
# =============================================================================

def reset_output_dir(out_dir):
    """
    Delete and recreate YOLO output directory.
    """
    out_dir = Path(out_dir)

    if out_dir.exists():
        shutil.rmtree(out_dir)

    for split in ["train", "val", "test"]:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_data_yaml(out_dir, class_id, class_name, channels):
    """
    Write Ultralytics data.yaml.
    """
    out_dir = Path(out_dir)

    data = {
        "path": str(out_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "channels": channels,
        "names": {
            class_id: class_name,
        },
    }

    with open(out_dir / "data.yaml", "w") as f:
        yaml.dump(data, f, sort_keys=False)


# =============================================================================
# DATASET CREATION
# =============================================================================

def create_yolo_dataset(
    positive_items,
    negative_items,
    out_dir,
    train_ratio,
    val_ratio,
    test_ratio,
    seed,
    class_id,
    class_name,
    channel_strategy,
    output_format="png",
):
    """
    Create YOLO dataset from positive labelled tiles and negative pool tiles.

    Current split:
        positive tiles -> train/val/test
        negative pool tiles -> train only
    """
    out_dir = Path(out_dir)

    random.seed(seed)
    reset_output_dir(out_dir)

    items = positive_items.copy()
    random.shuffle(items)

    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError(
            "train_ratio + val_ratio + test_ratio must equal 1.0 "
            f"(got {train_ratio + val_ratio + test_ratio})"
        )

    n_total = len(items)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_items = items[:n_train]
    val_items = items[n_train:n_train + n_val]
    test_items = items[n_train + n_val:]

    print("=" * 80)
    print("CREATING YOLO DATASET")
    print("=" * 80)
    channel_count = get_channel_count(channel_strategy)
    output_format = output_format.lower().lstrip(".")
    image_suffix = "tif" if output_format in {"tif", "tiff"} else output_format

    print(f"Output directory: {out_dir}")
    print(f"Channel strategy: {channel_strategy}")
    print(f"Output format:    {output_format}")
    print(f"Output channels:  {channel_count}")
    print(f"Train ratio: {train_ratio}")
    print(f"Val ratio:   {val_ratio}")
    print(f"Test ratio:  {test_ratio}")
    print(f"Positive train tiles: {len(train_items)}")
    print(f"Positive val tiles:   {len(val_items)}")
    print(f"Positive test tiles:  {len(test_items)}")
    print(f"Negative train tiles: {len(negative_items)}")

    converted_positive = {
        "train": 0,
        "val": 0,
        "test": 0,
    }

    converted_labels = {
        "train": 0,
        "val": 0,
        "test": 0,
    }

    for split, split_items in [
        ("train", train_items),
        ("val", val_items),
        ("test", test_items),
    ]:
        print(f"\nProcessing {split}: {len(split_items)} positive tiles")

        for item in split_items:
            area = item["area"]
            tif_path = item["tif_path"]
            geojson_path = item["geojson_path"]

            safe_name = make_safe_name(area, tif_path)

            img_out = out_dir / "images" / split / f"{safe_name}.{image_suffix}"
            txt_out = out_dir / "labels" / split / f"{safe_name}.txt"

            geotiff_to_yolo_image(
                tif_path=tif_path,
                out_path=img_out,
                channel_strategy=channel_strategy,
                output_format=output_format,
            )

            n_labels = geojson_to_yolo_labels(
                tif_path=tif_path,
                geojson_path=geojson_path,
                txt_path=txt_out,
                class_id=class_id,
            )

            converted_positive[split] += 1
            converted_labels[split] += n_labels

            print(f"done: {area}/{tif_path.name} | labels: {n_labels}")

    print("\nAdding negative pool tiles to train split")

    converted_negative = 0

    for item in negative_items:
        area = item["area"]
        tif_path = item["tif_path"]

        safe_name = make_safe_name(area, tif_path)

        img_out = out_dir / "images" / "train" / f"{safe_name}.{image_suffix}"
        txt_out = out_dir / "labels" / "train" / f"{safe_name}.txt"

        geotiff_to_yolo_image(
            tif_path=tif_path,
            out_path=img_out,
            channel_strategy=channel_strategy,
            output_format=output_format,
        )

        # Empty txt file = image contains no labelled tree crowns
        txt_out.write_text("")

        converted_negative += 1

        print(f"added negative: {area}/{tif_path.name}")

    write_data_yaml(
        out_dir=out_dir,
        class_id=class_id,
        class_name=class_name,
        channels=channel_count,
    )

    summary = {
        "train_positive_tiles": converted_positive["train"],
        "val_positive_tiles": converted_positive["val"],
        "test_positive_tiles": converted_positive["test"],
        "train_negative_tiles": converted_negative,
        "train_polygons": converted_labels["train"],
        "val_polygons": converted_labels["val"],
        "test_polygons": converted_labels["test"],
        "out_dir": out_dir,
        "data_yaml": out_dir / "data.yaml",
    }

    return summary


# =============================================================================
# QUALITY CHECK
# =============================================================================

def check_images_and_labels(out_dir, expected_size):
    """
    Check whether all images have the expected size and matching txt labels.
    """
    out_dir = Path(out_dir)
    image_paths = sorted((out_dir / "images").rglob("*.png"))
    image_paths += sorted((out_dir / "images").rglob("*.tif"))
    image_paths += sorted((out_dir / "images").rglob("*.tiff"))

    size_counts = Counter()
    wrong_size = []
    missing_labels = []

    for img_path in image_paths:
        split = img_path.parent.name
        label_path = out_dir / "labels" / split / f"{img_path.stem}.txt"

        with Image.open(img_path) as img:
            width, height = img.size

        size_counts[(width, height)] += 1

        if (width, height) != (expected_size, expected_size):
            wrong_size.append((img_path, width, height))

        if not label_path.exists():
            missing_labels.append(img_path)

    print("\n" + "=" * 80)
    print("IMAGE AND LABEL CHECK")
    print("=" * 80)
    print(f"Checked images: {len(image_paths)}")

    print("\nImage sizes found:")
    for (width, height), count in sorted(size_counts.items()):
        print(f"  {width} x {height}: {count}")

    print(f"\nWrong image size: {len(wrong_size)}")
    for path, width, height in wrong_size[:20]:
        print(f"  {path.name}: {width} x {height}")

    print(f"\nMissing label txt files: {len(missing_labels)}")
    for path in missing_labels[:20]:
        print(f"  {path.name}")

    if not wrong_size and not missing_labels:
        print(f"\nOK: all images are {expected_size} x {expected_size} and all have labels.")

    return {
        "checked_images": len(image_paths),
        "size_counts": dict(size_counts),
        "wrong_size_count": len(wrong_size),
        "missing_label_count": len(missing_labels),
    }