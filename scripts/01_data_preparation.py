#!/usr/bin/env python3
"""
Prepare the final area-stratified YOLO dataset used for model training.

The script starts from an already prepared base dataset containing RGBI TIFF
image tiles and YOLO segmentation label files. It does not regenerate labels.
Instead, it copies existing image/label pairs into a new area-stratified
train/validation/test split.

Main steps:
- read the base dataset's data.yaml,
- collect positive tiles by study area,
- select five background tiles for the training split,
- create area-stratified train/validation/test splits using seed 42,
- copy image/label pairs into the new dataset structure,
- write a manifest, build summary and independent data.yaml.

The baseline and final tuned training configurations are not read here. They are
used later by the model-training script.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import tifffile
import yaml


GEO_TAGS = {33550, 33922, 34264, 34735, 34736, 34737}

EXPECTED_POSITIVE_BY_AREA = {
    "Auwald": 14,
    "Chemnitz": 17,
    "Hohes_Holz": 17,
    "Kalebsberg": 26,
    "Leipzig": 275,
    "Rostock": 36,
    "Tharandter_Wald": 12,
}


def stop(message: str) -> None:
    raise SystemExit(f"STOP: {message}")


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(value: str | Path | None, root: Path) -> Path | None:
    if value is None:
        return None

    path = Path(value)

    if path.is_absolute():
        return path

    return (root / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create the final area-stratified YOLO dataset."
    )

    parser.add_argument(
        "--base-dataset",
        default="data/final_clean_yolo_dataset_all_rgbi4_70trn",
        help="Prepared base YOLO dataset containing existing image/label pairs.",
    )
    parser.add_argument(
        "--out-dataset",
        default="data/final_clean_yolo_dataset_all_rgbi4_70trn_areastratified_5pool",
        help="Output directory for the area-stratified YOLO dataset.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for area-wise shuffling and background-tile selection.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.70,
        help="Target share of positive tiles assigned to the training split.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Target share of positive tiles assigned to the validation split.",
    )
    parser.add_argument(
        "--train-negatives",
        type=int,
        default=5,
        help="Number of existing background tiles assigned to the training split.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing output dataset before creating it again.",
    )

    return parser.parse_args()


def get_dataset_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    root = repository_root()

    base_dataset = resolve_path(args.base_dataset, root)
    out_dataset = resolve_path(args.out_dataset, root)

    if base_dataset is None:
        stop("Base dataset path missing. Pass --base-dataset.")

    if out_dataset is None:
        stop("Output dataset path missing. Pass --out-dataset.")

    return base_dataset, out_dataset



def is_positive(path: Path) -> bool:
    return bool(path.read_text(encoding="utf-8").strip())


def image_paths(folder: Path) -> list[Path]:
    return sorted(list(folder.glob("*.tif")) + list(folder.glob("*.tiff")))


def area_from_stem(stem: str) -> str:
    if "__" not in stem:
        stop(f"Cannot infer area from image stem: {stem}")

    return stem.split("__", 1)[0]


def geotiff_tags(path: Path) -> list[int]:
    with tifffile.TiffFile(path) as tif:
        codes = {tag.code for tag in tif.pages[0].tags.values()}

    return sorted(codes.intersection(GEO_TAGS))


def apportion(counts: dict[str, int], fraction: float, target: int) -> dict[str, int]:
    """Allocate a target count proportionally using largest remainders."""
    exact = {area: counts[area] * fraction for area in counts}
    allocation = {area: math.floor(exact[area]) for area in counts}

    remaining = target - sum(allocation.values())
    ranking = sorted(
        counts,
        key=lambda area: (-(exact[area] - allocation[area]), area),
    )

    for area in ranking:
        if remaining == 0:
            break
        allocation[area] += 1
        remaining -= 1

    if remaining != 0:
        stop("Internal allocation error.")

    return allocation


def collect_records(base_dataset: Path) -> tuple[dict[str, list[dict]], list[dict], list[dict]]:
    positives_by_area: dict[str, list[dict]] = defaultdict(list)
    negatives: list[dict] = []
    all_records: list[dict] = []

    for source_split in ("train", "val", "test"):
        image_dir = base_dataset / "images" / source_split
        label_dir = base_dataset / "labels" / source_split

        if not image_dir.exists() or not label_dir.exists():
            stop(f"Missing base split folders for {source_split}")

        for image_path in image_paths(image_dir):
            stem = image_path.stem
            label_path = label_dir / f"{stem}.txt"

            if not label_path.exists():
                stop(f"Missing label: {label_path}")

            record = {
                "stem": stem,
                "area": area_from_stem(stem),
                "source_split": source_split,
                "image_path": image_path,
                "label_path": label_path,
            }

            all_records.append(record)

            if is_positive(label_path):
                positives_by_area[record["area"]].append(record)
            else:
                negatives.append(record)

    return positives_by_area, negatives, all_records


def create_split_records(
    positives_by_area: dict[str, list[dict]],
    negatives: list[dict],
    *,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    n_train_negatives: int,
) -> tuple[dict[str, list[dict]], dict[str, dict[str, int]], list[dict], list[dict]]:
    observed_counts = {
        area: len(records)
        for area, records in sorted(positives_by_area.items())
    }

    if observed_counts != EXPECTED_POSITIVE_BY_AREA:
        stop(
            "Unexpected positive-tile counts by area:\n"
            f"Expected: {EXPECTED_POSITIVE_BY_AREA}\n"
            f"Observed: {observed_counts}"
        )

    if len(negatives) < n_train_negatives:
        stop(
            f"Not enough background tiles. Requested {n_train_negatives}, "
            f"found {len(negatives)}."
        )

    negatives = sorted(negatives, key=lambda row: row["stem"])
    negative_rng = random.Random(seed)

    selected_negatives = negative_rng.sample(negatives, n_train_negatives)
    selected_negatives = sorted(selected_negatives, key=lambda row: row["stem"])

    selected_stems = {row["stem"] for row in selected_negatives}
    excluded_negatives = sorted(
        [row for row in negatives if row["stem"] not in selected_stems],
        key=lambda row: row["stem"],
    )

    total_positive = sum(observed_counts.values())
    train_target = round(total_positive * train_ratio)
    val_target = round(total_positive * val_ratio)

    train_alloc = apportion(observed_counts, train_ratio, train_target)
    val_alloc = apportion(observed_counts, val_ratio, val_target)

    test_alloc = {
        area: observed_counts[area] - train_alloc[area] - val_alloc[area]
        for area in observed_counts
    }

    if any(value < 0 for value in test_alloc.values()):
        stop(f"Invalid split allocation: {test_alloc}")

    rng = random.Random(seed)

    split_records = {
        "train": [],
        "val": [],
        "test": [],
    }

    for area in sorted(positives_by_area):
        area_records = sorted(positives_by_area[area], key=lambda row: row["stem"])
        rng.shuffle(area_records)

        n_train = train_alloc[area]
        n_val = val_alloc[area]

        split_records["train"].extend(area_records[:n_train])
        split_records["val"].extend(area_records[n_train:n_train + n_val])
        split_records["test"].extend(area_records[n_train + n_val:])

    split_records["train"].extend(selected_negatives)

    allocation_table = {
        area: {
            "train": train_alloc[area],
            "val": val_alloc[area],
            "test": test_alloc[area],
            "total": observed_counts[area],
        }
        for area in sorted(observed_counts)
    }

    return split_records, allocation_table, selected_negatives, excluded_negatives


def copy_split_records(
    split_records: dict[str, list[dict]],
    building_dir: Path,
) -> list[dict]:
    manifest_rows = []

    for split in ("train", "val", "test"):
        (building_dir / "images" / split).mkdir(parents=True)
        (building_dir / "labels" / split).mkdir(parents=True)

        for record in sorted(split_records[split], key=lambda row: row["stem"]):
            image_dst = building_dir / "images" / split / record["image_path"].name
            label_dst = building_dir / "labels" / split / record["label_path"].name

            if image_dst.exists() or label_dst.exists():
                stop(f"Duplicate output pair: {record['stem']}")

            shutil.copy2(record["image_path"], image_dst)
            shutil.copy2(record["label_path"], label_dst)

            manifest_rows.append(
                {
                    "stem": record["stem"],
                    "area": record["area"],
                    "source_split": record["source_split"],
                    "output_split": split,
                    "positive": is_positive(record["label_path"]),
                    "image_source": str(record["image_path"]),
                    "label_source": str(record["label_path"]),
                }
            )

    return manifest_rows


def write_data_yaml(base_dataset: Path, out_dataset: Path, building_dir: Path) -> None:
    base_yaml_path = base_dataset / "data.yaml"

    if not base_yaml_path.exists():
        stop(f"Base data.yaml missing: {base_yaml_path}")

    base_yaml = yaml.safe_load(base_yaml_path.read_text(encoding="utf-8"))
    output_yaml = dict(base_yaml)
    output_yaml["path"] = str(out_dataset.resolve())

    (building_dir / "data.yaml").write_text(
        yaml.safe_dump(output_yaml, sort_keys=False),
        encoding="utf-8",
    )


def audit_output(
    building_dir: Path,
    allocation_table: dict[str, dict[str, int]],
    expected_output_images: int,
) -> dict[str, dict[str, int]]:
    seen_stems: set[str] = set()
    summary = {}

    for split in ("train", "val", "test"):
        out_images = image_paths(building_dir / "images" / split)
        out_labels = sorted((building_dir / "labels" / split).glob("*.txt"))

        image_stems = {path.stem for path in out_images}
        label_stems = {path.stem for path in out_labels}

        if image_stems != label_stems:
            stop(f"Image/label mismatch in output {split}")

        overlap = seen_stems.intersection(image_stems)
        if overlap:
            stop(f"Leakage across output splits: {sorted(overlap)[:10]}")

        seen_stems.update(image_stems)

        tagged = [
            (path.name, geotiff_tags(path))
            for path in out_images
            if geotiff_tags(path)
        ]

        if tagged:
            stop(f"GeoTIFF tags found in output {split}: {tagged[:5]}")

        positives = sum(is_positive(path) for path in out_labels)

        summary[split] = {
            "images": len(out_images),
            "positive_images": positives,
            "background_images": len(out_images) - positives,
        }

    if len(seen_stems) != expected_output_images:
        stop(
            f"Output contains {len(seen_stems)} unique images, "
            f"but expected {expected_output_images}."
        )

    output_area_counts = {
        split: Counter(
            area_from_stem(path.stem)
            for path in image_paths(building_dir / "images" / split)
            if is_positive(building_dir / "labels" / split / f"{path.stem}.txt")
        )
        for split in ("train", "val", "test")
    }

    for area, counts in allocation_table.items():
        for split in ("train", "val", "test"):
            if output_area_counts[split][area] != counts[split]:
                stop(f"{split} allocation mismatch for {area}")

    return summary


def write_outputs(
    building_dir: Path,
    base_dataset: Path,
    out_dataset: Path,
    manifest_rows: list[dict],
    allocation_table: dict[str, dict[str, int]],
    summary: dict[str, dict[str, int]],
    selected_negatives: list[dict],
    excluded_negatives: list[dict],
    *,
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> None:
    with (building_dir / "manifest_areastratified.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(manifest_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    build_summary = {
        "base_dataset": str(base_dataset),
        "output_dataset": str(out_dataset),
        "root_config_yaml_read_or_modified": False,
        "label_method": "Copied unchanged from integer-label base dataset",
        "seed": seed,
        "train_ratio_target": train_ratio,
        "val_ratio_target": val_ratio,
        "test_ratio_target": 1.0 - train_ratio - val_ratio,
        "area_allocation": allocation_table,
        "split_summary": summary,
        "available_background_tiles": len(selected_negatives) + len(excluded_negatives),
        "background_tiles_train_only": len(selected_negatives),
        "selected_pool_tiles": [row["stem"] for row in selected_negatives],
        "excluded_pool_tiles": [row["stem"] for row in excluded_negatives],
        "geotiff_tags_found": 0,
    }

    (building_dir / "dataset_build_summary.json").write_text(
        json.dumps(build_summary, indent=2) + "\n",
        encoding="utf-8",
    )

    readme = [
        "# Area-stratified final-clean YOLO dataset",
        "",
        "## Purpose",
        "",
        "General multi-area model dataset with every study area represented in",
        "train, validation, and test splits.",
        "",
        "## Label provenance",
        "",
        "All TIFF images and YOLO TXT labels were copied from the existing",
        "integer-label prepared dataset. No labels were regenerated.",
        "",
        "## Positive tiles per area",
        "",
        "| Area | Train | Val | Test | Total |",
        "|---|---:|---:|---:|",
    ]

    for area, counts in allocation_table.items():
        readme.append(
            f"| {area} | {counts['train']} | {counts['val']} | "
            f"{counts['test']} | {counts['total']} |"
        )

    readme.extend(
        [
            "",
            "## Final split sizes",
            "",
            "| Split | Images | Positive images | Background images |",
            "|---|---:|---:|---:|",
        ]
    )

    for split in ("train", "val", "test"):
        row = summary[split]
        readme.append(
            f"| {split} | {row['images']} | {row['positive_images']} | "
            f"{row['background_images']} |"
        )

    readme.extend(
        [
            "",
            "- Selected background tiles are assigned to the training split only.",
            f"- Selected pool tiles: {', '.join(row['stem'] for row in selected_negatives)}",
            f"- Excluded pool tiles: {', '.join(row['stem'] for row in excluded_negatives)}",
            "- All output TIFFs were checked for GeoTIFF metadata tags and none were found.",
            "- Root config.yaml was not read or modified.",
            "",
        ]
    )

    (building_dir / "README_areastratified.md").write_text(
        "\n".join(readme),
        encoding="utf-8",
    )


def print_summary(
    out_dataset: Path,
    allocation_table: dict[str, dict[str, int]],
    summary: dict[str, dict[str, int]],
    selected_negatives: list[dict],
    excluded_negatives: list[dict],
) -> None:
    print("=" * 100)
    print("AREA-STRATIFIED YOLO DATASET CREATED")
    print("=" * 100)
    print()
    print(f"{'Area':<18}{'Train':>8}{'Val':>8}{'Test':>8}{'Total':>8}")

    for area, counts in allocation_table.items():
        print(
            f"{area:<18}{counts['train']:>8}{counts['val']:>8}"
            f"{counts['test']:>8}{counts['total']:>8}"
        )

    print()
    print(f"Dataset: {out_dataset}")

    for split in ("train", "val", "test"):
        row = summary[split]
        print(
            f"{split:<5} images={row['images']:<4} "
            f"positive={row['positive_images']:<4} "
            f"background={row['background_images']:<3}"
        )

    print()
    print("Selected train pool tiles:")
    for record in selected_negatives:
        print(f"  {record['stem']}")

    print("Excluded pool tiles:")
    for record in excluded_negatives:
        print(f"  {record['stem']}")

    print()
    print("Labels: copied unchanged from integer-label base dataset.")
    print("GeoTIFF metadata tags: 0")
    print("Root config.yaml was not read or modified.")
    print("=" * 100)


def main() -> None:
    args = parse_args()

    base_dataset, out_dataset = get_dataset_paths(args)
    building_dir = out_dataset.with_name(f"{out_dataset.name}.BUILDING")

    if not base_dataset.exists():
        stop(f"Base dataset missing: {base_dataset}")

    if out_dataset.exists():
        if args.overwrite:
            shutil.rmtree(out_dataset)
        else:
            stop(
                f"Output dataset already exists: {out_dataset}\n"
                "Use --overwrite to recreate it."
            )

    if building_dir.exists():
        if args.overwrite:
            shutil.rmtree(building_dir)
        else:
            stop(
                f"Temporary build directory already exists: {building_dir}\n"
                "Inspect it before removing it, or use --overwrite."
            )

    positives_by_area, negatives, all_records = collect_records(base_dataset)

    split_records, allocation_table, selected_negatives, excluded_negatives = create_split_records(
        positives_by_area,
        negatives,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        n_train_negatives=args.train_negatives,
    )

    try:
        manifest_rows = copy_split_records(split_records, building_dir)
        write_data_yaml(base_dataset, out_dataset, building_dir)

        expected_output_images = len(all_records) - len(excluded_negatives)

        summary = audit_output(
            building_dir,
            allocation_table,
            expected_output_images,
        )

        write_outputs(
            building_dir,
            base_dataset,
            out_dataset,
            manifest_rows,
            allocation_table,
            summary,
            selected_negatives,
            excluded_negatives,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
        )

        building_dir.rename(out_dataset)

    except BaseException:
        shutil.rmtree(building_dir, ignore_errors=True)
        raise

    print_summary(
        out_dataset,
        allocation_table,
        summary,
        selected_negatives,
        excluded_negatives,
    )


if __name__ == "__main__":
    main()
