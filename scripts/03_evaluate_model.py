#!/usr/bin/env python3
"""
Evaluate a trained YOLO segmentation model on train, validation and test splits.

The script reads one training configuration, loads a model checkpoint passed with
--weights, evaluates the requested dataset splits with Ultralytics model.val(),
and writes a compact CSV summary.

This cleaned publication version focuses on standard YOLO validation metrics.
It does not create qualitative plots and does not sweep confidence thresholds.

Example dry run:

  uv run python scripts/03_evaluate_model.py \
    --config configs/training/02_final_tuned_training.yaml \
    --weights runs/final_tuned_yolo26x_rgbi_areastratified/weights/best.pt \
    --dry-run
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO


def stop(message: str) -> None:
    raise SystemExit(f"STOP: {message}")


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(value: str | Path, root: Path) -> Path:
    path = Path(value)

    if path.is_absolute():
        return path

    return (root / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained YOLO segmentation model."
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Training configuration YAML used to resolve dataset and evaluation settings.",
    )
    parser.add_argument(
        "--weights",
        required=True,
        help="Path to trained YOLO weights, usually weights/best.pt.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to runs/<config training name>/eval_final.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Dataset splits to evaluate. Defaults to evaluation.splits from config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved settings and exit without running evaluation.",
    )

    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    if not path.exists():
        stop(f"Config file does not exist: {path}")

    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    if not isinstance(cfg, dict):
        stop(f"Config file is empty or invalid: {path}")

    return cfg


def safe_float(value) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def compute_f1(precision: float, recall: float) -> float:
    precision = safe_float(precision)
    recall = safe_float(recall)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def get_metric_attr(metric_obj, attr_name: str):
    if metric_obj is None:
        return None

    return getattr(metric_obj, attr_name, None)


def extract_best_f1_conf(metric_obj) -> float:
    f1_curve = get_metric_attr(metric_obj, "f1_curve")
    px = get_metric_attr(metric_obj, "px")

    if f1_curve is None or px is None:
        return float("nan")

    f1_curve = np.asarray(f1_curve)
    px = np.asarray(px)

    if f1_curve.size == 0 or px.size == 0:
        return float("nan")

    if f1_curve.ndim == 1:
        mean_f1_curve = f1_curve
    else:
        mean_f1_curve = f1_curve.mean(axis=0)

    best_index = int(np.nanargmax(mean_f1_curve))

    if best_index >= len(px):
        return float("nan")

    return float(px[best_index])


def resolve_evaluation_settings(
    cfg: dict,
    config_path: Path,
    weights_arg: str,
    output_dir_arg: str | None,
    splits_arg: list[str] | None,
) -> dict:
    root = repository_root()

    project_cfg = cfg.get("project", {})
    dataset_cfg = cfg.get("dataset", {})
    training_cfg = cfg.get("training", {})
    evaluation_cfg = cfg.get("evaluation", {})

    base_dir = resolve_path(project_cfg.get("base_dir", "."), root)
    dataset_dir = resolve_path(dataset_cfg["out_dir"], base_dir)
    data_yaml = dataset_dir / "data.yaml"

    weights = resolve_path(weights_arg, base_dir)

    run_name = training_cfg.get("name", training_cfg.get("run_name", config_path.stem))
    runs_dir = resolve_path(training_cfg.get("runs_dir", "runs"), base_dir)

    if output_dir_arg is None:
        output_dir = runs_dir / run_name / "eval_final"
    else:
        output_dir = resolve_path(output_dir_arg, base_dir)

    splits = splits_arg or evaluation_cfg.get("splits", ["train", "val", "test"])

    return {
        "config": config_path,
        "run_name": run_name,
        "weights": weights,
        "data_yaml": data_yaml,
        "output_dir": output_dir,
        "splits": splits,
        "imgsz": evaluation_cfg.get("imgsz", training_cfg.get("imgsz", 1024)),
        "device": evaluation_cfg.get("device", "cpu"),
    }


def print_settings(settings: dict, *, dry_run: bool) -> None:
    print("=" * 100)
    print("YOLO EVALUATION CONFIGURATION")
    print("=" * 100)

    for key in (
        "config",
        "run_name",
        "weights",
        "data_yaml",
        "output_dir",
        "splits",
        "imgsz",
        "device",
    ):
        print(f"{key}: {settings[key]}")

    if dry_run:
        print("=" * 100)
        print("Dry run only. Evaluation was not started.")

    print("=" * 100)


def metrics_to_row(metrics, run_name: str, split: str, imgsz: int) -> dict:
    box = metrics.box
    seg = metrics.seg

    box_precision = safe_float(box.mp)
    box_recall = safe_float(box.mr)

    mask_precision = safe_float(seg.mp)
    mask_recall = safe_float(seg.mr)

    mask_best_f1_conf = extract_best_f1_conf(seg)
    box_best_f1_conf = extract_best_f1_conf(box)

    if np.isnan(mask_best_f1_conf):
        best_f1_conf = box_best_f1_conf
    else:
        best_f1_conf = mask_best_f1_conf

    return {
        "run_name": run_name,
        "split": split,
        "imgsz": imgsz,
        "best_f1_conf": best_f1_conf,
        "box_precision": box_precision,
        "box_recall": box_recall,
        "box_f1": compute_f1(box_precision, box_recall),
        "box_map50": safe_float(box.map50),
        "box_map50_95": safe_float(box.map),
        "mask_precision": mask_precision,
        "mask_recall": mask_recall,
        "mask_f1": compute_f1(mask_precision, mask_recall),
        "mask_map50": safe_float(seg.map50),
        "mask_map50_95": safe_float(seg.map),
    }


def run_validation_for_split(
    model: YOLO,
    data_yaml: Path,
    split: str,
    imgsz: int,
    device: str,
    output_dir: Path,
):
    print(f"Evaluating split: {split}")

    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        task="segment",
        device=device,
        plots=True,
        project=str(output_dir / "val_runs"),
        name=split,
        exist_ok=True,
        verbose=False,
    )

    return metrics


def main() -> None:
    args = parse_args()
    root = repository_root()

    config_path = resolve_path(args.config, root)
    cfg = load_yaml(config_path)

    settings = resolve_evaluation_settings(
        cfg=cfg,
        config_path=config_path,
        weights_arg=args.weights,
        output_dir_arg=args.output_dir,
        splits_arg=args.splits,
    )

    print_settings(settings, dry_run=args.dry_run)

    if args.dry_run:
        return

    if not settings["weights"].exists():
        stop(f"Model weights do not exist: {settings['weights']}")

    if not settings["data_yaml"].exists():
        stop(f"Dataset data.yaml does not exist: {settings['data_yaml']}")

    settings["output_dir"].mkdir(parents=True, exist_ok=True)

    model = YOLO(str(settings["weights"]))

    rows = []

    for split in settings["splits"]:
        metrics = run_validation_for_split(
            model=model,
            data_yaml=settings["data_yaml"],
            split=split,
            imgsz=settings["imgsz"],
            device=settings["device"],
            output_dir=settings["output_dir"],
        )

        row = metrics_to_row(
            metrics=metrics,
            run_name=settings["run_name"],
            split=split,
            imgsz=settings["imgsz"],
        )

        rows.append(row)

        print(
            f"  {split}: "
            f"mask_P={row['mask_precision']:.3f}, "
            f"mask_R={row['mask_recall']:.3f}, "
            f"mask_F1={row['mask_f1']:.3f}, "
            f"mask_mAP50={row['mask_map50']:.3f}, "
            f"mask_mAP50-95={row['mask_map50_95']:.3f}"
        )

    df = pd.DataFrame(rows)

    out_csv = settings["output_dir"] / "evaluation_summary_all_splits.csv"
    df.to_csv(out_csv, index=False)

    print("=" * 100)
    print("EVALUATION SUMMARY")
    print("=" * 100)
    print(df.to_string(index=False))
    print("=" * 100)
    print(f"Saved summary CSV: {out_csv}")


if __name__ == "__main__":
    main()
