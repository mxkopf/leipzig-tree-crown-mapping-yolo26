#!/usr/bin/env python3
"""
Train a YOLO26x segmentation model for individual tree-crown segmentation.

The script reads one YAML training configuration and starts Ultralytics YOLO
training. It can also be run with --dry-run to print the resolved settings
without starting training.

Example dry runs:

  uv run python scripts/02_train_model.py \
    --config configs/training/01_baseline_training.yaml \
    --dry-run

  uv run python scripts/02_train_model.py \
    --config configs/training/02_final_tuned_training.yaml \
    --dry-run
"""

from __future__ import annotations

import argparse
from pathlib import Path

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
        description="Train a YOLO segmentation model from a YAML config file."
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Training configuration YAML.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved settings and exit without starting training.",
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


def build_training_arguments(cfg: dict, root: Path) -> dict:
    project_cfg = cfg.get("project", {})
    dataset_cfg = cfg.get("dataset", {})
    training_cfg = cfg.get("training", {})

    base_dir = resolve_path(project_cfg.get("base_dir", "."), root)
    dataset_dir = resolve_path(dataset_cfg["out_dir"], base_dir)
    data_yaml = dataset_dir / "data.yaml"

    model_value = training_cfg["model"]
    model_path = Path(model_value)

    if model_path.is_absolute() or "/" in model_value:
        model = str(resolve_path(model_value, base_dir))
    else:
        model = model_value

    runs_dir = resolve_path(training_cfg.get("runs_dir", "runs"), base_dir)

    train_args = {
        "model": model,
        "data": str(data_yaml),
        "project": str(runs_dir),
        "name": training_cfg.get("name", training_cfg.get("run_name", "train")),
        "imgsz": training_cfg["imgsz"],
        "epochs": training_cfg["epochs"],
        "batch": training_cfg["batch"],
        "device": training_cfg["device"],
        "workers": training_cfg["workers"],
        "patience": training_cfg["patience"],
        "pretrained": training_cfg.get("pretrained", True),
        "seed": training_cfg.get("seed", 42),
    }

    train_args.update(training_cfg.get("hyperparameters", {}))

    return train_args


def print_dry_run(train_args: dict) -> None:
    print("=" * 100)
    print("YOLO TRAINING DRY RUN")
    print("=" * 100)

    for key in sorted(train_args):
        print(f"{key}: {train_args[key]}")

    print("=" * 100)
    print("Dry run only. Training was not started.")
    print("=" * 100)


def main() -> None:
    args = parse_args()
    root = repository_root()
    config_path = resolve_path(args.config, root)

    cfg = load_yaml(config_path)
    train_args = build_training_arguments(cfg, root)

    if args.dry_run:
        print_dry_run(train_args)
        return

    data_yaml = Path(train_args["data"])
    if not data_yaml.exists():
        stop(f"Dataset data.yaml does not exist: {data_yaml}")

    model_name = train_args.pop("model")

    model = YOLO(model_name)
    model.train(**train_args)


if __name__ == "__main__":
    main()
