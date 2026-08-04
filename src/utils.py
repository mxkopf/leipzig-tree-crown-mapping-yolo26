# =============================================================================
# Utility functions for the YOLO tree crown project
# =============================================================================

from pathlib import Path
import yaml


def load_config(config_path="config.yaml"):
    """
    Load project configuration from a YAML file.

    Parameters
    ----------
    config_path : str or Path
        Path to the config.yaml file.

    Returns
    -------
    dict
        Configuration dictionary.
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return config


def get_project_paths(config):
    """
    Create important project paths from the config file.

    Returns
    -------
    dict
        Dictionary with commonly used paths.
    """
    base_dir = Path(config["project"]["base_dir"])
    data_source_dir = Path(config["project"]["data_source_dir"])

    out_dir = base_dir / config["dataset"]["out_dir"]
    runs_dir = base_dir / config["training"]["runs_dir"]

    paths = {
        "base_dir": base_dir,
        "data_source_dir": data_source_dir,
        "out_dir": out_dir,
        "runs_dir": runs_dir,
        "data_yaml": out_dir / "data.yaml",
    }

    return paths


def print_section(title):
    """
    Print a clean terminal section header.
    """
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def organize_ultralytics_train_outputs(run_dir):
    """
    Move Ultralytics training output files into a train/ subfolder.

    Keeps:
        run_dir/weights/

    Moves files like:
        args.yaml, results.csv, results.png, labels.jpg,
        train_batch*.jpg, val_batch*.jpg,
        Box*.png, Mask*.png, confusion_matrix*.png

    into:
        run_dir/train/
    """
    import shutil

    run_dir = Path(run_dir)
    train_dir = run_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)

    patterns = [
        "args.yaml",
        "results.csv",
        "results.png",
        "labels.jpg",
        "train_batch*.jpg",
        "val_batch*.jpg",
        "Box*.png",
        "Mask*.png",
        "confusion_matrix*.png",
    ]

    moved = []

    for pattern in patterns:
        for src_path in run_dir.glob(pattern):
            if src_path.is_file():
                dst_path = train_dir / src_path.name

                if dst_path.exists():
                    dst_path.unlink()

                shutil.move(str(src_path), str(dst_path))
                moved.append(dst_path)

    return moved