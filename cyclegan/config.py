from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "project_name": "bdd10k_night_to_day_cyclegan",
    "seed": 42,
    "data": {
        "raw_root": "data",
        "processed_root": "output/prepared_bdd10k",
        "labels_json": None,
        "use_label_timeofday_if_available": True,
        "file_extensions": [".jpg", ".jpeg", ".png"],
        "splits": ["train", "val", "test"],
        "hash_duplicates_within_split": True,
        "report_cross_split_duplicates": True,
        "min_width": 512,
        "min_height": 256,
        "classification": {
            "method": "kmeans2_margin",
            "resize_width": 160,
            "resize_height": 90,
            "dark_threshold": 0.20,
            "bright_threshold": 0.70,
            "ambiguous_margin": 0.08,
            "keep_ambiguous": True,
            "random_state": 42,
        },
    },
    "model": {
        "generator_channels": 64,
        "discriminator_channels": 64,
        "num_res_blocks": 9,
    },
    "train": {
        "image_height": 256,
        "image_width": 448,
        "load_height": 286,
        "load_width": 480,
        "batch_size": 1,
        "num_workers": 4,
        "epochs": 50,
        "decay_start_epoch": 25,
        "learning_rate": 0.0002,
        "betas": [0.5, 0.999],
        "lambda_cycle": 10.0,
        "lambda_identity": 5.0,
        "pool_size": 50,
        "amp": True,
        "log_interval": 50,
        "sample_interval": 5,
        "validation_interval": 1,
        "save_best_every": 5,
        "resume_checkpoint": None,
        "selection_metric": "auto",
        "max_train_batches": None,
        "max_val_batches": 100,
    },
    "inference": {
        "checkpoint": "output/checkpoints/best.pt",
        "generate_splits": ["val", "test"],
        "save_side_by_side": True,
    },
    "evaluation": {
        "paired_reference_root": None,
        "effectiveness_night_image": "images/night.jpg",
        "effectiveness_day_image": "images/day.jpg",
        "metrics": ["mse", "rmse", "psnr"],
    },
    "output": {
        "root": "output",
        "checkpoints_dir": "output/checkpoints",
        "samples_dir": "output/samples",
        "generated_dir": "output/generated",
        "reports_dir": "output/reports",
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    config = deepcopy(DEFAULT_CONFIG)
    if config_path is None:
        return config

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        user_config = yaml.safe_load(handle) or {}
    return _deep_merge(config, user_config)


def save_config(config: dict[str, Any], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
