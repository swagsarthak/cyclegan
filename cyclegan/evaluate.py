from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .metrics import psnr_from_mse, rmse_from_mse
from .utils import ensure_dir, save_json


def _collect_images(root: Path) -> dict[str, Path]:
    return {
        path.stem: path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    }


def evaluate_generated_directory(
    generated_dir: str | Path,
    reference_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    generated_root = Path(generated_dir)
    reference_root = Path(reference_dir)
    output_root = ensure_dir(output_dir)

    if (generated_root / "images").exists():
        generated_root = generated_root / "images"

    generated_images = _collect_images(generated_root)
    reference_images = _collect_images(reference_root)
    common_stems = sorted(set(generated_images) & set(reference_images))

    rows: list[dict[str, Any]] = []
    for stem in common_stems:
        generated = Image.open(generated_images[stem]).convert("RGB")
        reference = Image.open(reference_images[stem]).convert("RGB").resize(generated.size, Image.Resampling.BICUBIC)
        generated_array = np.asarray(generated, dtype=np.float32) / 255.0
        reference_array = np.asarray(reference, dtype=np.float32) / 255.0
        mse_value = float(np.mean((generated_array - reference_array) ** 2))
        rows.append(
            {
                "stem": stem,
                "generated": generated_images[stem].name,
                "reference": reference_images[stem].name,
                "mse": mse_value,
                "rmse": rmse_from_mse(mse_value),
                "psnr": psnr_from_mse(mse_value),
            }
        )

    summary: dict[str, Any] = {
        "generated_dir": str(generated_dir),
        "reference_dir": str(reference_dir),
        "num_pairs": len(rows),
    }
    if rows:
        csv_path = output_root / "evaluation_metrics.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        summary.update(
            {
                "mean_mse": sum(row["mse"] for row in rows) / len(rows),
                "mean_rmse": sum(row["rmse"] for row in rows) / len(rows),
                "mean_psnr": sum(row["psnr"] for row in rows) / len(rows),
                "csv_path": str(csv_path),
            }
        )
    else:
        summary["note"] = "No filename matches were found between generated and reference directories."

    save_json(summary, output_root / "summary.json")
    return summary
