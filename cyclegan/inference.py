from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image

from .dataset import SingleDomainImageDataset, build_eval_transform
from .metrics import mse, psnr_from_mse, rmse_from_mse
from .models import ResnetGenerator
from .utils import autocast_context, denormalize, ensure_dir, get_device, save_json


def _load_generator(checkpoint_path: str | Path, device: torch.device) -> tuple[ResnetGenerator, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    model_config = config["model"]
    generator = ResnetGenerator(
        base_channels=model_config["generator_channels"],
        num_res_blocks=model_config["num_res_blocks"],
    ).to(device)
    generator.load_state_dict(checkpoint["G_AB"])
    generator.eval()
    return generator, config


def generate_directory(
    checkpoint_path: str | Path,
    input_dir: str | Path,
    output_dir: str | Path,
    reference_dir: str | Path | None = None,
    save_side_by_side: bool = True,
) -> dict[str, Any]:
    device = get_device()
    generator, config = _load_generator(checkpoint_path, device)
    transform = build_eval_transform(config)

    dataset = SingleDomainImageDataset(input_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    output_dir = Path(output_dir)
    images_dir = ensure_dir(output_dir / "images")
    comparisons_dir = ensure_dir(output_dir / "comparisons")
    metrics_dir = ensure_dir(output_dir / "metrics")

    reference_map: dict[str, Path] = {}
    if reference_dir:
        reference_dir = Path(reference_dir)
        reference_map = {path.stem: path for path in reference_dir.rglob("*") if path.is_file()}

    metric_rows: list[dict[str, Any]] = []
    amp_enabled = bool(config["train"]["amp"] and device.type == "cuda")

    for batch in loader:
        input_tensor = batch["image"].to(device, non_blocking=True)
        source_path = Path(batch["path"][0])

        with torch.no_grad():
            with autocast_context(device, amp_enabled):
                fake_tensor = generator(input_tensor)

        fake_image = denormalize(fake_tensor.detach().cpu())
        input_image = denormalize(input_tensor.detach().cpu())
        output_path = images_dir / f"{source_path.stem}.png"
        save_image(fake_image, output_path)

        reference_tensor = None
        reference_path = reference_map.get(source_path.stem)
        if reference_path is not None:
            reference_tensor = transform(Image.open(reference_path).convert("RGB")).unsqueeze(0)
            reference_image = denormalize(reference_tensor)
            mse_value = mse(fake_image, reference_image)
            metric_rows.append(
                {
                    "filename": source_path.name,
                    "reference": reference_path.name,
                    "mse": mse_value,
                    "rmse": rmse_from_mse(mse_value),
                    "psnr": psnr_from_mse(mse_value),
                }
            )

        if save_side_by_side:
            tiles = [input_image, fake_image]
            if reference_tensor is not None:
                tiles.append(denormalize(reference_tensor))
            comparison = make_grid(torch.cat(tiles, dim=0), nrow=len(tiles))
            save_image(comparison, comparisons_dir / f"{source_path.stem}.png")

    summary: dict[str, Any] = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "checkpoint": str(checkpoint_path),
        "generated_count": len(dataset),
    }

    if metric_rows:
        metrics_path = metrics_dir / "per_image_metrics.csv"
        with metrics_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0].keys()))
            writer.writeheader()
            writer.writerows(metric_rows)

        mean_mse = sum(row["mse"] for row in metric_rows) / len(metric_rows)
        summary.update(
            {
                "num_evaluated_pairs": len(metric_rows),
                "mean_mse": mean_mse,
                "mean_rmse": sum(row["rmse"] for row in metric_rows) / len(metric_rows),
                "mean_psnr": sum(row["psnr"] for row in metric_rows) / len(metric_rows),
                "metrics_csv": str(metrics_path),
            }
        )
    else:
        summary["num_evaluated_pairs"] = 0
        summary["note"] = "No paired references were found, so MSE was skipped."

    save_json(summary, metrics_dir / "summary.json")
    return summary


def generate_single_image(
    checkpoint_path: str | Path,
    input_image_path: str | Path,
    output_dir: str | Path,
    reference_image_path: str | Path | None = None,
    save_side_by_side: bool = True,
    output_name: str | None = None,
) -> dict[str, Any]:
    device = get_device()
    generator, config = _load_generator(checkpoint_path, device)
    transform = build_eval_transform(config)

    input_image_path = Path(input_image_path)
    output_dir = Path(output_dir)
    images_dir = ensure_dir(output_dir / "images")
    comparisons_dir = ensure_dir(output_dir / "comparisons")
    metrics_dir = ensure_dir(output_dir / "metrics")

    input_tensor = transform(Image.open(input_image_path).convert("RGB")).unsqueeze(0).to(device, non_blocking=True)
    amp_enabled = bool(config["train"]["amp"] and device.type == "cuda")

    with torch.no_grad():
        with autocast_context(device, amp_enabled):
            fake_tensor = generator(input_tensor)

    fake_image = denormalize(fake_tensor.detach().cpu())
    input_image = denormalize(input_tensor.detach().cpu())

    stem = output_name or input_image_path.stem
    generated_path = images_dir / f"{stem}.png"
    save_image(fake_image, generated_path)

    summary: dict[str, Any] = {
        "input_image": str(input_image_path),
        "checkpoint": str(checkpoint_path),
        "output_dir": str(output_dir),
        "generated_image": str(generated_path),
    }

    reference_tensor = None
    reference_image_path = Path(reference_image_path) if reference_image_path else None
    if reference_image_path is not None:
        reference_tensor = transform(Image.open(reference_image_path).convert("RGB")).unsqueeze(0)
        reference_image = denormalize(reference_tensor)
        mse_value = mse(fake_image, reference_image)
        metric_row = {
            "filename": input_image_path.name,
            "reference": reference_image_path.name,
            "mse": mse_value,
            "rmse": rmse_from_mse(mse_value),
            "psnr": psnr_from_mse(mse_value),
        }
        metrics_path = metrics_dir / "per_image_metrics.csv"
        with metrics_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(metric_row.keys()))
            writer.writeheader()
            writer.writerow(metric_row)
        summary.update(
            {
                "reference_image": str(reference_image_path),
                "mean_mse": mse_value,
                "mean_rmse": metric_row["rmse"],
                "mean_psnr": metric_row["psnr"],
                "metrics_csv": str(metrics_path),
            }
        )

    if save_side_by_side:
        tiles = [input_image, fake_image]
        if reference_tensor is not None:
            tiles.append(denormalize(reference_tensor))
        comparison_path = comparisons_dir / f"{stem}.png"
        comparison = make_grid(torch.cat(tiles, dim=0), nrow=len(tiles))
        save_image(comparison, comparison_path)
        summary["comparison_image"] = str(comparison_path)

    save_json(summary, metrics_dir / "summary.json")
    return summary
