from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config, save_config
from .data_prep import prepare_dataset
from .evaluate import evaluate_generated_directory
from .inference import generate_directory
from .trainer import CycleGANTrainer
from .utils import ensure_dir, save_json


def _resolve_checkpoint(config: dict, explicit_checkpoint: str | None) -> Path:
    candidates = [
        explicit_checkpoint,
        config["inference"]["checkpoint"],
        str(Path(config["output"]["checkpoints_dir"]) / "best.pt"),
        str(Path(config["output"]["checkpoints_dir"]) / "latest.pt"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.exists():
            return path
    raise FileNotFoundError("No checkpoint found for inference.")


def _resolve_reference_dir(config: dict, split: str) -> Path | None:
    paired_root = config["evaluation"]["paired_reference_root"]
    if not paired_root:
        return None

    paired_root = Path(paired_root)
    split_day = paired_root / split / "day"
    direct_day = paired_root / "day"
    if split_day.exists():
        return split_day
    if direct_day.exists():
        return direct_day
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="BDD10K CycleGAN pipeline")
    parser.add_argument("--config", default="configs/bdd10k_cyclegan.yaml", help="Path to YAML config file")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["prepare", "train", "generate"],
        choices=["prepare", "train", "generate", "evaluate"],
        help="Pipeline stages to execute",
    )
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint override for generation/evaluation")
    args = parser.parse_args()

    config = load_config(args.config)
    reports_dir = ensure_dir(config["output"]["reports_dir"])
    save_config(config, reports_dir / "resolved_config.yaml")

    pipeline_summary: dict[str, object] = {"stages": args.stages}

    if "prepare" in args.stages:
        pipeline_summary["prepare"] = prepare_dataset(config)

    if "train" in args.stages:
        trainer = CycleGANTrainer(config)
        pipeline_summary["train"] = trainer.train()

    if "generate" in args.stages:
        checkpoint_path = _resolve_checkpoint(config, args.checkpoint)
        generation_summary: dict[str, object] = {}
        for split in config["inference"]["generate_splits"]:
            input_dir = Path(config["data"]["processed_root"]) / split / "night"
            if not input_dir.exists():
                continue
            generation_summary[split] = generate_directory(
                checkpoint_path=checkpoint_path,
                input_dir=input_dir,
                output_dir=Path(config["output"]["generated_dir"]) / split,
                reference_dir=_resolve_reference_dir(config, split),
                save_side_by_side=config["inference"]["save_side_by_side"],
            )
        pipeline_summary["generate"] = generation_summary

    if "evaluate" in args.stages:
        evaluation_summary: dict[str, object] = {}
        for split in config["inference"]["generate_splits"]:
            reference_dir = _resolve_reference_dir(config, split)
            generated_dir = Path(config["output"]["generated_dir"]) / split
            if reference_dir is None or not generated_dir.exists():
                continue
            evaluation_summary[split] = evaluate_generated_directory(
                generated_dir=generated_dir,
                reference_dir=reference_dir,
                output_dir=Path(config["output"]["reports_dir"]) / f"evaluation_{split}",
            )
        pipeline_summary["evaluate"] = evaluation_summary

    save_json(pipeline_summary, reports_dir / "pipeline_summary.json")


if __name__ == "__main__":
    main()
