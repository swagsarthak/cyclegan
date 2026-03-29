from __future__ import annotations

import argparse
import json

from .inference import generate_single_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and evaluate a single night/day image pair.")
    parser.add_argument("--checkpoint", default="output/checkpoints/best.pt", help="CycleGAN checkpoint path")
    parser.add_argument("--night-image", required=True, help="Night image path")
    parser.add_argument("--day-image", default=None, help="Reference day image path for MSE/PSNR/RMSE")
    parser.add_argument("--output-dir", default="output/generated/single_pair", help="Output directory")
    parser.add_argument("--output-name", default=None, help="Optional output file stem")
    parser.add_argument(
        "--no-side-by-side",
        action="store_true",
        help="Disable saving the comparison strip",
    )
    args = parser.parse_args()

    summary = generate_single_image(
        checkpoint_path=args.checkpoint,
        input_image_path=args.night_image,
        output_dir=args.output_dir,
        reference_image_path=args.day_image,
        save_side_by_side=not args.no_side_by_side,
        output_name=args.output_name,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
